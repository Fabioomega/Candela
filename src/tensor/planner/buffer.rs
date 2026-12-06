use derive_more::{From, Into};
use fx_hash::{FxHashMap, FxHashMapExt};
use typed_index_collections::TiVec;

use crate::Layout;
use crate::tensor::ops::def_op::{OpKind, Transform};
use crate::tensor::planner::lifetime::{InstrLifetime, Lifetime};
use crate::tensor::planner::lower::{Instr, InstrId, InstrKind, InstrPos, Plan, PlanMetrics};
enum CacheKind {
    Shared(BufferId),
    Promote(BufferId),
    Allocate,
}

#[derive(Default, Hash, PartialEq, Eq, From, Into, Clone, Copy)]
pub struct BufferId(pub usize);

#[derive(Default)]
pub enum BufferProvenance {
    #[default]
    Local, // allocated on the arena
    Global,   // allocated in this run by the global allocator
    Foreign,  // memory that comes from an external source (eternal, filled caches)
    External, // memory that comes from a slot
    Outside,  // memory supplied by the caller of the plan
}

#[derive(Default)]
pub struct Buffer {
    pub lifetime: Lifetime,
    pub provenance: BufferProvenance,
    pub len: usize,
}

enum InPlaceKind {
    InPlace(u8, BufferId),
    Skip,
}

#[derive(Clone, Copy)]
pub enum RootOut {
    Outside,           // regular output provided by the caller
    Foreign,           // the output is/points to a cache / edge.
    External(InstrId), // the output has a unknown buffer that comes from a slot.
}

#[derive(Default, Clone)]
pub enum Decision {
    // Ops
    Allocate,
    Reference,
    InPlace(u8),
    // Cache
    // Allocate,
    // Reference,
    Filled,
    // General
    #[default]
    Undecided,
}

#[derive(Default, Clone)]
pub struct BufferDecision {
    pub buf: BufferId,
    pub decision: Decision,
}

///////////////////////////////////////////////////////////

fn is_dense(view: &Layout, buf: &Buffer) -> bool {
    view.is_contiguous() && view.len() == buf.len
}

#[inline]
fn classify_cache(
    cache_layout: &Layout,
    parent_id: InstrId,
    decisions: &TiVec<InstrId, BufferDecision>,
    bufid2buffer: &TiVec<BufferId, Buffer>,
) -> CacheKind {
    let buffer_id = decisions[parent_id].buf;

    let buffer = &bufid2buffer[buffer_id];

    if is_dense(cache_layout, buffer) {
        match buffer.provenance {
            BufferProvenance::Local => CacheKind::Promote(buffer_id),
            BufferProvenance::Global | BufferProvenance::Foreign => CacheKind::Shared(buffer_id),
            BufferProvenance::Outside | BufferProvenance::External => unreachable!(),
        }
    } else {
        CacheKind::Allocate
    }
}

#[inline]
fn extend_lifetime(
    instr_id: InstrId,
    buf_id: BufferId,
    instr_lifetimes: &FxHashMap<InstrId, Lifetime>,
    bufid2buffer: &mut TiVec<BufferId, Buffer>,
) {
    let end = &mut bufid2buffer[buf_id].lifetime.end;
    let new_end = instr_lifetimes[&instr_id].end;

    *end = InstrPos(end.0.max(new_end.0));
}

#[inline]
fn new_buffer(
    size: usize,
    kind: BufferProvenance,
    lifetime: Lifetime,
    bufid2buffer: &mut TiVec<BufferId, Buffer>,
) -> BufferId {
    let buffer_id = BufferId(bufid2buffer.len());

    bufid2buffer.push(Buffer {
        lifetime,
        provenance: kind,
        len: size,
    });

    buffer_id
}

#[inline]
fn push_new_buffer<T>(
    instr: &Instr<T>,
    kind: BufferProvenance,
    decision: Decision,
    instr_lifetimes: &FxHashMap<InstrId, Lifetime>,
    decisions: &mut TiVec<InstrId, BufferDecision>,
    bufid2buffer: &mut TiVec<BufferId, Buffer>,
) {
    let lifetime = &instr_lifetimes[&instr.id];

    let buf_id = new_buffer(instr.layout.len(), kind, lifetime.clone(), bufid2buffer);

    decisions[instr.id] = BufferDecision {
        buf: buf_id,
        decision,
    };
}

#[inline]
fn push_new_buffer_with_size(
    instr: InstrId,
    size: usize,
    kind: BufferProvenance,
    decision: Decision,
    instr_lifetimes: &FxHashMap<InstrId, Lifetime>,
    decisions: &mut TiVec<InstrId, BufferDecision>,
    bufid2buffer: &mut TiVec<BufferId, Buffer>,
) {
    let lifetime = &instr_lifetimes[&instr];

    let buf_id = new_buffer(size, kind, lifetime.clone(), bufid2buffer);

    decisions[instr] = BufferDecision {
        buf: buf_id,
        decision,
    };
}

#[inline]
fn is_inplace<T>(
    cur: InstrPos,
    arity: u8,
    instr: &TiVec<InstrPos, Instr<T>>,
    inputs: &[InstrId],
    id2pos: &TiVec<InstrId, InstrPos>,
    decisions: &TiVec<InstrId, BufferDecision>,
    bufid2buffer: &TiVec<BufferId, Buffer>,
) -> InPlaceKind {
    for (i, inp) in inputs.iter().enumerate() {
        let inp_pos = id2pos[*inp];
        let inp: &Instr<T> = &instr[inp_pos];

        let buf_id_inp = decisions[inp.id].buf;

        // Guards against same node in 2 inputs (i. e. t + t).
        // In that case InPlaceIdx cannot happen because the compute_inplace at backend
        // only support inplacing on a single operand and not 2. Forcing the issue would
        // break rust aliasing rules.
        if arity > 1
            && inputs
                .iter()
                .enumerate()
                .any(|(j, other)| j != i && { decisions[*other].buf == buf_id_inp })
        {
            continue;
        }

        let buf_inp = &bufid2buffer[buf_id_inp];

        match buf_inp.provenance {
            BufferProvenance::Local => {
                if is_dense(&inp.layout, buf_inp) && buf_inp.lifetime.is_last_read(cur) {
                    debug_assert!(i < (u8::MAX - 1) as usize);
                    return InPlaceKind::InPlace(i as u8, buf_id_inp);
                }
            }
            BufferProvenance::Global
            | BufferProvenance::External
            | BufferProvenance::Foreign
            | BufferProvenance::Outside => {
                continue;
            }
        }
    }

    InPlaceKind::Skip
}

///////////////////////////////////////////////////////////

pub struct Assign {
    pub decisions: TiVec<InstrId, BufferDecision>,
    pub scratch: FxHashMap<InstrId, BufferId>,
    pub bufid2buffer: TiVec<BufferId, Buffer>,
}

pub fn assign_buffer<T: Clone>(
    plan: &Plan<T>,
    instr_lifetimes: &InstrLifetime,
    metrics: &mut PlanMetrics,
) -> Assign {
    let mut decisions: TiVec<InstrId, BufferDecision> = TiVec::with_capacity(plan.next_id);
    decisions.resize(plan.next_id, BufferDecision::default());

    let mut scratch: FxHashMap<InstrId, BufferId> = FxHashMap::new();
    let mut bufid2buffer: TiVec<BufferId, Buffer> = TiVec::new();

    for i in 0..plan.instr.len() {
        let instr = &plan.instr[InstrPos(i)];
        let instr_id = instr.id;

        match &instr.kind {
            InstrKind::Eternal(storage) => {
                push_new_buffer_with_size(
                    instr.id,
                    storage.data().len(),
                    BufferProvenance::Foreign,
                    Decision::Undecided,
                    instr_lifetimes,
                    &mut decisions,
                    &mut bufid2buffer,
                );

                metrics.captured_len += storage.data().len();
            }
            InstrKind::Op(OpKind::Transform(Transform::Compact)) => {
                let parent = instr.inputs[0];
                let parent_pos = plan.id2pos[parent];
                let parent_layout = &plan.instr[parent_pos].layout;

                let parent_buffer_id = decisions
                    .get(parent)
                    .expect("this op must always have an input")
                    .buf;

                let parent_buffer = &bufid2buffer[parent_buffer_id];

                if !matches!(parent_buffer.provenance, BufferProvenance::External)
                    && is_dense(parent_layout, parent_buffer)
                {
                    // TODO: It would be ideal if this became an alias but it would also
                    // be annoying to do so. For now, making it a reference should be good enough.
                    extend_lifetime(
                        instr.id,
                        parent_buffer_id,
                        instr_lifetimes,
                        &mut bufid2buffer,
                    );

                    decisions[instr.id] = BufferDecision {
                        buf: parent_buffer_id,
                        decision: Decision::Reference,
                    };
                } else {
                    push_new_buffer(
                        instr,
                        BufferProvenance::Local,
                        Decision::Allocate,
                        instr_lifetimes,
                        &mut decisions,
                        &mut bufid2buffer,
                    );
                }
            }
            InstrKind::Op(OpKind::References(_)) => {
                let input = instr.inputs[0];
                let buf_dec = decisions
                    .get(input)
                    .expect("this op must always have an input");

                extend_lifetime(instr.id, buf_dec.buf, instr_lifetimes, &mut bufid2buffer);

                decisions[instr.id] = BufferDecision {
                    buf: buf_dec.buf,
                    decision: Decision::Reference,
                };
            }
            InstrKind::Op(OpKind::Elementwise { arity, .. }) => {
                match is_inplace(
                    InstrPos(i),
                    *arity,
                    &plan.instr,
                    &instr.inputs,
                    &plan.id2pos,
                    &decisions,
                    &bufid2buffer,
                ) {
                    InPlaceKind::InPlace(idx, buf_id) => {
                        let instr_id = instr.id;
                        decisions[instr_id] = BufferDecision {
                            buf: buf_id,
                            decision: Decision::InPlace(idx),
                        };

                        extend_lifetime(instr_id, buf_id, instr_lifetimes, &mut bufid2buffer);
                    }
                    InPlaceKind::Skip => {
                        push_new_buffer(
                            instr,
                            BufferProvenance::Local,
                            Decision::Allocate,
                            instr_lifetimes,
                            &mut decisions,
                            &mut bufid2buffer,
                        );
                    }
                }
            }
            InstrKind::Op(_) => {
                push_new_buffer(
                    instr,
                    BufferProvenance::Local,
                    Decision::Allocate,
                    instr_lifetimes,
                    &mut decisions,
                    &mut bufid2buffer,
                );
            }
            InstrKind::Cache(cache, filled) => {
                if *filled {
                    push_new_buffer(
                        instr,
                        BufferProvenance::Foreign,
                        Decision::Filled,
                        instr_lifetimes,
                        &mut decisions,
                        &mut bufid2buffer,
                    );

                    metrics.captured_len += cache.get().unwrap().data().len();
                    continue;
                }

                let input = instr.inputs[0];
                let pos = plan.id2pos[input];
                let parent_instr = &plan.instr[pos];

                match classify_cache(&parent_instr.layout, input, &decisions, &bufid2buffer) {
                    CacheKind::Allocate => {
                        push_new_buffer(
                            instr,
                            BufferProvenance::Global,
                            Decision::Allocate,
                            instr_lifetimes,
                            &mut decisions,
                            &mut bufid2buffer,
                        );
                    }
                    CacheKind::Promote(buf_id) => {
                        decisions[instr.id] = BufferDecision {
                            buf: buf_id,
                            decision: Decision::Reference,
                        };

                        bufid2buffer[buf_id].provenance = BufferProvenance::Global;
                        extend_lifetime(instr.id, buf_id, instr_lifetimes, &mut bufid2buffer);
                    }
                    CacheKind::Shared(buf_id) => {
                        decisions[instr.id] = BufferDecision {
                            buf: buf_id,
                            decision: Decision::Reference,
                        };

                        extend_lifetime(instr.id, buf_id, instr_lifetimes, &mut bufid2buffer);
                    }
                }
            }
            InstrKind::External(_) => {
                push_new_buffer(
                    instr,
                    BufferProvenance::External,
                    Decision::Undecided,
                    instr_lifetimes,
                    &mut decisions,
                    &mut bufid2buffer,
                );
            }
            InstrKind::Baked(exec_plan) => {
                let root_len = exec_plan.metrics.root_len;
                let arena_len = exec_plan.metrics.arena_len;

                match exec_plan.root_kind {
                    RootOut::Outside => {
                        push_new_buffer_with_size(
                            instr_id,
                            root_len,
                            BufferProvenance::Local,
                            Decision::Allocate,
                            instr_lifetimes,
                            &mut decisions,
                            &mut bufid2buffer,
                        );
                    }
                    RootOut::Foreign => {
                        push_new_buffer_with_size(
                            instr_id,
                            root_len,
                            BufferProvenance::Foreign,
                            Decision::Undecided,
                            instr_lifetimes,
                            &mut decisions,
                            &mut bufid2buffer,
                        );
                    }
                    RootOut::External(internal_id) => {
                        let idx = exec_plan
                            .externals
                            .iter()
                            .position(|(_, id)| *id == internal_id)
                            .expect("this external always points towards on the Baked inputs");

                        let input = instr.inputs[idx];
                        let buf_dec = decisions
                            .get(input)
                            .expect("this op must always have an input");

                        extend_lifetime(instr.id, buf_dec.buf, instr_lifetimes, &mut bufid2buffer);

                        decisions[instr.id] = BufferDecision {
                            buf: buf_dec.buf,
                            decision: Decision::Reference,
                        };
                    }
                }

                let scratch_buffer = new_buffer(
                    arena_len,
                    BufferProvenance::Local,
                    Lifetime::once(InstrPos(i)),
                    &mut bufid2buffer,
                );

                scratch.insert(instr_id, scratch_buffer);
            }
        }
    }

    Assign {
        decisions,
        scratch,
        bufid2buffer,
    }
}

pub fn place_root<T: Clone>(plan: &mut Plan<T>, assign: &mut Assign) -> (RootOut, usize) {
    let root_buffer_id = assign.decisions[plan.root_id].buf;
    let root_buffer = &mut assign.bufid2buffer[root_buffer_id];

    match root_buffer.provenance {
        BufferProvenance::Local => {
            let root_id = plan.root_id;
            let buf_id = assign.decisions[root_id].buf;
            assign.bufid2buffer[buf_id].provenance = BufferProvenance::Outside;

            (RootOut::Outside, assign.bufid2buffer[buf_id].len)
        }
        BufferProvenance::Global | BufferProvenance::Foreign => (RootOut::Foreign, 0),
        BufferProvenance::External => {
            let id = plan.instr[root_buffer.lifetime.start].id;
            (RootOut::External(id), 0)
        }
        BufferProvenance::Outside => unreachable!(),
    }
}
