use std::sync::{Arc, OnceLock};

use typed_index_collections::TiVec;

use crate::tensor::ops::def_op::OpKind;
use crate::tensor::planner::ExecutorPlan;
use crate::tensor::planner::buffer::{Assign, BufferProvenance, Decision};
use crate::tensor::planner::lifetime::InstrLifetime;
use crate::tensor::planner::lower::{InstrId, InstrKind, InstrPos, NULL_POS, Plan};
use crate::tensor::planner::packing::PackedBuffersOrder;
use crate::tensor::storage::{Storage, TensorData};
use crate::{Dimension, Layout};

#[derive(Clone, Copy)]
pub enum OutputKind {
    Local { offset: usize, len: usize },
    Global(usize),
    Outside,
}

#[derive(Clone, Copy)]
pub enum BakedOutputKind {
    Local { offset: usize, len: usize },
    Global(usize),
    Outside,
    Empty,
}

#[derive(Clone, Copy)]
pub enum CacheOutputKind {
    Allocate,
    Inherit,
}

#[derive(Clone)]
pub enum ExecKind<T> {
    Op(OpKind<T>, OutputKind),
    Baked {
        plan: Arc<ExecutorPlan<T>>,
        output_kind: BakedOutputKind,
        scratch_offset: usize,
    },
    Cache(Arc<OnceLock<TensorData<T>>>, CacheOutputKind),

    Leaf(Storage<T>),
    InPlace {
        op: OpKind<T>,
        idx: u8,
    },
    Reference,
}

#[derive(Clone)]
pub struct ExecInstr<T> {
    pub id: InstrId,
    pub inputs: Box<[InstrId]>,
    pub kind: ExecKind<T>,
    pub layout: Layout,
    pub dealloc: Vec<InstrId>,
}

pub struct ExecPlan<T> {
    pub root_id: InstrId,
    pub instr: Vec<ExecInstr<T>>,
    pub externals: Vec<(usize, InstrId)>,
}

pub fn lower_to_exec<T>(
    plan: Plan<T>,
    lifetime: InstrLifetime,
    assign: &Assign,
    order: &PackedBuffersOrder,
) -> ExecPlan<T> {
    let mut exec_instr: Vec<ExecInstr<T>> = Vec::with_capacity(plan.instr.len());
    let mut externals: Vec<(usize, InstrId)> = Vec::new();
    let mut pos2exec: TiVec<InstrPos, InstrPos> = TiVec::with_capacity(plan.instr.len());
    pos2exec.resize(plan.instr.len(), NULL_POS);
    let mut id2pos: TiVec<InstrId, InstrPos> = plan.id2pos;

    for (pos, instr) in plan.instr.into_iter_enumerated() {
        pos2exec[pos] = InstrPos(exec_instr.len());

        match instr.kind {
            InstrKind::Op(kind) => {
                let decision = &assign.decisions[instr.id];

                id2pos[instr.id] = InstrPos(exec_instr.len());
                let instr = match decision.decision {
                    Decision::Allocate => {
                        let bufid = decision.buf;
                        let buffer = &assign.bufid2buffer[bufid];

                        let output = match buffer.provenance {
                            BufferProvenance::Local => {
                                let offset = order.offsets[&bufid];
                                OutputKind::Local {
                                    offset,
                                    len: buffer.len,
                                }
                            }
                            BufferProvenance::Global => OutputKind::Global(buffer.len),
                            BufferProvenance::Outside => OutputKind::Outside,
                            BufferProvenance::External | BufferProvenance::Foreign => {
                                unreachable!()
                            }
                        };

                        ExecInstr {
                            id: instr.id,
                            inputs: instr.inputs,
                            kind: ExecKind::Op(kind, output),
                            layout: instr.layout,
                            dealloc: Vec::new(),
                        }
                    }
                    Decision::Reference => ExecInstr {
                        id: instr.id,
                        inputs: instr.inputs,
                        kind: ExecKind::Reference,
                        layout: instr.layout,
                        dealloc: Vec::new(),
                    },
                    Decision::InPlace(inplace) => ExecInstr {
                        id: instr.id,
                        inputs: instr.inputs,
                        kind: ExecKind::InPlace {
                            op: kind,
                            idx: inplace,
                        },
                        layout: instr.layout,
                        dealloc: Vec::new(),
                    },
                    _ => unreachable!(),
                };

                exec_instr.push(instr);
            }
            InstrKind::Cache(cache, _) => {
                let decision = &assign.decisions[instr.id];

                id2pos[instr.id] = InstrPos(exec_instr.len());
                let instr = match decision.decision {
                    Decision::Allocate => ExecInstr {
                        id: instr.id,
                        inputs: instr.inputs,
                        kind: ExecKind::Cache(cache, CacheOutputKind::Allocate),
                        layout: instr.layout,
                        dealloc: Vec::new(),
                    },
                    Decision::Filled => ExecInstr {
                        id: instr.id,
                        inputs: instr.inputs,
                        kind: ExecKind::Leaf(cache.get().unwrap().storage.clone()),
                        layout: cache.get().unwrap().layout().clone(),
                        dealloc: Vec::new(),
                    },
                    Decision::Reference => ExecInstr {
                        id: instr.id,
                        inputs: instr.inputs,
                        kind: ExecKind::Cache(cache, CacheOutputKind::Inherit),
                        layout: instr.layout,
                        dealloc: Vec::new(),
                    },
                    _ => unreachable!(),
                };

                exec_instr.push(instr);
            }
            InstrKind::Eternal(storage) => {
                id2pos[instr.id] = InstrPos(exec_instr.len());
                exec_instr.push(ExecInstr {
                    id: instr.id,
                    inputs: instr.inputs,
                    kind: ExecKind::Leaf(storage),
                    layout: instr.layout,
                    dealloc: Vec::new(),
                });
            }
            InstrKind::Baked(exec_plan) => {
                let decision = &assign.decisions[instr.id];
                let scratch_id = assign.scratch[&instr.id];
                let scratch_offset: usize = order.offsets.get(&scratch_id).copied().unwrap_or(0);

                id2pos[instr.id] = InstrPos(exec_instr.len());
                let instr = match decision.decision {
                    Decision::Allocate => {
                        let bufid = decision.buf;
                        let buffer = &assign.bufid2buffer[bufid];

                        let output = match buffer.provenance {
                            BufferProvenance::Local => {
                                let offset = order.offsets[&bufid];
                                BakedOutputKind::Local {
                                    offset,
                                    len: buffer.len,
                                }
                            }
                            BufferProvenance::Global => BakedOutputKind::Global(buffer.len),
                            BufferProvenance::Outside => BakedOutputKind::Outside,
                            BufferProvenance::External | BufferProvenance::Foreign => {
                                unreachable!()
                            }
                        };

                        ExecInstr {
                            id: instr.id,
                            inputs: instr.inputs,
                            kind: ExecKind::Baked {
                                plan: exec_plan,
                                output_kind: output,
                                scratch_offset,
                            },
                            layout: instr.layout,
                            dealloc: Vec::new(),
                        }
                    }
                    Decision::Reference | Decision::Undecided => ExecInstr {
                        id: instr.id,
                        inputs: instr.inputs,
                        kind: ExecKind::Baked {
                            plan: exec_plan,
                            output_kind: BakedOutputKind::Empty,
                            scratch_offset,
                        },
                        layout: instr.layout,
                        dealloc: Vec::new(),
                    },
                    _ => unreachable!(),
                };

                exec_instr.push(instr);
            }
            InstrKind::External(id) => {
                id2pos[instr.id] = NULL_POS;
                pos2exec[pos] = NULL_POS;
                externals.push((id, instr.id));
            }
        }
    }

    for (id, lifetime) in lifetime.iter() {
        let pos = pos2exec[lifetime.end];

        if pos == NULL_POS {
            continue;
        }

        exec_instr[pos.0].dealloc.push(*id);
    }

    let pos = id2pos[plan.root_id];
    if pos != NULL_POS {
        exec_instr[pos.0].dealloc.clear();
    }

    ExecPlan {
        root_id: plan.root_id,
        instr: exec_instr,
        externals,
    }
}
