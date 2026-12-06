use std::sync::{Arc, OnceLock};

use derive_more::{From, Into};
use fx_hash::{FxHashMap, FxHashMapExt};
use typed_index_collections::TiVec;

use crate::Layout;
use crate::backend::Backend;
use crate::tensor::graph::{NodeKind, TensorGraphNode};
use crate::tensor::ops::def_op::OpKind;
use crate::tensor::planner::buffer::{RootOut, assign_buffer, place_root};
use crate::tensor::planner::canonicalize::canonicalize;
use crate::tensor::planner::exec::{ExecInstr, lower_to_exec};
use crate::tensor::planner::get_id;
use crate::tensor::planner::lifetime::{InstrLifetime, compute_instr_lifetime};
use crate::tensor::planner::packing::alignment_of;
use crate::tensor::planner::packing::greedy_offset_pack_buffers;
use crate::tensor::planner::sort::topological_sort;
use crate::tensor::storage::{Storage, TensorData};

pub const NULL_ID: InstrId = InstrId(0);
pub const NULL_POS: InstrPos = InstrPos(usize::MAX);

#[derive(Default, PartialEq, Eq, PartialOrd, Ord, Hash, From, Into, Clone, Copy)]
pub struct InstrPos(pub usize);
#[derive(Default, PartialEq, Eq, Hash, From, Into, Clone, Copy, Debug)]
pub struct InstrId(pub usize);

pub enum InstrKind<T> {
    Op(OpKind<T>),
    Cache(Arc<OnceLock<TensorData<T>>>, bool),
    Eternal(Storage<T>),
    Baked(Arc<ExecutorPlan<T>>),
    External(usize), // the id of the external that should be loaded
}

pub struct Instr<T> {
    pub id: InstrId,
    pub inputs: Box<[InstrId]>,
    pub layout: Layout,
    pub kind: InstrKind<T>,
}

pub struct Plan<T> {
    pub root_id: InstrId,
    pub instr: TiVec<InstrPos, Instr<T>>,
    pub id2pos: TiVec<InstrId, InstrPos>,
    pub next_id: usize,
}

impl<T: Clone> Plan<T> {
    fn new() -> Self {
        Self {
            root_id: NULL_ID,
            instr: TiVec::new(),
            id2pos: TiVec::from(vec![NULL_POS]),
            next_id: NULL_ID.0 + 1,
        }
    }

    #[inline]
    fn push_instr_from_node<B: Backend>(
        &mut self,
        id: usize,
        kind: InstrKind<T>,
        inputs: &[NodeKind<T, B>],
        old_id2new_id: &mut FxHashMap<usize, InstrId>,
        layout: Layout,
    ) -> InstrId {
        let new_id = InstrId(self.next_id);
        self.next_id += 1;

        self.id2pos.push(InstrPos(self.instr.len()));

        let inputs: Box<[InstrId]> = inputs
            .iter()
            .map(|inp| {
                old_id2new_id
                    .get(&get_id(inp))
                    .expect("input not lowered yet")
            })
            .cloned()
            .collect();

        // Push instruction
        self.instr.push(Instr {
            id: new_id,
            inputs,
            layout,
            kind,
        });

        old_id2new_id.insert(id, new_id);

        new_id
    }

    #[inline]
    fn lower_node<B: Backend>(
        &mut self,
        node: &NodeKind<T, B>,
        old_id2new_id: &mut FxHashMap<usize, InstrId>,
    ) {
        match node {
            NodeKind::Edge(n) => {
                self.push_instr_from_node::<B>(
                    n.id,
                    InstrKind::Eternal(n.data.storage.clone()),
                    &[],
                    old_id2new_id,
                    n.layout().clone(),
                );
            }
            NodeKind::Node(n) => {
                self.push_instr_from_node(
                    n.id,
                    InstrKind::Op(n.op.clone()),
                    &n.inputs,
                    old_id2new_id,
                    n.layout().clone(),
                );
            }
            NodeKind::Cache(n) => {
                if n.is_cache_filled() {
                    self.push_instr_from_node::<B>(
                        n.id,
                        InstrKind::Cache(n.cache.clone(), true),
                        &[],
                        old_id2new_id,
                        n.layout().clone(),
                    );
                } else {
                    self.push_instr_from_node(
                        n.id,
                        InstrKind::Cache(n.cache.clone(), false),
                        &n.inputs,
                        old_id2new_id,
                        n.layout().clone(),
                    );
                }
            }
            NodeKind::Slot(n) => {
                self.push_instr_from_node::<B>(
                    n.id,
                    InstrKind::External(n.id),
                    &[],
                    old_id2new_id,
                    n.layout().clone(),
                );
            }
            NodeKind::Baked(n) => {
                self.push_instr_from_node(
                    n.id,
                    InstrKind::Baked(n.plan.clone()),
                    &n.inputs,
                    old_id2new_id,
                    n.layout().clone(),
                );
            }
        }
    }
}

fn lower<T: Clone, B: Backend>(root: &TensorGraphNode<T, B>) -> Plan<T> {
    let dag = topological_sort(root);
    let mut plan: Plan<T> = Plan::new();
    let mut old_id2new_id: FxHashMap<usize, InstrId> = FxHashMap::new();

    for node in dag {
        plan.lower_node(node, &mut old_id2new_id);
    }

    plan.root_id = plan.push_instr_from_node(
        root.id,
        InstrKind::Op(root.op.clone()),
        &root.inputs,
        &mut old_id2new_id,
        root.layout().clone(),
    );

    plan
}

#[derive(Clone, Default)]
pub struct PlanMetrics {
    pub root_len: usize,
    pub arena_len: usize,
    pub captured_len: usize,
}

#[derive(Clone)]
pub struct ExecutorPlan<T> {
    pub root_id: InstrId,
    pub root_kind: RootOut,
    pub instr: Vec<ExecInstr<T>>,
    pub externals: Vec<(usize, InstrId)>,
    pub metrics: PlanMetrics,
}

pub fn plan<T: Clone, B: Backend>(root: &TensorGraphNode<T, B>) -> ExecutorPlan<T> {
    let mut metrics = PlanMetrics::default();

    let mut canonicalized = canonicalize(lower(root));

    let lifetime: InstrLifetime = compute_instr_lifetime(&canonicalized);

    let mut assign = assign_buffer(&canonicalized, &lifetime, &mut metrics);
    let (root_kind, root_len) = place_root(&mut canonicalized, &mut assign);

    let packed_buffers = greedy_offset_pack_buffers(&assign.bufid2buffer, alignment_of::<T>());

    let exec = lower_to_exec(canonicalized, lifetime, &assign, &packed_buffers);

    ExecutorPlan {
        root_id: exec.root_id,
        root_kind,
        instr: exec.instr,
        externals: exec.externals,
        metrics: PlanMetrics {
            root_len,
            arena_len: packed_buffers.arena_len,
            captured_len: metrics.captured_len,
        },
    }
}
