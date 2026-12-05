mod buffer;
mod canonicalize;
mod exec;
mod lifetime;
mod lower;
mod packing;
mod sort;

pub(crate) use exec::{BakedOutputKind, CacheOutputKind, ExecInstr, ExecKind, OutputKind};
pub(crate) use lower::{ExecutorPlan, InstrId, NULL_ID, plan};

use crate::tensor::backend::Backend;
use crate::tensor::graph::NodeKind;

pub const ALIGNMENT_BYTES: usize = 128;

#[inline]
pub(crate) fn get_id<T, B: Backend>(node: &NodeKind<T, B>) -> usize {
    match node {
        NodeKind::Edge(edge) => edge.id,
        NodeKind::Slot(slot) => slot.id,
        NodeKind::Node(node) => node.id,
        NodeKind::Cache(cache) => cache.id,
        NodeKind::Baked(baked) => baked.id,
    }
}
