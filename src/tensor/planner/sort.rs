//! Topological sort for the computation graph.
//!
//! Yields graph nodes in post-order (inputs before the ops that consume them)
//! so the planner and executor can process them in a safe dependency order.

use fx_hash::{FxHashSet, FxHashSetExt};

use crate::tensor::backend::Backend;
use crate::tensor::graph::{NodeKind, TensorGraphNode};
use crate::tensor::planner::get_id;

/// Iterator that yields the nodes of a computation DAG in topological order.
///
/// Built by [`topological_sort`]. Uses an explicit stack so arbitrarily deep
/// graphs don't overflow the call stack.
pub(crate) struct TopologicalSortIter<'a, T, B: Backend> {
    stack: Vec<(&'a NodeKind<T, B>, bool)>,
    visited: FxHashSet<usize>,
}

impl<'a, T, B: Backend> TopologicalSortIter<'a, T, B> {
    pub(crate) fn new(base_node: &'a TensorGraphNode<T, B>) -> Self {
        let mut stack = Vec::new();
        stack.extend(base_node.inputs.iter().map(|i| (i, false)));
        Self {
            stack,
            visited: FxHashSet::new(),
        }
    }
}

impl<'a, T, B: Backend> Iterator for TopologicalSortIter<'a, T, B> {
    type Item = &'a NodeKind<T, B>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let (node, exiting) = self.stack.pop()?;

            if exiting {
                return Some(node);
            }

            let id = get_id(node);

            if !self.visited.insert(id) {
                continue;
            }

            self.stack.push((node, true));

            match node {
                NodeKind::Edge(_) | NodeKind::Slot(_) => {}
                NodeKind::Node(n) => self.stack.extend(n.inputs.iter().map(|i| (i, false))),
                NodeKind::Cache(cache) => {
                    if !cache.is_cache_filled() {
                        self.stack
                            .extend(cache.inputs.iter().rev().map(|i| (i, false)))
                    }
                }
                NodeKind::Baked(baked) => {
                    self.stack.extend(baked.inputs.iter().map(|i| (i, false)));
                }
            }
        }
    }
}

/// Returns an iterator that visits every node reachable from `base_node` in
/// topological order (inputs before the ops that consume them).
///
/// `base_node` itself is **not** yielded - the planner adds it separately at the
/// end of the plan. All other nodes are deduplicated by ID, so shared nodes
/// appear exactly once.
///
/// If a [`TensorGraphCacheNode`] in the graph is already filled, its entire
/// subtree is skipped; the cache node is treated as a leaf.
///
/// [`TensorGraphCacheNode`]: crate::tensor::graph::TensorGraphCacheNode
///
/// # Note on mixed cache/non-cache nodes
///
/// If a cache node and a regular node share the same ID in the same DAG, the
/// regular node wins and the cache is ignored for that branch. This is a known
/// edge case - avoid constructing graphs where this can happen.
// TODO: The current behavior of filled caches vs non-filled caches for
// duplicated nodes is garbage. While a unfilled cache can own the cache
// of an already filled cache with the same id, the topological sort still
// adds unnecessary nodes to the compute path. DCE could solve that issue but
// is it worthwhile for such a niche case? An alternative would be to make the
// sort more complicated tracking cache nodes differently. We probably should fix
// this if we ever add hash consing for deduplication.
#[cfg_attr(
    feature = "tracing",
    tracing::instrument(
        level = "trace",
        skip(base_node),
        fields(node_id = base_node.id, inputs_count = base_node.inputs.len())
    )
)]
pub(crate) fn topological_sort<T, B: Backend>(
    base_node: &TensorGraphNode<T, B>,
) -> TopologicalSortIter<'_, T, B> {
    TopologicalSortIter::new(base_node)
}
