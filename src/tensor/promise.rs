//! Promise types for lazy tensor evaluation.
//!
//! A [`TensorPromise`] describes a computation without running it. Building a
//! chain of ops constructs a graph; nothing is allocated or computed until you
//! call `.materialize()`. [`CachedTensorPromise`] is the same idea, but it keeps
//! the result around so subsequent uses don't need to recompute.

#![allow(private_bounds)]
use std::marker::PhantomData;
use std::sync::Arc;

use crate::skeleton::MemoryMetrics;
use crate::tensor::backend::{Backend, ComputeFor, DefaultBackend};
use crate::tensor::definitions::NumberLike;
use crate::tensor::errors::OpError;
use crate::tensor::executor::{run_plan, run_plan_in};
use crate::tensor::graph::{NodeKind, TensorGraphCacheNode, TensorGraphNode};
use crate::tensor::mem_formats::layout::Layout;
use crate::tensor::ops::def_op::{OpKind, Transform};
use crate::tensor::planner::{ExecutorPlan, plan};
use crate::tensor::skeleton::{Clean, SkeletonSlot, Tainting};
use crate::tensor::storage::TensorData;
use crate::tensor::tensor_interface::Tensor;
use crate::tensor::traits::{Composable, Dimension, Numeric, Operand};

/// A lazy computation that runs when you call [`.materialize()`].
///
/// Building a `TensorPromise` chain allocates no intermediate tensors - the
/// graph is constructed, not evaluated.
///
/// [`.materialize()`]: TensorPromise::materialize
///
/// # Examples
///
/// ```
/// use candela::Tensor;
///
/// let t = Tensor::from_scalar(3.0_f64, &[4]);
/// let result = (t * 2.0 + 1.0).materialize();
/// assert_eq!(result.data(), &vec![7.0; 4]);
/// ```
pub struct TensorPromise<T, B: Backend = DefaultBackend> {
    pub(crate) graph: Arc<TensorGraphNode<T, B>>,
}

impl<T: std::fmt::Debug, B: Backend> std::fmt::Debug for TensorPromise<T, B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&self.graph, f)
    }
}

impl<T: Numeric, B: Backend> TensorPromise<T, B> {
    pub(crate) fn new(op: OpKind<T>, inputs: Box<[NodeKind<T, B>]>) -> Result<Self, OpError> {
        let node = TensorGraphNode::new(op, inputs);

        match node {
            Ok(node) => Ok(Self {
                graph: Arc::new(node),
            }),
            Err(err) => Err(err),
        }
    }

    pub(crate) fn with_layout(
        op: OpKind<T>,
        inputs: Box<[NodeKind<T, B>]>,
        layout: Layout,
    ) -> Self {
        Self {
            graph: Arc::new(TensorGraphNode::with_layout(op, inputs, layout)),
        }
    }

    /// Convert this promise into a [`CachedTensorPromise`] that stores its
    /// result after the first evaluation.
    ///
    /// Internally this wraps `self` in a `NoOp` cache node, so the original
    /// graph is unchanged - caching is layered on top, not baked in.
    /// The `NoOp` is used to stop the fusion layer from skipping the cache.
    ///
    /// # Examples
    ///
    /// ```
    /// use candela::Tensor;
    ///
    /// let t = Tensor::from_scalar(5.0_f64, &[3]);
    /// let cached = t.to_promise().cache();
    ///
    /// // Safe to use multiple times; result is computed only once.
    /// let _ = (&cached * 2.0).materialize();
    /// let _ = (&cached + 1.0).materialize();
    /// ```
    pub fn cache(self) -> CachedTensorPromise<T, B> {
        let base = unsafe {
            TensorPromise::new(
                OpKind::Transform(Transform::AsContiguous),
                [NodeKind::Node(self.graph)].into(),
            )
            .unwrap_unchecked()
        };

        let layout = base.layout().clone().with_offset(0);

        CachedTensorPromise::with_layout([NodeKind::Node(base.graph)].into(), layout)
    }
}

impl<T: NumberLike + ComputeFor<B>, B: Backend> TensorPromise<T, B> {
    /// Execute the computation graph and return the result as a [`Tensor`].
    ///
    /// This is where the work actually happens. The planner analyses the graph,
    /// assigns buffers, and then the executor runs each op in dependency order,
    /// freeing intermediate results as soon as they're no longer needed.
    ///
    /// # Examples
    ///
    /// ```
    /// use candela::Tensor;
    ///
    /// let t = Tensor::from_scalar(4.0_f64, &[3]);
    /// let result = (t - 1.0).materialize();
    /// assert_eq!(result.data(), &vec![3.0; 3]);
    /// ```
    pub fn materialize(self) -> Tensor<T, B> {
        self.plan().materialize()
    }

    /// Execute the computation graph and return the result as a [`Tensor`].
    ///
    /// Same as [`.materialize()`] but does not consume self.
    ///
    /// [`.materialize()`]: TensorPromise::materialize
    ///
    /// # Examples
    ///
    /// ```
    /// use candela::Tensor;
    ///
    /// let t = Tensor::from_scalar(4.0_f64, &[3]).to_promise();
    /// let result1 = t.clone_and_materialize();
    /// let result2 = t.materialize(); // consumes t
    /// assert_eq!(result1.data(), result2.data());
    /// ```
    pub fn clone_and_materialize(&self) -> Tensor<T, B> {
        self.plan().materialize()
    }

    /// Creates a [`SkeletonSlot`] shaped like this promise's output.
    ///
    /// The slot is an input placeholder for a [`Skeleton`]. It has the promise's
    /// [`Layout`] but holds no data.
    ///
    /// [`Skeleton`]: crate::skeleton::Skeleton
    pub fn to_slot(&self) -> SkeletonSlot<T, B> {
        SkeletonSlot::new(self.layout().clone())
    }

    pub fn plan(&self) -> PlannedPromise<T, B> {
        let plan = plan(&self.graph);
        PlannedPromise::from_plan(plan)
    }
}

impl<T, B: Backend> Operand<T, B> for TensorPromise<T, B> {
    fn to_node(&self) -> NodeKind<T, B> {
        NodeKind::Node(self.graph.clone())
    }
}

impl<T, B: Backend> Tainting for TensorPromise<T, B> {
    type Mark = Clean;
}

impl<T, B: Backend> Composable<T, B> for TensorPromise<T, B> {}

impl<T, B: Backend> Dimension for TensorPromise<T, B> {
    #[inline]
    fn layout(&self) -> &Layout {
        self.graph.layout()
    }
}

impl<T, B: Backend> Clone for TensorPromise<T, B> {
    fn clone(&self) -> Self {
        Self {
            graph: self.graph.clone(),
        }
    }
}

//////////////////////////////////////////////////////////////////////////////////

/// A lazy computation whose result is kept alive after the first evaluation.
///
/// Once [`.materialize()`] has been called (directly or through a derived
/// promise), the result is cached. Every subsequent call returns the stored
/// value without re-running the graph.
///
/// Use this when the same promise feeds into multiple independent downstream
/// graphs that materialise at different times. You pay the memory cost of
/// keeping the tensor alive, which is why caching is opt-in.
///
/// [`.materialize()`]: CachedTensorPromise::materialize
///
/// # Examples
///
/// ```
/// use candela::Tensor;
///
/// let t = Tensor::from_scalar(1.0_f64, &[4]);
/// let cached = (t + 2.0).cache();
///
/// // Two separate materializations - the inner graph runs only once.
/// let r1 = (&cached * 2.0).materialize();
/// let r2 = (&cached + 10.0).materialize();
/// assert_eq!(r1.data(), &vec![6.0; 4]);
/// assert_eq!(r2.data(), &vec![13.0; 4]);
/// ```
pub struct CachedTensorPromise<T, B: Backend = DefaultBackend> {
    pub(crate) graph: Arc<TensorGraphCacheNode<T, B>>,
}

impl<T: std::fmt::Debug, B: Backend> std::fmt::Debug for CachedTensorPromise<T, B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&self.graph, f)
    }
}

impl<T, B: Backend> CachedTensorPromise<T, B> {
    pub(crate) fn with_layout(inputs: Box<[NodeKind<T, B>]>, layout: Layout) -> Self {
        let node = TensorGraphCacheNode::with_layout(inputs, layout);

        Self {
            graph: Arc::new(node),
        }
    }
}

impl<T: NumberLike + ComputeFor<B>, B: Backend> CachedTensorPromise<T, B> {
    /// Return the cached result if it has already been computed, or `None` if
    /// [`.materialize()`] has not been called yet.
    ///
    /// [`.materialize()`]: CachedTensorPromise::materialize
    ///
    /// # Examples
    ///
    /// ```
    /// use candela::Tensor;
    ///
    /// let t = Tensor::from_scalar(1.0_f64, &[2]);
    /// let cached = t.to_promise().cache();
    ///
    /// assert!(cached.get_cache().is_none());
    /// let _ = (&cached + 0.0).materialize();
    /// assert!(cached.get_cache().is_some());
    /// ```
    pub fn get_cache(&self) -> Option<Tensor<T>> {
        self.graph
            .get_cache()
            .map(|tensor| Tensor::from_data(tensor.clone()))
    }

    /// Return the cached result if it has already been computed, or calls
    /// [`.materialize()`] and then returns the cached tensor if it was not.
    ///
    /// [`.materialize()`]: CachedTensorPromise::materialize
    ///
    /// # Examples
    ///
    /// ```
    /// use candela::Tensor;
    ///
    /// let t = Tensor::from_scalar(1.0_f64, &[2]);
    /// let cached = t.to_promise().cache();
    ///
    /// assert!(cached.get_cache().is_none());
    /// assert_eq!(t.data(), cached.snapshot().data());
    /// assert!(cached.get_cache().is_some());
    /// ```
    pub fn snapshot(&self) -> Tensor<T> {
        if let Some(tensor) = self.graph.get_cache() {
            Tensor::from_data(tensor.clone())
        } else {
            self.clone_and_materialize()
        }
    }

    /// Execute the computation graph and return the result as a [`Tensor`].
    ///
    /// See [`TensorPromise::materialize`] for details.
    pub fn materialize(self) -> Tensor<T> {
        self.clone_and_materialize()
    }

    /// Same as [`.materialize()`](Self::materialize) but does not consume self.
    pub fn clone_and_materialize(&self) -> Tensor<T> {
        // TODO: Once the cuda async is implemented, it would be ideal to change this to an async
        // OnceCell from tokio or some other library
        let tensor = self
            .graph
            .cache
            .get_or_init(|| self.plan().materialize_data())
            .clone();

        Tensor::from_data(tensor)
    }

    /// Creates a [`SkeletonSlot`] shaped like this promise's output.
    ///
    /// The slot is an input placeholder for a [`Skeleton`]. It has the promise's
    /// [`Layout`] but holds no data.
    ///
    /// [`Skeleton`]: crate::skeleton::Skeleton
    pub fn to_slot(&self) -> SkeletonSlot<T, B> {
        SkeletonSlot::new(self.layout().clone())
    }

    pub fn to_promise(&self) -> TensorPromise<T, B> {
        TensorPromise::with_layout(
            crate::tensor::ops::def_op::OpKind::References(
                crate::tensor::ops::def_op::References::NoOp,
            ),
            Box::new([NodeKind::Cache(self.graph.clone())]),
            self.graph.layout().clone(),
        )
    }

    pub fn plan(&self) -> PlannedPromise<T, B> {
        self.to_promise().plan()
    }
}

impl<T, B: Backend> Operand<T, B> for CachedTensorPromise<T, B> {
    fn to_node(&self) -> NodeKind<T, B> {
        NodeKind::Cache(self.graph.clone())
    }
}

impl<T, B: Backend> Tainting for CachedTensorPromise<T, B> {
    type Mark = Clean;
}

impl<T, B: Backend> Composable<T, B> for CachedTensorPromise<T, B> {}

impl<T, B: Backend> Dimension for CachedTensorPromise<T, B> {
    #[inline]
    fn layout(&self) -> &Layout {
        self.graph.layout()
    }
}

impl<T, B: Backend> Clone for CachedTensorPromise<T, B> {
    fn clone(&self) -> Self {
        Self {
            graph: self.graph.clone(),
        }
    }
}

//////////////////////////////////////////////////////////////////////////////////

#[derive(Clone)]
pub struct PlannedPromise<T, B> {
    plan: ExecutorPlan<T>,
    marker: PhantomData<B>,
}

impl<T, B> PlannedPromise<T, B> {
    fn from_plan(plan: ExecutorPlan<T>) -> Self {
        Self {
            plan,
            marker: PhantomData {},
        }
    }

    pub fn memory_report(&self) -> MemoryMetrics {
        MemoryMetrics::new(&self.plan)
    }
}

impl<B: Backend, T: Clone + ComputeFor<B>> PlannedPromise<T, B> {
    #[inline]
    pub(crate) fn materialize_data(self) -> TensorData<T> {
        run_plan(&self.plan, Vec::new(), Vec::new())
    }

    #[inline]
    pub fn materialize(self) -> Tensor<T, B> {
        Tensor::from_data(run_plan(&self.plan, Vec::new(), Vec::new()))
    }

    #[inline]
    pub fn materialize_with(self, arena: &mut [T]) -> Result<Tensor<T, B>, OpError> {
        run_plan_in(&self.plan, Vec::new(), Vec::new(), arena).map(Tensor::from_data)
    }

    pub fn materialize_into(self, output: Vec<T>) -> Tensor<T, B> {
        Tensor::from_data(run_plan(&self.plan, Vec::new(), output))
    }

    pub fn materialize_into_with(
        self,
        output: Vec<T>,
        arena: &mut [T],
    ) -> Result<Tensor<T, B>, OpError> {
        run_plan_in(&self.plan, Vec::new(), output, arena).map(Tensor::from_data)
    }
}
