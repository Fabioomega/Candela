use std::fmt::Debug;
#[cfg(feature = "unstable-kernels")]
use std::sync::Arc;

use crate::tensor::MAX_DIMS;
use crate::tensor::storage::TensorIn;
use crate::{Layout, OpError};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Sign {
    Plus,
    Minus,
}

// TODO: Design some way to fuse arbitrary combinations of ops
// without handling it at the runtime, because it would be annoying.
// Maybe macros?
#[derive(Clone, Debug, PartialEq)]
pub enum OpKindScalar<T> {
    AxBy(T, T),
    Exp,
    Ln,
    Log2,
    Recip, // (1 / y)
    ReLU,
    Tanh,
    // TODO: Sigmoid,
}

#[derive(Clone, Debug, PartialEq)]
pub enum References {
    NoOp,
    View,
    Slice,
    Transpose,
    TransposeAxes,
    Broadcast,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Elementwise<T> {
    ScalarOp(OpKindScalar<T>),
    FusedScalar(Box<[OpKindScalar<T>]>),
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Reduction {
    Sum,
    SumAxis(isize, bool),
    Mean,
    MeanAxis(isize, bool),
    Max,
    MaxAxis(isize, bool),
}

#[cfg(feature = "unstable-kernels")]
pub type KernelFn<T> = dyn Fn(&mut [T], &Layout, &[TensorIn<'_, T>]) + Send + Sync;

/// Computes a custom op's output shape from its input layouts, as `(rank, shape)`.
/// Only `shape[..rank]` is meaningful.
#[cfg(feature = "unstable-kernels")]
pub type LayoutFn = dyn Fn(&[&Layout]) -> Result<(usize, [usize; MAX_DIMS]), OpError> + Send + Sync;

#[derive(Clone, Debug, PartialEq)]
pub enum Contraction<T> {
    MatMul(T),             // a*(A @ B)
    MatMulSum(T, T, Sign), // a*(A @ B) +/- b * C
}

#[derive(Clone, Debug, PartialEq)]
pub enum Transform {
    AsContiguous,
    Clone,
    Compact,
}

#[cfg(feature = "unstable-kernels")]
pub enum Unstable<T> {
    Custom(Arc<KernelFn<T>>, Arc<LayoutFn>),
}

#[cfg(feature = "unstable-kernels")]
impl<T: Clone> Clone for Unstable<T> {
    fn clone(&self) -> Self {
        match self {
            Unstable::Custom(a, b) => Unstable::Custom(a.clone(), b.clone()),
        }
    }
}

#[cfg(feature = "unstable-kernels")]
impl<T> PartialEq for Unstable<T> {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Unstable::Custom(a, b), Unstable::Custom(a_o, b_o)) => {
                Arc::ptr_eq(a, a_o) && Arc::ptr_eq(b, b_o)
            }
        }
    }
}

#[cfg(feature = "unstable-kernels")]
impl<T> Debug for Unstable<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "custom kernel")
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum OpKind<T> {
    References(References),
    Elementwise {
        arity: u8,
        e: Elementwise<T>,
    },
    Reduction(Reduction),
    Contraction(Contraction<T>),
    Transform(Transform),
    #[cfg(feature = "unstable-kernels")]
    Unstable(Unstable<T>),
}

impl<T> OpKind<T> {
    pub fn as_str(&self) -> &'static str {
        match self {
            OpKind::References(view) => match view {
                References::NoOp => "NoOp",
                References::View => "View",
                References::Slice => "Slice",
                References::Transpose => "Transpose",
                References::TransposeAxes => "TransposeAxes",
                References::Broadcast => "Broadcast",
            },
            OpKind::Elementwise { e, .. } => match e {
                Elementwise::ScalarOp(_) => "ScalarOp",
                Elementwise::FusedScalar(_) => "FusedScalar",
                Elementwise::Mul => "Mul",
                Elementwise::Div => "Div",
                Elementwise::Add => "Add",
                Elementwise::Sub => "Sub",
            },
            OpKind::Reduction(red) => match red {
                Reduction::Sum => "Sum",
                Reduction::SumAxis(_, _) => "SumAxis",
                Reduction::Max => "Max",
                Reduction::MaxAxis(_, _) => "MaxAxis",
                Reduction::Mean => "Mean",
                Reduction::MeanAxis(_, _) => "MeanAxis",
            },
            OpKind::Contraction(mat) => match mat {
                Contraction::MatMul(_) => "MatMul",
                Contraction::MatMulSum(_, _, _) => "MatMulSum",
            },
            OpKind::Transform(trans) => match trans {
                Transform::AsContiguous => "AsContiguous",
                Transform::Clone => "Copy",
                Transform::Compact => "Compact",
            },
            #[cfg(feature = "unstable-kernels")]
            OpKind::Unstable(uns) => match uns {
                Unstable::Custom(_, _) => "Custom",
            },
        }
    }
}
