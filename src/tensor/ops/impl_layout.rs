use std::fmt::Debug;

use crate::tensor::errors::OpError;
use crate::tensor::mem_formats::layout::Layout;
use crate::tensor::ops::def_op::{Contraction, OpKind, Reduction, Transform};

#[cfg_attr(feature = "tracing", tracing::instrument(level = "trace", skip_all))]
pub fn compute_layout<T: Copy + Debug>(
    op: &OpKind<T>,
    inputs: &[&Layout],
) -> Result<Layout, OpError> {
    match op {
        OpKind::Elementwise { arity, .. } => match arity {
            1 => Ok(Layout::new(inputs[0].shape())),
            2 => {
                if inputs[0].shape() == inputs[1].shape() {
                    Ok(Layout::new(inputs[0].shape()))
                } else {
                    Err(OpError::NotSameShape(
                        inputs[0].shape().into(),
                        inputs[1].shape().into(),
                    ))
                }
            }
            _ => todo!("Support for higher elmentwise arities is not supported yet!"),
        },
        OpKind::References(_) => unreachable!(
            ".use ::with_layout to create these instead of using ::new. called with {}",
            op.as_str()
        ),
        OpKind::Transform(t) => match t {
            Transform::AsContiguous | Transform::Clone | Transform::Compact => {
                Ok(Layout::new(inputs[0].shape()))
            }
        },
        OpKind::Contraction(m) => match m {
            Contraction::MatMul(_) => {
                // Assumes that the tensor is ALREADY BROADCASTED!
                let a_shape = inputs[0].shape_as_3d();
                let b_shape = inputs[1].shape_as_3d();

                if a_shape[2] != b_shape[1] {
                    return Err(OpError::CannotMatMul(a_shape[2], b_shape[1]));
                };

                if a_shape[0] == 1 && b_shape[0] == 1 {
                    return Ok(Layout::new((a_shape[1], b_shape[2])));
                }

                let mut new_shape = inputs[0].shape().to_vec();
                let last = new_shape.len() - 1;
                new_shape[last] = b_shape[2];

                Ok(Layout::new(&new_shape))
            }
            Contraction::MatMulSum(_, _, _) => {
                // Assumes that the tensor is ALREADY BROADCASTED!
                let a_shape = inputs[0].shape_as_3d();
                let b_shape = inputs[1].shape_as_3d();

                if a_shape[2] != b_shape[1] {
                    return Err(OpError::CannotMatMul(a_shape[2], b_shape[1]));
                };

                if a_shape[0] == 1 && b_shape[0] == 1 {
                    let output_layout = Layout::new((a_shape[1], b_shape[2]));
                    if inputs[2].shape() != output_layout.shape() {
                        return Err(OpError::NotSameShape(
                            output_layout.shape().into(),
                            inputs[2].shape().into(),
                        ));
                    }

                    return Ok(output_layout);
                }

                let mut new_shape = inputs[0].shape().to_vec();
                let last = new_shape.len() - 1;
                new_shape[last] = b_shape[2];

                let output_layout = Layout::new(&new_shape);
                if inputs[2].shape() != output_layout.shape() {
                    return Err(OpError::NotSameShape(
                        output_layout.shape().into(),
                        inputs[2].shape().into(),
                    ));
                }

                Ok(output_layout)
            }
        },
        OpKind::Reduction(r) => match r {
            Reduction::Sum | Reduction::Max | Reduction::Mean => Ok(Layout::new(1)),
            Reduction::SumAxis(axis, keepdims)
            | Reduction::MaxAxis(axis, keepdims)
            | Reduction::MeanAxis(axis, keepdims) => {
                let axis = if *axis < 0 {
                    inputs[0].shape().len() as isize + axis
                } else {
                    *axis
                } as usize;

                if axis < inputs[0].shape().len() {
                    // TOOD: Add array logic instead of using a vector here
                    let mut shape = inputs[0].shape().to_vec();

                    if *keepdims {
                        shape[axis] = 1;
                    } else {
                        shape.remove(axis);
                    }

                    // Preserve the rank >= 1 invariant: collapsing the last axis
                    // of a 1-D input with keepdims=false would produce [] (0-D).
                    if shape.is_empty() {
                        shape.push(1);
                    }

                    Ok(Layout::new(&shape))
                } else {
                    Err(OpError::AxesOutOfBounds)
                }
            }
        },
        #[cfg(feature = "unstable-kernels")]
        OpKind::Unstable(u) => match u {
            super::def_op::Unstable::Custom(_, l) => {
                let (rank, shape) = l(inputs)?;
                crate::tensor::mem_formats::layout::validate_shape(&shape[..rank])?;

                Ok(Layout::new(&shape[..rank]))
            }
        },
    }
}

#[cfg(test)]
#[path = "impl_layout_tests.rs"]
mod tests;
