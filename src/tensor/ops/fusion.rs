use crate::tensor::backend::Backend;
use crate::tensor::graph::NodeKind;
use crate::tensor::ops::def_op::{Contraction, Elementwise};
use crate::tensor::ops::def_op::{OpKind, OpKindScalar, Sign};
use crate::tensor::traits::Numeric;

///////////////////////////////////////////

pub(crate) struct Fusion<T, B: Backend> {
    pub(crate) op: OpKind<T>,
    pub(crate) inputs: Box<[NodeKind<T, B>]>,
}

#[cfg_attr(feature = "tracing", tracing::instrument(level = "trace", skip_all))]
pub(crate) fn try_fuse<T: Numeric, B: Backend>(
    op: OpKind<T>,
    inputs: Box<[NodeKind<T, B>]>,
) -> Fusion<T, B> {
    let mut current_fusion: Fusion<T, B> = Fusion {
        op,
        inputs: inputs.clone(),
    };

    for (idx, inp) in inputs.iter().enumerate() {
        match inp {
            NodeKind::Edge(_) | NodeKind::Slot(_) | NodeKind::Baked(_) => continue,
            NodeKind::Node(node) => {
                let fused = compute_fusion(
                    &node.op,
                    &node.inputs,
                    &current_fusion.op,
                    &current_fusion.inputs,
                    idx,
                );

                if let Some(f) = fused {
                    current_fusion = f;
                }
            }
            NodeKind::Cache(cache) => {
                let node = cache.get_node();

                let fused = compute_fusion(
                    &node.op,
                    &node.inputs,
                    &current_fusion.op,
                    &current_fusion.inputs,
                    idx,
                );

                if let Some(f) = fused {
                    current_fusion = f;
                }
            }
        }
    }

    current_fusion
}

#[inline]
pub(crate) fn fuse_scalar_op<T: Numeric, B: Backend>(
    op1: &[OpKindScalar<T>],
    inputs1: &[NodeKind<T, B>],
    op2: &[OpKindScalar<T>],
) -> Fusion<T, B> {
    let op1_last = &op1[op1.len() - 1];
    let op2_first = &op2[0];

    let fused = if let OpKindScalar::AxBy(a1, b1) = op1_last
        && let OpKindScalar::AxBy(a2, b2) = op2_first
    {
        Some(OpKindScalar::AxBy(*a1 * *a2, *a2 * *b1 + *b2))
    } else {
        None
    };

    if let Some(op) = fused {
        let b: Box<[OpKindScalar<T>]> = op1[..op1.len() - 1]
            .iter()
            .cloned()
            .chain(std::iter::once(op))
            .chain(op2[1..].iter().cloned())
            .collect();

        Fusion {
            op: OpKind::Elementwise {
                arity: 1,
                e: Elementwise::FusedScalar(b),
            },
            inputs: inputs1.into(),
        }
    } else {
        let b: Box<[OpKindScalar<T>]> = op1.iter().cloned().chain(op2.iter().cloned()).collect();

        Fusion {
            op: OpKind::Elementwise {
                arity: 1,
                e: Elementwise::FusedScalar(b),
            },
            inputs: inputs1.into(),
        }
    }
}

#[inline]
pub(crate) fn fuse_scalar_ops<T, B>(
    op1: &OpKind<T>,
    inputs1: &[NodeKind<T, B>],
    op2: &OpKind<T>,
) -> Fusion<T, B>
where
    T: Numeric,
    B: Backend,
{
    if let OpKind::Elementwise { e: op1, .. } = op1
        && let OpKind::Elementwise { e: op2, .. } = op2
    {
        match (op1, op2) {
            (Elementwise::ScalarOp(s1), Elementwise::ScalarOp(s2)) => {
                fuse_scalar_op(std::slice::from_ref(s1), inputs1, std::slice::from_ref(s2))
            }
            (Elementwise::FusedScalar(f1), Elementwise::ScalarOp(s1)) => {
                fuse_scalar_op(f1, inputs1, std::slice::from_ref(s1))
            }
            (Elementwise::ScalarOp(s1), Elementwise::FusedScalar(f2)) => {
                fuse_scalar_op(std::slice::from_ref(s1), inputs1, f2)
            }
            (Elementwise::FusedScalar(f1), Elementwise::FusedScalar(f2)) => {
                fuse_scalar_op(f1, inputs1, f2)
            }
            _ => unreachable!(),
        }
    } else {
        unreachable!();
    }
}

#[inline]
pub(crate) fn try_fuse_matmul_ops<T, B>(
    op1: &OpKind<T>, // This is the father operand
    inputs1: &[NodeKind<T, B>],
    op2: &OpKind<T>, // This is the child operand
    inputs2: &[NodeKind<T, B>],
    skip_input_idx: usize, // Skips one of the inputs2 Nodes
) -> Option<Fusion<T, B>>
where
    T: Numeric,
    B: Backend,
{
    if let OpKind::Contraction(op1) = op1
        && let OpKind::Elementwise { e: op2, .. } = op2
    {
        match (op1, op2) {
            (Contraction::MatMul(a1), Elementwise::ScalarOp(op)) => {
                if let OpKindScalar::AxBy(a2, b2) = op
                    && *b2 == T::SUM_NEUTRAL
                {
                    Some(Fusion {
                        op: OpKind::Contraction(Contraction::MatMul(*a2 * *a1)),
                        inputs: inputs1.into(),
                    })
                } else {
                    None
                }
            }
            (Contraction::MatMulSum(a1, b1, sign), Elementwise::ScalarOp(op)) => {
                if let OpKindScalar::AxBy(a2, b2) = op
                    && *b2 == T::SUM_NEUTRAL
                {
                    Some(Fusion {
                        op: OpKind::Contraction(Contraction::MatMulSum(
                            *a2 * *a1,
                            *b1,
                            sign.clone(),
                        )),
                        inputs: inputs1.into(),
                    })
                } else {
                    None
                }
            }
            (Contraction::MatMul(a1), Elementwise::Add) => {
                let other = 1 - skip_input_idx;
                let other = &inputs2[other];
                let node = match other {
                    NodeKind::Node(node) => Some(node.as_ref()),
                    NodeKind::Cache(cache) => Some(cache.get_node()),
                    _ => None,
                };

                let inputs: Box<[NodeKind<T, B>]> = inputs1
                    .iter()
                    .cloned()
                    .chain(std::iter::once(other.clone()))
                    .collect();

                let mut b1 = T::MUL_NEUTRAL;

                if let Some(node) = node
                    && let OpKind::Elementwise {
                        e: Elementwise::ScalarOp(scalar),
                        ..
                    } = &node.op
                    && let OpKindScalar::AxBy(a2, b2) = scalar
                    && *b2 == T::SUM_NEUTRAL
                {
                    b1 = *a2;
                }

                Some(Fusion {
                    op: OpKind::Contraction(Contraction::MatMulSum(*a1, b1, Sign::Plus)),
                    inputs,
                })
            }
            (Contraction::MatMul(a1), Elementwise::Sub) => {
                // Only fuse when MatMul is the left operand: MatMul - C.
                // C - MatMul cannot be expressed as MatMulSum.
                if skip_input_idx != 0 {
                    return None;
                }

                let other = &inputs2[1];
                let node = match other {
                    NodeKind::Node(node) => Some(node.as_ref()),
                    NodeKind::Cache(cache) => Some(cache.get_node()),
                    _ => None,
                };

                let inputs: Box<[NodeKind<T, B>]> = inputs1
                    .iter()
                    .cloned()
                    .chain(std::iter::once(other.clone()))
                    .collect();

                let mut b1 = T::MUL_NEUTRAL;

                if let Some(node) = node
                    && let OpKind::Elementwise {
                        e: Elementwise::ScalarOp(scalar),
                        ..
                    } = &node.op
                    && let OpKindScalar::AxBy(a2, b2) = scalar
                    && *b2 == T::SUM_NEUTRAL
                {
                    b1 = *a2;
                }

                Some(Fusion {
                    op: OpKind::Contraction(Contraction::MatMulSum(*a1, b1, Sign::Minus)),
                    inputs,
                })
            }
            _ => None,
        }
    } else {
        None
    }
}

#[cfg(test)]
#[path = "fusion_tests.rs"]
mod tests;

#[cfg_attr(feature = "tracing", tracing::instrument(level = "trace", skip_all))]
pub(crate) fn compute_fusion<T, B>(
    op1: &OpKind<T>, // This is the father operand
    inputs1: &[NodeKind<T, B>],
    op2: &OpKind<T>, // This is the child operand
    inputs2: &[NodeKind<T, B>],
    skip_input_idx: usize, // Skips one of the inputs2 Nodes
) -> Option<Fusion<T, B>>
where
    T: Numeric,
    B: Backend,
{
    match (op1, op2) {
        (OpKind::Elementwise { arity: 1, .. }, OpKind::Elementwise { arity: 1, .. }) => {
            Some(fuse_scalar_ops(op1, inputs1, op2))
        }
        (OpKind::Contraction(_), _) => {
            try_fuse_matmul_ops(op1, inputs1, op2, inputs2, skip_input_idx)
        }
        _ => None,
    }
}
