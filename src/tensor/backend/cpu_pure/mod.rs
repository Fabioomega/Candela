mod f32;
mod f64;
mod kernels;

use crate::Layout;
use crate::tensor::backend::{Backend, ComputeFor, Dtype};
use crate::tensor::ops::def_op::OpKind;
use crate::tensor::storage::TensorIn;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct CpuPure;

impl Backend for CpuPure {
    const SUPPORTS_2D_TRANSPOSED_MATMUL: bool = true;
    const SUPPORTS_NON_CONTIGUOUS_MATMUL: bool = true;

    fn compute<T>(
        op: &OpKind<T>,
        output_buffer: &mut [T],
        output_layout: &Layout,
        inputs: &[TensorIn<'_, T>],
    ) where
        T: Dtype + ComputeFor<CpuPure>,
    {
        T::compute(op, output_buffer, output_layout, inputs)
    }

    fn compute_inplace<T>(
        op: &OpKind<T>,
        output_buffer: &mut [T],
        output_layout: &Layout,
        inputs: &[TensorIn<'_, T>],
        output_idx: usize,
    ) where
        T: Dtype + ComputeFor<Self>,
    {
        T::compute_inplace(op, output_buffer, output_layout, inputs, output_idx)
    }
}

impl ComputeFor<CpuPure> for f64 {
    fn compute(
        op: &OpKind<Self>,
        output_buffer: &mut [Self],
        output_layout: &Layout,
        inputs: &[TensorIn<'_, Self>],
    ) {
        f64::compute_op(op, output_buffer, output_layout, inputs)
    }

    fn compute_inplace(
        op: &OpKind<Self>,
        output_buffer: &mut [Self],
        output_layout: &Layout,
        inputs: &[TensorIn<'_, Self>],
        output_idx: usize,
    ) {
        f64::compute_op_inplace(op, output_buffer, output_layout, inputs, output_idx)
    }
}

impl ComputeFor<CpuPure> for f32 {
    fn compute(
        op: &OpKind<Self>,
        output_buffer: &mut [Self],
        output_layout: &Layout,
        inputs: &[TensorIn<'_, Self>],
    ) {
        f32::compute_op(op, output_buffer, output_layout, inputs)
    }

    fn compute_inplace(
        op: &OpKind<Self>,
        output_buffer: &mut [Self],
        output_layout: &Layout,
        inputs: &[TensorIn<'_, Self>],
        output_idx: usize,
    ) {
        f32::compute_op_inplace(op, output_buffer, output_layout, inputs, output_idx)
    }
}
