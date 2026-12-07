use fx_hash::FxHashMap;

use crate::tensor::allocate::AlignedBuf;
use crate::tensor::backend::{Backend, ComputeFor};
use crate::tensor::ops::def_op::OpKind;
use crate::tensor::planner::{
    ALIGNMENT_BYTES, BakedOutputKind, CacheOutputKind, ExecKind, ExecutorPlan, InstrId, NULL_ID,
    OutputKind,
};
use crate::tensor::storage::{StorageKind, TensorData, TensorIn, TensorStorage};
use crate::{Dimension, Layout, OpError};

#[inline]
fn get_inputs<'a, T: Clone>(
    computation_cache: &'a FxHashMap<InstrId, TensorStorage<T>>,
    ids: &[InstrId],
) -> Box<[TensorIn<'a, T>]> {
    ids.iter()
        .map(|&id| computation_cache.get(&id).unwrap().as_in())
        .collect()
}

#[inline]
fn compute_into_vec<T: Clone + ComputeFor<B>, B: Backend>(
    op: &OpKind<T>,
    len: usize,
    layout: &Layout,
    inputs: &[TensorIn<'_, T>],
) -> TensorStorage<T> {
    let mut output: Vec<T> = Vec::with_capacity(len);
    let buff = unsafe {
        let s = output.spare_capacity_mut();
        std::mem::transmute::<&mut [std::mem::MaybeUninit<T>], &mut [T]>(s)
    };

    B::compute(op, buff, layout, inputs);

    // SAFETY: Compute always fills up the whole output buffer
    unsafe { output.set_len(len) };

    let storage = StorageKind::from_vec(output);

    TensorStorage::new(storage, layout.clone())
}

unsafe fn run_plan_with_storage<T: Clone + ComputeFor<B>, B: Backend>(
    plan: &ExecutorPlan<T>,
    externals: Vec<(InstrId, TensorStorage<T>)>,
    out_storage: StorageKind<T>,
    arena_ptr: *mut T,
) -> TensorStorage<T> {
    let mut computation_cache: FxHashMap<InstrId, TensorStorage<T>> = FxHashMap::default();

    for (id, input) in externals.into_iter() {
        computation_cache.insert(id, input);
    }

    computation_cache.insert(NULL_ID, TensorStorage::new(out_storage, Layout::empty()));

    for instr in plan.instr.iter() {
        match &instr.kind {
            ExecKind::Reference => {
                let input = &computation_cache[&instr.inputs[0]];

                computation_cache.insert(
                    instr.id,
                    input.with_layout(instr.layout.clone().with_added_offset(input.offset())),
                );
            }
            ExecKind::Leaf(storage) => {
                computation_cache.insert(
                    instr.id,
                    TensorStorage::from_storage(storage, instr.layout.clone()),
                );
            }
            ExecKind::InPlace { op, idx } => {
                let mut output = computation_cache
                    .remove(&instr.inputs[*idx as usize])
                    .unwrap();

                let inputs_scratch: Box<[TensorIn<'_, T>]> = instr
                    .inputs
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i as u8 != *idx)
                    .map(|(_, id)| computation_cache.get(id).unwrap().as_in())
                    .collect();

                B::compute_inplace(
                    op,
                    output.mut_data().unwrap(),
                    &instr.layout,
                    &inputs_scratch,
                    *idx as usize,
                );

                computation_cache.insert(instr.id, output.into_layout(instr.layout.clone()));
            }

            ExecKind::Op(op, output_kind) => {
                let tensor = match output_kind {
                    OutputKind::Local { offset, len } => {
                        let inputs_scratch = get_inputs(&computation_cache, &instr.inputs);

                        let output_ptr = arena_ptr.wrapping_add(*offset);
                        let output = unsafe { std::slice::from_raw_parts_mut(output_ptr, *len) };

                        B::compute(op, output, &instr.layout, &inputs_scratch);

                        let storage = StorageKind::from_local(output_ptr, *len);

                        TensorStorage::new(storage, instr.layout.clone())
                    }
                    OutputKind::Global(len) => {
                        let inputs_scratch = get_inputs(&computation_cache, &instr.inputs);

                        compute_into_vec(op, *len, &instr.layout, &inputs_scratch)
                    }
                    OutputKind::Outside => {
                        // TODO: This only works because this only runs once. We should design something else if
                        // we ever allow multiple outside buffers / reuse of outside buffer.
                        // Note: Every other outside write is done inplace.
                        let mut root = computation_cache.remove(&NULL_ID).unwrap();

                        let inputs_scratch = get_inputs(&computation_cache, &instr.inputs);

                        B::compute(op, root.mut_data().unwrap(), &instr.layout, &inputs_scratch);

                        root.into_layout(instr.layout.clone())
                    }
                };

                computation_cache.insert(instr.id, tensor);
            }
            ExecKind::Baked {
                plan,
                output_kind,
                scratch_offset,
            } => {
                let external_inputs: Vec<(InstrId, TensorStorage<T>)> = plan
                    .externals
                    .iter()
                    .zip(instr.inputs.iter())
                    .map(|((_, internal_id), external_id)| {
                        (*internal_id, computation_cache[external_id].clone())
                    })
                    .collect();

                let scratch_arena = arena_ptr.wrapping_add(*scratch_offset);

                let storage = match output_kind {
                    BakedOutputKind::Local { offset, len } => {
                        let output_ptr = arena_ptr.wrapping_add(*offset);
                        StorageKind::from_local(output_ptr, *len)
                    }
                    BakedOutputKind::Global(len) => {
                        let len = *len;
                        let mut output: Vec<T> = Vec::with_capacity(len);
                        output.resize(len, T::MIN);

                        StorageKind::from_vec(output)
                    }
                    BakedOutputKind::Outside => {
                        // TODO: This only works because this only runs once. We should design something else if
                        // we ever allow multiple outside buffers / reuse of outside buffer.
                        // Note: Every other outside write is done inplace.
                        computation_cache.remove(&NULL_ID).unwrap().storage
                    }
                    BakedOutputKind::Empty => StorageKind::from_vec(vec![]),
                };

                let tensor =
                    unsafe { run_plan_with_storage(plan, external_inputs, storage, scratch_arena) };

                computation_cache.insert(instr.id, tensor);
            }
            ExecKind::Cache(cache, kind) => {
                if let Some(tensor) = cache.get() {
                    computation_cache.insert(instr.id, tensor.as_tensor_storage());
                } else {
                    match kind {
                        CacheOutputKind::Allocate => {
                            let inputs_scratch = get_inputs(&computation_cache, &instr.inputs);

                            let len = instr.layout.len();

                            let tensor = compute_into_vec(
                                &crate::tensor::ops::def_op::OpKind::Transform(
                                    crate::tensor::ops::def_op::Transform::Clone,
                                ),
                                len,
                                &instr.layout,
                                &inputs_scratch,
                            );

                            let _ = cache.set(tensor.clone().into_data());

                            computation_cache.insert(instr.id, tensor);
                        }
                        CacheOutputKind::Inherit => {
                            let input = computation_cache[&instr.inputs[0]].clone();
                            let _ = cache.set(input.clone().into_data());
                            computation_cache.insert(instr.id, input);
                        }
                    }
                }
            }
        }

        for d in &instr.dealloc {
            computation_cache.remove(d);
        }
    }

    // TODO: The plan always ends with the root computed and inserted into the cache, so
    // this is always Some. Can use unwrap_unchecked once the executor contract is verified.
    let root = computation_cache.remove(&plan.root_id).unwrap();

    #[cfg(feature = "tracing")]
    tracing::debug!(
        ?plan.root_id,
        shape = ?root.layout().shape(),
        stride = ?root.layout().stride(),
        offset = root.layout().offset(),
        "plan finished",
    );

    root
}

#[inline]
pub(crate) fn run_plan_in<T: Clone + ComputeFor<B>, B: Backend>(
    plan: &ExecutorPlan<T>,
    externals: Vec<(InstrId, TensorStorage<T>)>,
    mut out: Vec<T>,
    arena: &mut [T],
) -> Result<TensorData<T>, OpError> {
    if plan.metrics.arena_len > arena.len() {
        return Err(OpError::ArenaTooSmall(plan.metrics.arena_len, arena.len()));
    }

    let align = arena.as_mut_ptr().align_offset(ALIGNMENT_BYTES);
    let arena = if align == 0 {
        arena.as_mut_ptr()
    } else {
        if plan.metrics.arena_len + align <= arena.len() {
            arena.as_mut_ptr().wrapping_add(align)
        } else {
            arena.as_mut_ptr()
        }
    };

    out.resize(plan.metrics.root_len, T::MIN);
    let storage = StorageKind::from_vec(out);

    Ok(unsafe { run_plan_with_storage(plan, externals, storage, arena) }.into_data())
}

#[inline]
pub(crate) fn run_plan<T: Clone + ComputeFor<B>, B: Backend>(
    plan: &ExecutorPlan<T>,
    externals: Vec<(InstrId, TensorStorage<T>)>,
    mut out: Vec<T>,
) -> TensorData<T> {
    out.resize(plan.metrics.root_len, T::MIN);
    let storage = StorageKind::from_vec(out);

    let mut allocated_arena: AlignedBuf<T> =
        AlignedBuf::new(plan.metrics.arena_len, ALIGNMENT_BYTES);

    unsafe { run_plan_with_storage(plan, externals, storage, allocated_arena.as_ptr()) }.into_data()
}
