//! `.custom()`: user-supplied kernels running as graph ops.
#![cfg(feature = "unstable-kernels")]

use candela::{Dimension, OpError, Tensor};

/// Elementwise add over contiguous inputs, written by hand.
fn add_kernel(out: &mut [f32], ins: &[&[f32]]) {
    for (i, o) in out.iter_mut().enumerate() {
        *o = ins[0][i] + ins[1][i];
    }
}

#[test]
fn custom_binary_matches_builtin_and_keeps_rank() {
    let a = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    let b = Tensor::from_slice(&[10.0f32, 20.0, 30.0, 40.0, 50.0, 60.0], &[2, 3]);

    let c = a
        .custom(
            &[&b],
            |out, _, ins| add_kernel(out, &[ins[0].data(), ins[1].data()]),
            |ls| Ok(ls[0].shape().to_vec()),
        )
        .unwrap()
        .materialize();

    let expected = (&a + &b).materialize();

    // The output keeps the shape the layout closure returned, not a padded rank-8 one.
    assert_eq!(c.shape(), &[2, 3]);
    assert_eq!(c.data(), expected.data());
}

#[test]
fn custom_unary_with_different_output_shape() {
    let a = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[2, 2]);

    let s = a
        .custom(
            &[] as &[&Tensor<f32>],
            |out, _, ins| out[0] = ins[0].data().iter().sum(),
            |_| Ok([1]),
        )
        .unwrap()
        .materialize();

    assert_eq!(s.shape(), &[1]);
    assert_eq!(s.data(), &[10.0]);
}

#[test]
fn custom_output_layout_is_contiguous_and_sized() {
    let a = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);

    let t = a
        .custom(
            &[] as &[&Tensor<f32>],
            |out, l, _| {
                assert_eq!(l.shape(), &[3, 2]);
                assert!(l.is_contiguous());
                assert_eq!(out.len(), 6);
                out.fill(7.0);
            },
            |_| Ok([3, 2]),
        )
        .unwrap()
        .materialize();

    assert_eq!(t.shape(), &[3, 2]);
    assert_eq!(t.data(), &[7.0; 6]);
}

#[test]
fn custom_layout_error_propagates() {
    let a = Tensor::from_slice(&[1.0f32, 2.0], &[2]);

    let r = a.custom(
        &[] as &[&Tensor<f32>],
        |_, _, _| unreachable!("the op is never built"),
        |_| Err::<[usize; 1], _>(OpError::AxesOutOfBounds),
    );

    assert!(matches!(r, Err(OpError::AxesOutOfBounds)));
}

#[test]
fn custom_invalid_shape_is_an_error_not_a_panic() {
    let a = Tensor::from_slice(&[1.0f32, 2.0], &[2]);

    let r = a.custom(
        &[] as &[&Tensor<f32>],
        |_, _, _| unreachable!("the op is never built"),
        |_| Ok([2, 0]),
    );

    assert!(matches!(r, Err(OpError::ZeroDim(1))));
}

#[test]
fn custom_runs_inside_a_skeleton() {
    let a = Tensor::from_slice(&[1.0f32, 2.0, 3.0], &[3]);
    let b = Tensor::from_slice(&[4.0f32, 5.0, 6.0], &[3]);

    let slot_a = a.to_slot();
    let slot_b = b.to_slot();

    // Custom node feeding a builtin op, so the planner has to schedule both.
    let sk = (slot_a
        .custom(
            &[&slot_b],
            |out, _, ins| add_kernel(out, &[ins[0].data(), ins[1].data()]),
            |ls| Ok(ls[0].shape().to_vec()),
        )
        .unwrap()
        * 2.0f32)
        .into_skeleton(&[slot_a.clone(), slot_b.clone()])
        .unwrap();

    let out = sk.run(&[&a, &b]).unwrap();
    assert_eq!(out.data(), &[10.0, 14.0, 18.0]);

    let out = sk
        .run(&[&Tensor::from_scalar(1.0f32, &[3]), &b])
        .unwrap();
    assert_eq!(out.data(), &[10.0, 12.0, 14.0]);
}
