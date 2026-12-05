mod common;

use candela::{Dimension, Tensor, arange, s};
use common::assert_approx_eq;

// ── zero-copy checks ──────────────────────────────────────────────────────────

#[test]
fn view_is_zero_copy() {
    let t: Tensor<f64> = arange!(12);
    let viewed = t.view(&[3, 4]).unwrap().materialize();
    // The result shares the same underlying data buffer - no allocation
    assert_eq!(viewed.data().as_ptr(), t.data().as_ptr());
}

#[test]
fn transpose_is_zero_copy() {
    let t: Tensor<f64> = arange!(12);
    let viewed = t.view(&[3, 4]).unwrap();
    let t2 = viewed.materialize();
    let transposed = t2.transpose().materialize();
    // Buffer pointer must be the same - no copy was made
    assert_eq!(transposed.data().as_ptr(), t2.data().as_ptr());
}

#[test]
fn slice_is_zero_copy() {
    let t: Tensor<f64> = arange!(12);
    let viewed = t.view(&[3, 4]).unwrap().materialize();
    let sliced = viewed.slice(s![0..2, ..]).unwrap().materialize();
    // Slice shares the same underlying buffer
    assert_eq!(sliced.data().as_ptr(), viewed.data().as_ptr());
}

// ── transpose correctness ─────────────────────────────────────────────────────

#[test]
fn transpose_2x2() {
    // [[1,2],[3,4]].T = [[1,3],[2,4]]
    // Multiply by 1.0 to force a fresh contiguous buffer from the non-contiguous transposed layout
    let t = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let result = (t.transpose() * 1.0).materialize();
    assert_eq!(result.shape(), &[2, 2]);
    assert_approx_eq(result.data(), &[1.0, 3.0, 2.0, 4.0]);
}

#[test]
fn transpose_2x3() {
    // [[0,1,2],[3,4,5]].T = [[0,3],[1,4],[2,5]]
    let t = Tensor::from_slice(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], &[2, 3]);
    let result = (t.transpose() * 1.0).materialize();
    assert_eq!(result.shape(), &[3, 2]);
    assert_approx_eq(result.data(), &[0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
}

// ── slice correctness ─────────────────────────────────────────────────────────

#[test]
fn slice_then_add() {
    // arange(5) = [0,1,2,3,4], slice [2..4] = [2,3], + 1.0 = [3,4]
    let t = arange!(5);
    let sliced = t.slice(s![2..4]).unwrap();
    let result = (sliced + 1.0).materialize();
    assert_approx_eq(result.data(), &[3.0, 4.0]);
}

#[test]
fn slice_2d_row_range() {
    // [[0,1,2,3],[4,5,6,7],[8,9,10,11]], slice rows [1..3] = [[4,5,6,7],[8,9,10,11]]
    let t = Tensor::from_slice(
        &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
        &[3, 4],
    );
    let sliced = t.slice(s![1..3, ..]).unwrap().materialize();
    let temp: Box<[f64]> = sliced.iter().cloned().collect();
    assert_eq!(sliced.shape(), &[2, 4]);
    assert_approx_eq(&temp, &[4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]);
}

// ── as_contiguous ─────────────────────────────────────────────────────────────

#[test]
fn as_contiguous_transposed() {
    // [[0,1],[2,3]].T = [[0,2],[1,3]], as_contiguous should give [0,2,1,3]
    let t = Tensor::from_slice(&[0.0, 1.0, 2.0, 3.0], &[2, 2]);
    let transposed = t.transpose();
    let result = transposed.as_contiguous().materialize();
    assert!(result.is_contiguous());
    assert_approx_eq(result.data(), &[0.0, 2.0, 1.0, 3.0]);
}

#[test]
fn view_after_as_contiguous() {
    // Transposed tensor can't be viewed directly - must go through as_contiguous first
    let t = Tensor::from_slice(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], &[2, 3]);
    let cont = t.transpose().as_contiguous().materialize();
    // [3,2] contiguous - can view as [6]
    let viewed = cont.view(&[6]).unwrap().materialize();
    assert_eq!(viewed.shape(), &[6]);
}

// ── compact ───────────────────────────────────────────────────────────────────

#[test]
fn compact_row_slice() {
    // Row 1 of [[1,2,3],[4,5,6]] is contiguous but backed by all six elements;
    // compact should own exactly [4,5,6].
    let t = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    let result = t.slice(s![1..2, ..]).unwrap().compact().materialize();
    assert!(result.is_compact());
    assert_eq!(result.shape(), &[1, 3]);
    assert_approx_eq(result.data(), &[4.0, 5.0, 6.0]);
}

#[test]
fn compact_strided_slice() {
    // [[0,1,2,3],[4,5,6,7],[8,9,10,11]], slice [1..3, 1..3] = [[5,6],[9,10]]
    let t: Tensor<f64> = arange!(12);
    let t = t.view(&[3, 4]).unwrap();
    let result = t.slice(s![1..3, 1..3]).unwrap().compact().materialize();
    assert!(result.is_compact());
    assert_eq!(result.shape(), &[2, 2]);
    assert_approx_eq(result.data(), &[5.0, 6.0, 9.0, 10.0]);
}

#[test]
fn compact_transposed() {
    // [[1,2],[3,4]].T = [[1,3],[2,4]]
    let t = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let result = t.transpose().compact().materialize();
    assert!(result.is_compact());
    assert_approx_eq(result.data(), &[1.0, 3.0, 2.0, 4.0]);
}

#[test]
fn compact_broadcast() {
    // [1,3] broadcast to [4,3]: every repeated row gets its own slot.
    let row = Tensor::from_slice(&[1.0, 2.0, 3.0], &[1, 3]);
    let result = row.broadcast(&[4, 3]).unwrap().compact().materialize();
    assert!(result.is_compact());
    assert_eq!(result.shape(), &[4, 3]);
    assert_approx_eq(result.data(), &[1.0, 2.0, 3.0].repeat(4));
}

#[test]
fn compact_fresh_tensor() {
    // An already-compact tensor is shared, not copied.
    let t: Tensor<f64> = arange!(6);
    let result = t.compact().materialize();
    assert!(result.is_compact());
    assert_eq!(result.data().as_ptr(), t.data().as_ptr());
}

#[test]
fn compact_computed_input() {
    // The parent is a fresh intermediate buffer, already dense: [0,1,2,3] + 1 = [1,2,3,4]
    let t: Tensor<f64> = arange!(4);
    let result = (&t + 1.0).compact().materialize();
    assert!(result.is_compact());
    assert_approx_eq(result.data(), &[1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn compact_slot_non_compact_input() {
    // The slot is declared as a dense [1,3], but the runtime input is row 1 of a
    // [2,3]: same shape and strides, so it passes the layout check, yet its
    // buffer holds six elements and starts at offset 3.
    let t = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    let input = t.slice(s![1..2, ..]).unwrap().materialize();
    assert!(!input.is_compact());

    let slot = Tensor::<f64>::from_scalar(0.0, &[1, 3]).to_slot();
    let sk = slot
        .compact()
        .into_skeleton(std::slice::from_ref(&slot))
        .unwrap();

    let result = sk.run(&[&input]).unwrap();
    assert!(result.is_compact());
    assert_approx_eq(result.data(), &[4.0, 5.0, 6.0]);
}
