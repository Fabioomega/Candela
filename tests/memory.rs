// ── memory report ─────────────────────────────────────────────────────────────

use candela::{Tensor, arange, ones};

#[test]
fn memory_report_subtract_intermediate() {
    // a + b -> t (t gets its own buffer)
    // t - b -> y (runs in place on t, so t's buffer becomes the output)
    // Nothing is left over for the arena.

    let a: Tensor<f32> = arange!(4);
    let b: Tensor<f32> = ones!(&[4]);
    let sa = a.to_slot();
    let sb = b.to_slot();
    let sk = ((&sa + &sb) - &sb).into_skeleton(&[sa, sb]).unwrap();

    let report = sk.memory_report();
    assert_eq!(report.arena_bytes, 0);
    assert_eq!(report.output_bytes, 4 * 4);
    assert_eq!(report.captured_bytes, 0);
}

#[test]
fn memory_report_aliased_operand() {
    // s + s -> t (t gets its own buffer)
    // t + t -> y (the same buffer feeds both operands, so y cannot run in place
    //             and gets a fresh buffer; t stays behind in the arena)

    let base: Tensor<f32> = arange!(4);
    let slot = base.to_slot();
    let t = &slot + &slot;
    let sk = (&t + &t)
        .into_skeleton(std::slice::from_ref(&slot))
        .unwrap();

    let report = sk.memory_report();
    assert_eq!(report.arena_bytes, 4 * 4);
    assert_eq!(report.output_bytes, 4 * 4);
    assert_eq!(report.captured_bytes, 0);
}

// ── in-place memory reuse ─────────────────────────────────────────────────────────────

#[test]
fn memory_report_scalar_chain() {
    // (s + s) -> t (t gets its own buffer)
    // (t * 0.5 + 1.0) -> y (every scalar step runs in place on t, so t's
    //                       buffer becomes the output and the arena is empty)

    let base: Tensor<f32> = arange!(4);
    let slot = base.to_slot();
    let sk = ((&slot + &slot) * 0.5 + 1.0)
        .into_skeleton(std::slice::from_ref(&slot))
        .unwrap();

    let report = sk.memory_report();
    assert_eq!(report.arena_bytes, 0);
    assert_eq!(report.output_bytes, 4 * 4);
    assert_eq!(report.captured_bytes, 0);
}
