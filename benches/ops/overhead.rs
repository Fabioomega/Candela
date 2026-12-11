//! Fixed costs of `Skeleton::run`: the per-run floor at tiny sizes
//! (`overhead/run_floor`, against a plain loop that does not pay it) and how
//! the cost grows with graph depth (`overhead/depth`).

use candela::{FloatLikeTensorElement, Layout};

use crate::harness::{Case, SizeSpec, Suite, Sweep, for_cells, for_dtypes};

const DEPTHS: [usize; 4] = [1, 2, 4, 8];

pub fn register(s: &mut Suite) {
    let tiny = [64, 256, 1024, 4096, 16384].map(SizeSpec::Elems);
    let g = s.group("overhead/run_floor", Sweep::new(1).sizes(tiny));
    for_cells!(|T, B, cell| {
        g.skeleton(cell, |x| &x[0] * T::from_f64(2.0) + T::from_f64(1.0))
            .expect_memory(
                |m| m.arena_bytes == 0 && m.captured_bytes == 0,
                "the run floor is one fused op straight into the output, with no arena",
            );
    });
    // A plain loop, not a custom op: this line is the baseline the run floor
    // is measured against, so it must not pay the floor itself.
    for_dtypes!(|T, dtype| {
        g.plain(dtype, "base", |ins, out| {
            for (o, x) in out.iter_mut().zip(ins[0]) {
                *o = *x * T::from_f64(2.0) + T::from_f64(1.0);
            }
        });
    });

    // Depth on the x-axis: the cases carry no throughput, so criterion plots
    // against the depth itself.
    let cases = DEPTHS.map(|depth| Case::new(depth, vec![Layout::new([1024]); depth + 1]));
    let g = s.group("overhead/depth", Sweep::cases(cases));
    for_cells!(|T, B, cell| {
        g.skeleton(cell, |x| {
            x[2..].iter().fold(&x[0] + &x[1], |acc, slot| acc + slot)
        });
    });
}
