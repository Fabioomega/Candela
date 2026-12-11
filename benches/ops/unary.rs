//! Element-wise unary ops: `unary/<op>` (backend against reference kernels),
//! `unary/exp/layouts` (what each layout costs the backend) and
//! `unary/axby/width/<L2|DRAM>` (what the row width costs it).

use candela::FloatLikeTensorElement;

use crate::harness::{
    Baseline, BenchScalar, CACHE, SimdUnary, SizeSpec, Suite, Sweep, Variant, for_cells,
    for_dtypes, shape,
};

/// Row widths of the width sweep: an extent-1 inner axis, tiny rows, one
/// f32x16 vector, a worst-case SIMD tail, the default, wide rows, a few huge
/// rows.
const WIDTHS: [usize; 8] = [1, 3, 16, 64, 1023, 1024, 4096, 65536];

#[derive(Clone, Copy)]
enum Un {
    AxBy,
    Exp,
    Ln,
    Log2,
    Recip,
    ReLU,
    Tanh,
}

impl Un {
    const ALL: [Un; 7] = [
        Un::AxBy,
        Un::Exp,
        Un::Ln,
        Un::Log2,
        Un::Recip,
        Un::ReLU,
        Un::Tanh,
    ];

    fn name(self) -> &'static str {
        match self {
            Un::AxBy => "axby",
            Un::Exp => "exp",
            Un::Ln => "ln",
            Un::Log2 => "log2",
            Un::Recip => "recip",
            Un::ReLU => "relu",
            Un::Tanh => "tanh",
        }
    }

    fn simd(self) -> SimdUnary {
        match self {
            Un::AxBy => SimdUnary::AxBy,
            Un::Exp => SimdUnary::Exp,
            Un::Ln => SimdUnary::Ln,
            Un::Log2 => SimdUnary::Log2,
            Un::Recip => SimdUnary::Recip,
            Un::ReLU => SimdUnary::ReLU,
            Un::Tanh => SimdUnary::Tanh,
        }
    }

    fn scalar<T: BenchScalar>(self, x: T) -> T {
        match self {
            Un::AxBy => x * T::from_f64(2.0) + T::from_f64(1.0),
            Un::Exp => x.b_exp(),
            Un::Ln => x.b_ln(),
            Un::Log2 => x.b_log2(),
            Un::Recip => x.b_recip(),
            Un::ReLU => x.b_relu(),
            Un::Tanh => x.b_tanh(),
        }
    }
}

pub fn register(s: &mut Suite) {
    for op in Un::ALL {
        let g = s.group(format!("unary/{}", op.name()), Sweep::new(1).sizes(CACHE));

        for_cells!(|T, B, cell| {
            g.skeleton(cell, move |x| match op {
                Un::AxBy => &x[0] * T::from_f64(2.0) + T::from_f64(1.0),
                Un::Exp => x[0].exp(),
                Un::Ln => x[0].ln(),
                Un::Log2 => x[0].log2(),
                Un::Recip => x[0].recip(),
                Un::ReLU => x[0].relu(),
                Un::Tanh => x[0].tanh(),
            })
            .and_reuse();
        });

        for_dtypes!(|T, dtype| {
            g.custom(dtype, "base", move |ins, out| {
                for (o, x) in out.iter_mut().zip(ins[0].data()) {
                    *o = op.scalar(*x);
                }
            })
            .and_reuse();
            g.custom(dtype, "simd", move |ins, out| {
                T::simd_map(ins[0].data(), out, op.simd())
            });
        });
    }

    // Square, so the transposed and padded layouts have an outer axis.
    let g = s.group(
        "unary/exp/layouts",
        Sweep::new(1)
            .shape(shape![N, N])
            .layouts([
                Variant::Contig,
                Variant::Step,
                Variant::Padded,
                Variant::Transposed,
            ])
            .sizes([SizeSpec::L2, SizeSpec::Dram]),
    );
    for_cells!(|T, B, cell| {
        g.skeleton(cell, |x| x[0].exp());
    });
    // The row width of a contiguous `[N, W]` input walked at a fixed size.
    // The memory is one contiguous run at every `W`, so any slope is
    // iteration overhead; `axby` rather than a transcendental so the op's own
    // cost doesn't hide it.
    for size in [SizeSpec::L2, SizeSpec::Dram] {
        let name = format!("unary/axby/width/{}", size.label());
        let g = s.group(name, Sweep::new(1).size(size).vary(shape![N, W], WIDTHS));
        g.baseline(Baseline::Param("1024"));
        for_cells!(|T, B, cell| {
            g.skeleton(cell, |x| &x[0] * T::from_f64(2.0) + T::from_f64(1.0));
        });
    }
}
