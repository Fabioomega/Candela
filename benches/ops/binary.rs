//! Element-wise binary ops: `binary/<op>` (backend against reference kernels)
//! and `binary/add/layouts` (what each layout costs the backend).

use crate::harness::{
    BenchScalar, CACHE, SimdBinary, SizeSpec, Suite, Sweep, Variant, for_cells, for_dtypes, shape,
};

#[derive(Clone, Copy)]
enum Bin {
    Add,
    Sub,
    Mul,
    Div,
}

impl Bin {
    const ALL: [Bin; 4] = [Bin::Add, Bin::Sub, Bin::Mul, Bin::Div];

    fn name(self) -> &'static str {
        match self {
            Bin::Add => "add",
            Bin::Sub => "sub",
            Bin::Mul => "mul",
            Bin::Div => "div",
        }
    }

    fn simd(self) -> SimdBinary {
        match self {
            Bin::Add => SimdBinary::Add,
            Bin::Sub => SimdBinary::Sub,
            Bin::Mul => SimdBinary::Mul,
            Bin::Div => SimdBinary::Div,
        }
    }
}

/// The `base` kernel: one plain loop per op, the match outside the loop so
/// the loop body is a single arithmetic op.
fn scalar_zip<T: BenchScalar>(op: Bin, a: &[T], b: &[T], out: &mut [T]) {
    match op {
        Bin::Add => {
            for (o, (x, y)) in out.iter_mut().zip(a.iter().zip(b)) {
                *o = *x + *y;
            }
        }
        Bin::Sub => {
            for (o, (x, y)) in out.iter_mut().zip(a.iter().zip(b)) {
                *o = *x - *y;
            }
        }
        Bin::Mul => {
            for (o, (x, y)) in out.iter_mut().zip(a.iter().zip(b)) {
                *o = *x * *y;
            }
        }
        Bin::Div => {
            for (o, (x, y)) in out.iter_mut().zip(a.iter().zip(b)) {
                *o = *x / *y;
            }
        }
    }
}

pub fn register(s: &mut Suite) {
    for op in Bin::ALL {
        let g = s.group(format!("binary/{}", op.name()), Sweep::new(2).sizes(CACHE));

        for_cells!(|T, B, cell| {
            g.skeleton(cell, move |x| match op {
                Bin::Add => &x[0] + &x[1],
                Bin::Sub => &x[0] - &x[1],
                Bin::Mul => &x[0] * &x[1],
                Bin::Div => &x[0] / &x[1],
            })
            .and_reuse();
        });

        for_dtypes!(|T, dtype| {
            g.custom(dtype, "base", move |ins, out| {
                scalar_zip::<T>(op, ins[0].data(), ins[1].data(), out)
            })
            .and_reuse();
            g.custom(dtype, "simd", move |ins, out| {
                T::simd_zip(ins[0].data(), ins[1].data(), out, op.simd())
            });
        });
    }

    let g = s.group(
        "binary/add/layouts",
        Sweep::new(2)
            .shape(shape![N, 256])
            .mixed([
                [Variant::Contig, Variant::Contig],
                [Variant::Step, Variant::Step],
                [Variant::Padded, Variant::Padded],
                [Variant::Transposed, Variant::Transposed],
                [Variant::Contig, Variant::BcastOuter],
                [Variant::Contig, Variant::BcastInner],
            ])
            .sizes([SizeSpec::L2, SizeSpec::Dram]),
    );
    for_cells!(|T, B, cell| {
        g.skeleton(cell, |x| &x[0] + &x[1]);
    });
}
