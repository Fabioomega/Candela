//! Reductions, each over the whole tensor (`reduce/<op>`) and along an axis
//! (`reduce/<op>_axis_inner`, `reduce/<op>_axis_outer`). Every one of them
//! also gets:
//!
//! - `<group>/layouts`: what padded, strided and transposed inputs cost;
//! - `<group>/width/<L2|DRAM>` (sum and max): the row width `W` of a
//!   `[N, W]` input walked at a fixed size. For the full reduction the memory
//!   is the same contiguous run at every `W`, so any slope in that curve is
//!   iteration overhead, not work.

use candela::backend::{Backend, ComputeFor};
use candela::skeleton::{SkeletonPromise, SkeletonSlot};

use crate::harness::{
    Baseline, BenchScalar, CACHE, SimdReduce, SizeSpec, Suite, Sweep, Variant, for_cells,
    for_dtypes, shape,
};

/// Row width of the axis reductions.
const INNER: usize = 1024;

/// Row widths of the width sweeps: an extent-1 inner axis, tiny rows, one
/// f32x16 vector, a worst-case SIMD tail, the default, wide rows, a few huge
/// rows.
const WIDTHS: [usize; 8] = [1, 3, 16, 64, 1023, 1024, 4096, 65536];

#[derive(Clone, Copy)]
enum Red {
    Sum,
    Mean,
    Max,
}

impl Red {
    const ALL: [Red; 3] = [Red::Sum, Red::Mean, Red::Max];

    fn name(self) -> &'static str {
        match self {
            Red::Sum => "sum",
            Red::Mean => "mean",
            Red::Max => "max",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Axis {
    /// `axis = -1`: each output gathers one contiguous run.
    Along,
    /// `axis = 0`: each output accumulates a column across rows.
    Across,
}

impl Axis {
    fn name(self) -> &'static str {
        match self {
            Axis::Along => "inner",
            Axis::Across => "outer",
        }
    }

    fn index(self) -> isize {
        match self {
            Axis::Along => -1,
            Axis::Across => 0,
        }
    }
}

pub fn register(s: &mut Suite) {
    for red in Red::ALL {
        for axis in [None, Some(Axis::Along), Some(Axis::Across)] {
            match axis {
                None => full(s, red),
                Some(axis) => along_axis(s, red, axis),
            }
            layouts(s, red, axis);
            // Mean has the kernel shape of sum plus a scale; no new answer.
            if !matches!(red, Red::Mean) {
                widths(s, red, axis);
            }
        }
    }
}

/// `reduce/sum`, `reduce/sum_axis_inner`, ...
fn group_name(red: Red, axis: Option<Axis>) -> String {
    match axis {
        None => format!("reduce/{}", red.name()),
        Some(axis) => format!("reduce/{}_axis_{}", red.name(), axis.name()),
    }
}

/// The skeleton side of every reduction group: `red` over the whole tensor
/// (`axis = None`) or along `axis`, dropping the reduced axis.
fn reduce<T, B>(red: Red, axis: Option<Axis>, x: &SkeletonSlot<T, B>) -> SkeletonPromise<T, B>
where
    T: BenchScalar + ComputeFor<B>,
    B: Backend,
{
    match (red, axis) {
        (Red::Sum, None) => x.sum(),
        (Red::Mean, None) => x.mean(),
        (Red::Max, None) => x.max(),
        (Red::Sum, Some(a)) => x.sum_axis(a.index(), false).unwrap(),
        (Red::Mean, Some(a)) => x.mean_axis(a.index(), false).unwrap(),
        (Red::Max, Some(a)) => x.max_axis(a.index(), false).unwrap(),
    }
}

/// What each layout costs, per element, against contiguous input.
fn layouts(s: &mut Suite, red: Red, axis: Option<Axis>) {
    let sweep = Sweep::new(1)
        .shape(shape![N, INNER])
        .layouts([
            Variant::Contig,
            Variant::Padded,
            Variant::Step,
            Variant::Transposed,
        ])
        .sizes([SizeSpec::L2, SizeSpec::Dram]);
    let g = s.group(format!("{}/layouts", group_name(red, axis)), sweep);
    for_cells!(|T, B, cell| {
        g.skeleton(cell, move |x| reduce(red, axis, &x[0]));
    });
}

/// Row width walked at a fixed size, per element against `W = 1024`.
fn widths(s: &mut Suite, red: Red, axis: Option<Axis>) {
    for size in [SizeSpec::L2, SizeSpec::Dram] {
        let name = format!("{}/width/{}", group_name(red, axis), size.label());
        let g = s.group(name, Sweep::new(1).size(size).vary(shape![N, W], WIDTHS));
        g.baseline(Baseline::Param("1024"));
        for_cells!(|T, B, cell| {
            g.skeleton(cell, move |x| reduce(red, axis, &x[0]));
        });
    }
}

/// The whole tensor down to one value. The output is a single element, so
/// there is no buffer worth reusing and no `_reuse` line.
fn full(s: &mut Suite, red: Red) {
    let sweep = Sweep::new(1).sizes([
        SizeSpec::Elems(4096),
        SizeSpec::L1,
        SizeSpec::L2,
        SizeSpec::L3,
        SizeSpec::Dram,
    ]);

    let g = s.group(format!("reduce/{}", red.name()), sweep);

    for_cells!(|T, B, cell| {
        g.skeleton(cell, move |x| reduce(red, None, &x[0]));
    });
    for_dtypes!(|T, dtype| {
        g.custom(dtype, "base", move |ins, out| {
            out[0] = fold_scalar::<T>(red, ins[0].data())
        });
        g.custom(dtype, "simd", move |ins, out| {
            out[0] = fold_simd::<T>(red, ins[0].data())
        });
    });
}

fn along_axis(s: &mut Suite, red: Red, axis: Axis) {
    let name = format!("reduce/{}_axis_{}", red.name(), axis.name());
    let g = s.group(name, Sweep::new(1).shape(shape![N, INNER]).sizes(CACHE));

    for_cells!(|T, B, cell| {
        g.skeleton(cell, move |x| reduce(red, Some(axis), &x[0]))
            .and_reuse();
    });
    for_dtypes!(|T, dtype| {
        g.custom(dtype, "base", move |ins, out| {
            axis_kernel::<T>(red, axis, ins[0].data(), out)
        })
        .and_reuse();
        if axis == Axis::Along {
            g.custom(dtype, "simd", move |ins, out| {
                for (o, row) in out.iter_mut().zip(ins[0].data().chunks_exact(INNER)) {
                    *o = fold_simd::<T>(red, row);
                }
            });
        }
    });
}

fn fold_scalar<T: BenchScalar>(red: Red, src: &[T]) -> T {
    match red {
        Red::Sum => src.iter().fold(T::from_f64(0.0), |a, b| a + *b),
        Red::Mean => {
            let s = src.iter().fold(T::from_f64(0.0), |a, b| a + *b);
            s / T::from_f64(src.len() as f64)
        }
        Red::Max => src
            .iter()
            .fold(T::from_f64(f64::NEG_INFINITY), |a, b| a.b_max(*b)),
    }
}

fn fold_simd<T: BenchScalar>(red: Red, src: &[T]) -> T {
    match red {
        Red::Sum => T::simd_reduce(src, SimdReduce::Sum),
        Red::Mean => T::simd_reduce(src, SimdReduce::Sum) / T::from_f64(src.len() as f64),
        Red::Max => T::simd_reduce(src, SimdReduce::Max),
    }
}

fn axis_kernel<T: BenchScalar>(red: Red, axis: Axis, src: &[T], out: &mut [T]) {
    let rows = src.len() / INNER;
    match axis {
        Axis::Along => {
            for (o, row) in out.iter_mut().zip(src.chunks_exact(INNER)) {
                *o = fold_scalar(red, row);
            }
        }
        Axis::Across => {
            let seed = match red {
                Red::Max => T::from_f64(f64::NEG_INFINITY),
                _ => T::from_f64(0.0),
            };
            out.fill(seed);
            for row in src.chunks_exact(INNER) {
                match red {
                    Red::Max => {
                        for (o, x) in out.iter_mut().zip(row) {
                            *o = o.b_max(*x);
                        }
                    }
                    _ => {
                        for (o, x) in out.iter_mut().zip(row) {
                            *o = *o + *x;
                        }
                    }
                }
            }
            if let Red::Mean = red {
                let n = T::from_f64(rows as f64);
                for o in out.iter_mut() {
                    *o = *o / n;
                }
            }
        }
    }
}
