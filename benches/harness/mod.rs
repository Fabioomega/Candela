//! The benchmark harness.
//!
//! Bench files describe *what* to measure; this module decides how:
//!
//! - [`sweep`]: what the inputs look like - shape templates, layouts, sizes
//!   solved from cache budgets - planned without allocating.
//! - [`registry`]: groups and lines, registered first and run later, so each
//!   criterion group is opened exactly once.
//! - [`line`]: the line kinds (`skeleton`, `custom`, `plain`, `routine`) and
//!   the lazy machinery that builds a case only when the filter selects it.
//! - [`pin`]: puts the process on the P cores before anything runs.
//! - [`summary`]: the ratio table printed after criterion finishes.
//! - [`scalar`]: element types and the hand-written SIMD reference kernels.
//!
//! A bench file looks like this:
//!
//! ```text
//! pub fn register(s: &mut Suite) {
//!     let g = s.group("binary/add", Sweep::new(2).sizes(CACHE));
//!     for_cells!(|T, B, cell| {
//!         g.skeleton(cell, |x| &x[0] + &x[1]).and_reuse();
//!     });
//!     for_dtypes!(|T, dtype| {
//!         g.custom(dtype, "base", |ins, out| { /* plain loop */ });
//!     });
//! }
//! ```
//!
//! [`for_cells!`] expands its body once per backend and element type, with
//! `T` and `B` bound to concrete types (`type T = f32; type B = CpuPure;`),
//! so the closures inside are ordinary closures and bench files carry no
//! trait bounds. Keep those bodies to registration calls: rust-analyzer is
//! weaker inside macro bodies, so real logic belongs in plain functions.

pub mod line;
pub mod pin;
pub mod registry;
pub mod scalar;
pub mod summary;
pub mod sweep;

pub use registry::{Baseline, Cell, Dtype, Suite};
pub use scalar::{BenchScalar, SimdBinary, SimdReduce, SimdUnary};
pub use sweep::{CACHE, Case, Dim, K, M, Shape, SizeSpec, Sweep, Variant};

/// A shape template: `shape![N, 1024]`, `shape![N, N]`, `shape![N, W]`.
/// `N` is solved from the size budget (every `N` takes the same value), `W`
/// is walked by [`Sweep::vary`], anything else is a fixed extent (wrap
/// expressions in parentheses: `shape![N, (2 * K)]`).
macro_rules! shape {
    (@dim N) => { $crate::harness::Dim::N };
    (@dim W) => { $crate::harness::Dim::W };
    (@dim $e:expr) => { $crate::harness::Dim::Fixed($e) };
    ($($d:tt),+ $(,)?) => {
        $crate::harness::Shape::new(vec![$($crate::harness::shape!(@dim $d)),+])
    };
}
pub(crate) use shape;

/// Runs `body` once per cell (`pure/f32`, `pure/f64`, and `mkl/*` under the
/// `mkl` feature) with `T` and `B` as concrete type aliases and `cell` as the
/// typed label to pass to [`registry::Group::skeleton`].
macro_rules! for_cells {
    (|$t:ident, $b:ident, $cell:ident| $body:expr) => {{
        $crate::harness::for_cells!(@one $t, $b, $cell, f32, candela::backend::CpuPure, "pure", "f32", $body);
        $crate::harness::for_cells!(@one $t, $b, $cell, f64, candela::backend::CpuPure, "pure", "f64", $body);
        #[cfg(feature = "mkl")]
        $crate::harness::for_cells!(@one $t, $b, $cell, f32, candela::backend::CpuMkl, "mkl", "f32", $body);
        #[cfg(feature = "mkl")]
        $crate::harness::for_cells!(@one $t, $b, $cell, f64, candela::backend::CpuMkl, "mkl", "f64", $body);
    }};
    (@one $t:ident, $b:ident, $cell:ident, $ty:ty, $backend:ty, $imp:literal, $dtype:literal, $body:expr) => {{
        #[allow(dead_code)]
        type $t = $ty;
        #[allow(dead_code)]
        type $b = $backend;
        let $cell = $crate::harness::Cell::<$t, $b>::new($imp, $dtype);
        $body;
    }};
}
pub(crate) use for_cells;

/// Runs `body` once per element type (`f32`, `f64`) with `T` as a concrete
/// type alias and `dtype` as the typed label to pass to
/// [`registry::Group::custom`] / [`registry::Group::plain`]. Reference lines
/// run on `CpuPure` only.
macro_rules! for_dtypes {
    (|$t:ident, $dtype:ident| $body:expr) => {{
        $crate::harness::for_dtypes!(@one $t, $dtype, f32, "f32", $body);
        $crate::harness::for_dtypes!(@one $t, $dtype, f64, "f64", $body);
    }};
    (@one $t:ident, $dtype:ident, $ty:ty, $label:literal, $body:expr) => {{
        #[allow(dead_code)]
        type $t = $ty;
        let $dtype = $crate::harness::Dtype::<$t>::new($label);
        $body;
    }};
}
pub(crate) use for_dtypes;

/// True under `cargo test --benches`: criterion's own rule (benchmarks run
/// only when cargo passes `--bench` and nobody passes `--test`).
pub fn test_mode() -> bool {
    let args: Vec<String> = std::env::args().collect();
    let bench = args.iter().any(|a| a == "--bench");
    let test = args.iter().any(|a| a == "--test");
    !bench || test
}
