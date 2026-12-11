//! What the inputs of a group look like: shapes, layouts and sizes.
//!
//! A [`Sweep`] is a description, not data. It is turned into concrete cases
//! one point at a time by [`Sweep::plan`], which only compiles skeletons; the
//! inputs themselves are allocated by [`make_inputs`] when criterion actually
//! runs the case.
//!
//! - **Sizes** are solved from a byte budget. The cache rungs
//!   (`L1`/`L2`/`L3`/`Dram`) are solved against the *physical* footprint of the
//!   case - every allocated input element plus the output - so a case labeled
//!   "L2" actually fits in L2 regardless of stream count, dtype, or stride
//!   gaps. `Dram` is 8x L3: a measured sweep (July 2026) showed 2x L3 still
//!   below the bandwidth plateau and 4x only borderline clear of it.
//!   `Elems(n)` rungs are exact logical element counts.
//! - **Shapes** are templates with one solved axis, written with [`shape!`]:
//!   `shape![N, 1024]` is "as many rows of 1024 as the budget allows". Every
//!   `N` in a template takes the same value, so `shape![N, N]` is a square.
//!   `W` is the axis a [`Sweep::vary`] sweep walks.
//! - **Layouts** ([`Variant`]) are transforms of the contiguous layout of the
//!   realized shape, defined for any rank, and applied identically by every
//!   bench, so contiguous-vs-strided ratios are comparable across files. The
//!   step is one cache line - the worst case, one element touched per line.
//! - **Throughput** is distinct bytes touched (unique input elements read +
//!   output elements written), i.e. effective bandwidth, comparable to STREAM.
//!   For gapped or broadcast inputs this deliberately differs from the
//!   physical footprint the size solver uses.
//!
//! [`shape!`]: crate::harness::shape

use candela::backend::{Backend, ComputeFor};
use candela::skeleton::Skeleton;
use candela::{Dimension, Layout, Tensor};
use criterion::Throughput;
use rand::SeedableRng;
use rand::rngs::StdRng;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::LazyLock;

use super::scalar::BenchScalar;

pub const K: usize = 1024;
pub const M: usize = 1024 * 1024;

/// Base seed. Each case derives its own seed from it and its label, so every
/// line of a group sees identical inputs even though they are built lazily.
/// Kernels are value-independent, so averaging over inputs buys nothing.
const SEED: u64 = 0xCA9DE1A;

/// Element count reference kernels are validated at, and the size every case
/// shrinks to under `cargo test --benches`.
pub const VALIDATE_ELEMS: usize = 8192;

// Read lazily, and only after `pin::apply` has moved the process onto its CPU
// set: `cache_size` asks the core it happens to be running on, and on a hybrid
// CPU the P and E cores report different L1/L2 sizes.
static L1_BYTES: LazyLock<usize> = LazyLock::new(|| cache_size::l1_cache_size().unwrap_or(64 * K));
static L2_BYTES: LazyLock<usize> = LazyLock::new(|| cache_size::l2_cache_size().unwrap_or(256 * K));
static L3_BYTES: LazyLock<usize> = LazyLock::new(|| cache_size::l3_cache_size().unwrap_or(16 * M));
static LINE_BYTES: LazyLock<usize> =
    LazyLock::new(|| cache_size::l1_cache_line_size().unwrap_or(64));

/// The cache geometry every rung is solved against, for the summary header.
pub fn cache_geometry() -> [(&'static str, usize); 4] {
    [
        ("L1d", *L1_BYTES),
        ("L2", *L2_BYTES),
        ("L3", *L3_BYTES),
        ("line", *LINE_BYTES),
    ]
}

/// Elements to step per index for [`Variant::Step`]: one cache line, so every
/// touched element costs a full line.
fn step_elems<T>() -> usize {
    (*LINE_BYTES / size_of::<T>()).max(2)
}

/// Row pitch multiplier for [`Variant::Padded`]: every other row, the
/// canonical sliced-tensor shape.
const PAD_FACTOR: usize = 2;

/// How each input's memory is laid out, as a transform of the contiguous
/// layout of the case's shape.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Variant {
    /// Dense row-major - the fast path.
    Contig,
    /// The last two axes swapped in memory (column-major for rank 2). Needs
    /// rank >= 2.
    Transposed,
    /// Every stride multiplied by one cache line's worth of elements.
    Step,
    /// Contiguous rows with a gap after each (row pitch = 2x row length) -
    /// what a column slice of a wider tensor produces. Rows stay
    /// vectorizable; the stress is the prefetcher/TLB. Needs rank >= 2.
    Padded,
    /// Axis 0 has stride 0: one slice reused across the outer index - a
    /// `(1, n)` operand broadcast up to `(m, n)`.
    BcastOuter,
    /// The last axis has stride 0: one value per row splatted across it - an
    /// `(m, 1)` operand broadcast up to `(m, n)`.
    BcastInner,
}

impl Variant {
    pub fn label(self) -> &'static str {
        match self {
            Variant::Contig => "contig",
            Variant::Transposed => "transposed",
            Variant::Step => "step",
            Variant::Padded => "padded",
            Variant::BcastOuter => "bcast_outer",
            Variant::BcastInner => "bcast_inner",
        }
    }
}

/// One rung of a size sweep. Cache rungs are byte budgets for the whole
/// working set; `Elems` is an exact logical element count.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SizeSpec {
    L1,
    L2,
    L3,
    NL3(usize),
    Dram,
    Elems(usize),
}

impl SizeSpec {
    fn budget_bytes(self) -> Option<usize> {
        match self {
            SizeSpec::L1 => Some(*L1_BYTES),
            SizeSpec::L2 => Some(*L2_BYTES),
            SizeSpec::L3 => Some(*L3_BYTES),
            SizeSpec::NL3(n) => Some(n * *L3_BYTES),
            SizeSpec::Dram => Some(8 * *L3_BYTES),
            SizeSpec::Elems(_) => None,
        }
    }

    pub fn label(self) -> String {
        match self {
            SizeSpec::L1 => "L1".into(),
            SizeSpec::L2 => "L2".into(),
            SizeSpec::L3 => "L3".into(),
            SizeSpec::NL3(n) => format!("{}xL3", n),
            SizeSpec::Dram => "DRAM".into(),
            SizeSpec::Elems(n) if n % M == 0 => format!("{}M", n / M),
            SizeSpec::Elems(n) if n % K == 0 => format!("{}K", n / K),
            SizeSpec::Elems(n) => n.to_string(),
        }
    }
}

/// The full cache ladder.
pub const CACHE: [SizeSpec; 4] = [SizeSpec::L1, SizeSpec::L2, SizeSpec::L3, SizeSpec::Dram];

/// Non-contiguous layouts default to the two rungs where the answer differs:
/// cache-resident and memory-bound.
const DEFAULT_LAYOUT_SIZES: [SizeSpec; 2] = [SizeSpec::L2, SizeSpec::Dram];

/// One axis of a [`Shape`] template.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Dim {
    /// Solved from the size budget. Every `N` of a template shares one value.
    N,
    /// Walked by a [`Sweep::vary`] sweep.
    W,
    Fixed(usize),
}

/// A shape template: fixed axes plus `N` axes the size solver fills in.
/// Build it with [`shape!`](crate::harness::shape).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Shape {
    dims: Vec<Dim>,
}

impl Shape {
    pub fn new(dims: Vec<Dim>) -> Self {
        assert!(!dims.is_empty(), "a shape needs at least one axis");
        Self { dims }
    }

    /// `Nx1024`, `NxN`, `N`: the label used in case ids.
    pub fn label(&self) -> String {
        self.dims
            .iter()
            .map(|d| match d {
                Dim::N => "N".to_string(),
                Dim::W => "W".to_string(),
                Dim::Fixed(n) => n.to_string(),
            })
            .collect::<Vec<_>>()
            .join("x")
    }

    fn with_w(&self, w: usize) -> Shape {
        let dims = self
            .dims
            .iter()
            .map(|d| if *d == Dim::W { Dim::Fixed(w) } else { *d })
            .collect();
        Shape { dims }
    }

    fn has_w(&self) -> bool {
        self.dims.contains(&Dim::W)
    }

    fn free(&self) -> u32 {
        self.dims.iter().filter(|d| **d == Dim::N).count() as u32
    }

    fn fixed_product(&self) -> usize {
        self.dims
            .iter()
            .map(|d| match d {
                Dim::N => 1,
                Dim::Fixed(n) => *n,
                Dim::W => panic!("shape {} still has a W axis", self.label()),
            })
            .product()
    }

    /// Smallest `N` the template accepts: 2 for templates made only of `N`
    /// axes (a one-element tensor is not a workload), 1 otherwise.
    fn min_n(&self) -> usize {
        if self.fixed_product() == 1 { 2 } else { 1 }
    }

    /// Largest `N` whose realized element count does not exceed `elems`.
    fn n_for(&self, elems: usize) -> usize {
        let k = self.free();
        assert!(
            k > 0,
            "shape {} has no N axis, so it cannot be sized; use Sweep::cases",
            self.label()
        );
        kth_root(elems / self.fixed_product(), k).max(self.min_n())
    }

    fn realize(&self, n: usize) -> Vec<usize> {
        self.dims
            .iter()
            .map(|d| match d {
                Dim::N => n,
                Dim::Fixed(v) => *v,
                Dim::W => panic!("shape {} still has a W axis", self.label()),
            })
            .collect()
    }

    fn elems(&self, n: usize) -> usize {
        self.realize(n).iter().product()
    }
}

/// Integer k-th root, rounded down.
fn kth_root(x: usize, k: u32) -> usize {
    if k == 1 {
        return x;
    }
    let mut r = (x as f64).powf(1.0 / k as f64).round() as usize;
    while r > 0 && r.checked_pow(k).is_none_or(|p| p > x) {
        r -= 1;
    }
    while (r + 1).checked_pow(k).is_some_and(|p| p <= x) {
        r += 1;
    }
    r
}

fn contiguous_strides(dims: &[usize]) -> Vec<usize> {
    let mut strides = vec![1; dims.len()];
    for i in (0..dims.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * dims[i + 1];
    }
    strides
}

/// The layout of one input of shape `dims` under `variant`.
fn make_layout<T>(dims: &[usize], variant: Variant) -> Layout {
    let rank = dims.len();
    let needs_rank2 = |what: &str| {
        assert!(
            rank >= 2,
            "the {what} layout needs a rank >= 2 shape; use e.g. shape![N, N]"
        )
    };

    let strides: Vec<usize> = match variant {
        Variant::Contig => return Layout::new(dims.to_vec()),
        Variant::Step => {
            let step = step_elems::<T>();
            contiguous_strides(dims).iter().map(|s| s * step).collect()
        }
        Variant::Padded => {
            needs_rank2("padded");
            let mut pitched = dims.to_vec();
            pitched[rank - 1] *= PAD_FACTOR;
            contiguous_strides(&pitched)
        }
        Variant::Transposed => {
            needs_rank2("transposed");
            let mut swapped = dims.to_vec();
            swapped.swap(rank - 1, rank - 2);
            let mut s = contiguous_strides(&swapped);
            s.swap(rank - 1, rank - 2);
            s
        }
        Variant::BcastOuter => {
            let mut s = contiguous_strides(dims);
            s[0] = 0;
            s
        }
        Variant::BcastInner => {
            let mut s = contiguous_strides(&dims[..rank - 1]);
            s.push(0);
            s
        }
    };
    let strides: Vec<i32> = strides.iter().map(|&s| s as i32).collect();
    Layout::from_strided(dims, &strides, 0)
}

/// Elements the backing buffer must hold to satisfy `layout`.
fn buffer_len(layout: &Layout) -> usize {
    layout.last() + 1
}

/// Distinct elements a full traversal of `layout` reads. Stride-0 axes revisit
/// the same memory, so they contribute 1.
fn distinct_elems(layout: &Layout) -> usize {
    std::iter::zip(layout.shape(), layout.stride())
        .map(|(d, s)| if *s == 0 { 1 } else { *d })
        .product()
}

/// Case label for a combo: the bare variant name when every input shares it,
/// else the per-input names joined with `+`.
fn combo_label(combo: &[Variant]) -> String {
    if combo.iter().all(|&v| v == combo[0]) {
        combo[0].label().to_string()
    } else {
        combo
            .iter()
            .map(|v| v.label())
            .collect::<Vec<_>>()
            .join("+")
    }
}

/// One explicit point of a [`Sweep::cases`] sweep: matmul shapes, graph
/// depths - anything whose points are statements about the workload rather
/// than a size budget.
#[derive(Clone, Debug)]
pub struct Case {
    label: String,
    layouts: Vec<Layout>,
    throughput: Option<Throughput>,
}

impl Case {
    pub fn new(label: impl ToString, layouts: Vec<Layout>) -> Self {
        assert!(!layouts.is_empty(), "a case needs at least one input");
        Self {
            label: label.to_string(),
            layouts,
            throughput: None,
        }
    }

    pub fn throughput(mut self, throughput: Throughput) -> Self {
        self.throughput = Some(throughput);
        self
    }

    fn buffer_elems(&self) -> usize {
        self.layouts.iter().map(buffer_len).sum()
    }
}

/// What the inputs of a group look like, and which points to measure.
#[derive(Clone, Debug)]
pub struct Sweep {
    n_inputs: usize,
    kind: Kind,
}

#[derive(Clone, Debug)]
enum Kind {
    /// Every shape x every layout combo x a size ladder.
    Fill {
        shapes: Vec<Shape>,
        combos: Vec<Vec<Variant>>,
        sizes: Vec<SizeSpec>,
        layout_sizes: Vec<SizeSpec>,
    },
    /// One size, one shape template, its `W` axis walked over `values`.
    Vary {
        shape: Shape,
        values: Vec<usize>,
        size: SizeSpec,
        combos: Vec<Vec<Variant>>,
    },
    Cases(Vec<Case>),
}

impl Sweep {
    /// `n_inputs` same-shaped inputs: flat (`shape![N]`), contiguous, over
    /// the full cache ladder. Refine with the builder methods.
    pub fn new(n_inputs: usize) -> Self {
        assert!(n_inputs > 0, "a skeleton needs at least one input");
        Self {
            n_inputs,
            kind: Kind::Fill {
                shapes: vec![Shape::new(vec![Dim::N])],
                combos: vec![vec![Variant::Contig; n_inputs]],
                sizes: CACHE.to_vec(),
                layout_sizes: DEFAULT_LAYOUT_SIZES.to_vec(),
            },
        }
    }

    /// Explicit points. Cases may differ in their number of inputs (a graph
    /// depth sweep adds one per step); the workload sees one slot per input.
    pub fn cases(cases: impl IntoIterator<Item = Case>) -> Self {
        let cases: Vec<Case> = cases.into_iter().collect();
        assert!(!cases.is_empty(), "a case sweep needs at least one case");
        let n_inputs = cases[0].layouts.len();
        let with_throughput = cases.iter().filter(|c| c.throughput.is_some()).count();
        assert!(
            with_throughput == 0 || with_throughput == cases.len(),
            "either every case of a sweep has a throughput or none does \
             (criterion keeps the last one set for the rest of the group)"
        );
        Self {
            n_inputs,
            kind: Kind::Cases(cases),
        }
    }

    pub fn shape(self, shape: Shape) -> Self {
        self.shapes([shape])
    }

    pub fn shapes(mut self, shapes: impl IntoIterator<Item = Shape>) -> Self {
        let Kind::Fill { shapes: s, .. } = &mut self.kind else {
            panic!("shapes() applies to size sweeps; vary() takes its own template");
        };
        *s = shapes.into_iter().collect();
        assert!(!s.is_empty(), "a sweep needs at least one shape");
        self
    }

    /// Layout variants, each applied to every input. The all-`Contig` case
    /// runs at [`sizes`](Self::sizes), every other at
    /// [`layout_sizes`](Self::layout_sizes).
    pub fn layouts(mut self, variants: impl IntoIterator<Item = Variant>) -> Self {
        let n = self.n_inputs;
        *self.combos_mut() = variants.into_iter().map(|v| vec![v; n]).collect();
        self
    }

    /// Per-input layout variants, one array per case - e.g. a contiguous
    /// operand against a broadcast one.
    pub fn mixed<const I: usize>(mut self, combos: impl IntoIterator<Item = [Variant; I]>) -> Self {
        assert_eq!(I, self.n_inputs, "each combo must have one entry per input");
        *self.combos_mut() = combos.into_iter().map(|c| c.to_vec()).collect();
        self
    }

    pub fn sizes(mut self, sizes: impl IntoIterator<Item = SizeSpec>) -> Self {
        let Kind::Fill { sizes: s, .. } = &mut self.kind else {
            panic!("sizes() applies to size sweeps");
        };
        *s = sizes.into_iter().collect();
        self
    }

    pub fn layout_sizes(mut self, sizes: impl IntoIterator<Item = SizeSpec>) -> Self {
        let Kind::Fill { layout_sizes, .. } = &mut self.kind else {
            panic!("layout_sizes() applies to size sweeps");
        };
        *layout_sizes = sizes.into_iter().collect();
        self
    }

    /// A single size rung, for [`vary`](Self::vary).
    pub fn size(self, size: SizeSpec) -> Self {
        self.sizes([size])
    }

    /// Fixed size, walking the `W` axis of `shape` over `values` - "which row
    /// width does this kernel like?". The parameter becomes the x-axis, so
    /// these cases carry no throughput (criterion would plot against it).
    pub fn vary(self, shape: Shape, values: impl IntoIterator<Item = usize>) -> Self {
        assert!(shape.has_w(), "vary() needs a template with a W axis");
        let Kind::Fill { sizes, combos, .. } = self.kind else {
            panic!("vary() turns a size sweep into a fixed-size one");
        };
        assert_eq!(
            sizes.len(),
            1,
            "vary() runs at one size; set it with size()"
        );
        Self {
            n_inputs: self.n_inputs,
            kind: Kind::Vary {
                shape,
                values: values.into_iter().collect(),
                size: sizes[0],
                combos,
            },
        }
    }

    fn combos_mut(&mut self) -> &mut Vec<Vec<Variant>> {
        match &mut self.kind {
            Kind::Fill { combos, .. } | Kind::Vary { combos, .. } => combos,
            Kind::Cases(_) => panic!("explicit cases carry their own layouts"),
        }
    }

    /// True when the group has more than one shape, so ids name the shape.
    pub(crate) fn varies_shape(&self) -> bool {
        matches!(&self.kind, Kind::Fill { shapes, .. } if shapes.len() > 1)
    }

    /// True when the group has more than one layout combo, so ids name it.
    pub(crate) fn varies_layout(&self) -> bool {
        match &self.kind {
            Kind::Fill { combos, .. } | Kind::Vary { combos, .. } => combos.len() > 1,
            Kind::Cases(_) => false,
        }
    }

    /// Every point to measure, in id order: layout combo, then shape, then
    /// size (or `W` value, or case).
    pub(crate) fn points(&self) -> Vec<Point> {
        let mut points = Vec::new();
        match &self.kind {
            Kind::Fill {
                shapes,
                combos,
                sizes,
                layout_sizes,
            } => {
                for (c, combo) in combos.iter().enumerate() {
                    let ladder = if combo.iter().all(|&v| v == Variant::Contig) {
                        sizes
                    } else {
                        layout_sizes
                    };
                    for s in 0..shapes.len() {
                        for step in 0..ladder.len() {
                            points.push(Point {
                                combo: c,
                                shape: s,
                                step,
                            });
                        }
                    }
                }
            }
            Kind::Vary { values, combos, .. } => {
                for c in 0..combos.len() {
                    for step in 0..values.len() {
                        points.push(Point {
                            combo: c,
                            shape: 0,
                            step,
                        });
                    }
                }
            }
            Kind::Cases(cases) => {
                for step in 0..cases.len() {
                    points.push(Point {
                        combo: 0,
                        shape: 0,
                        step,
                    });
                }
            }
        }
        points
    }

    /// One point per distinct shape and layout combo - what a reference
    /// kernel is validated on.
    pub(crate) fn validation_points(&self) -> Vec<Point> {
        let mut seen = Vec::new();
        self.points()
            .into_iter()
            .filter(|p| {
                let key = (p.combo, p.shape);
                let new = !seen.contains(&key);
                seen.push(key);
                new
            })
            .collect()
    }

    /// Turn a point into a concrete case. Compiles skeletons (to size it and
    /// to count the output) but allocates no input data. With `small`, the
    /// case shrinks to [`VALIDATE_ELEMS`] (the smallest case, for explicit
    /// cases) - what validation and `cargo test --benches` run on.
    pub(crate) fn plan<T, B>(
        &self,
        p: Point,
        builder: &dyn Fn(&[Layout]) -> Skeleton<T, B>,
        small: bool,
    ) -> Planned
    where
        T: BenchScalar + ComputeFor<B>,
        B: Backend,
    {
        match &self.kind {
            Kind::Fill {
                shapes,
                combos,
                sizes,
                layout_sizes,
            } => {
                let combo = &combos[p.combo];
                let ladder = if combo.iter().all(|&v| v == Variant::Contig) {
                    sizes
                } else {
                    layout_sizes
                };
                let size = if small {
                    SizeSpec::Elems(VALIDATE_ELEMS)
                } else {
                    ladder[p.step]
                };
                let shape = &shapes[p.shape];
                let n = solve_n::<T, B>(shape, combo, size, builder);
                let layouts = layouts_for::<T>(shape, n, combo);
                fill_planned::<T, B>(
                    shape.label(),
                    combo_label(combo),
                    ladder[p.step].label(),
                    layouts,
                    builder,
                    true,
                )
            }
            Kind::Vary {
                shape,
                values,
                size,
                combos,
            } => {
                let combo = &combos[p.combo];
                let w = values[p.step];
                let realized = shape.with_w(w);
                let size = if small {
                    SizeSpec::Elems(VALIDATE_ELEMS)
                } else {
                    *size
                };
                let n = solve_n::<T, B>(&realized, combo, size, builder);
                let layouts = layouts_for::<T>(&realized, n, combo);
                fill_planned::<T, B>(
                    shape.label(),
                    combo_label(combo),
                    w.to_string(),
                    layouts,
                    builder,
                    false,
                )
            }
            Kind::Cases(cases) => {
                let label = &cases[p.step].label;
                let case = if small {
                    cases.iter().min_by_key(|c| c.buffer_elems()).unwrap()
                } else {
                    &cases[p.step]
                };
                Planned {
                    shape: String::new(),
                    layout: String::new(),
                    param: label.clone(),
                    elems: case.layouts[0].len(),
                    throughput: case.throughput.clone(),
                    bytes: match case.throughput {
                        Some(Throughput::Bytes(b)) => Some(b),
                        _ => None,
                    },
                    contiguous: all_contiguous(&case.layouts),
                    seed: seed_for(label),
                    layouts: case.layouts.clone(),
                }
            }
        }
    }
}

/// A position in a sweep: which layout combo, which shape, which rung (or
/// `W` value, or case).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Point {
    combo: usize,
    shape: usize,
    step: usize,
}

/// A concrete case: layouts decided, nothing allocated.
#[derive(Clone, Debug)]
pub(crate) struct Planned {
    /// Shape template label (`Nx1024`); empty for explicit cases.
    pub shape: String,
    /// Layout combo label (`contig`, `contig+bcast_outer`); empty for
    /// explicit cases.
    pub layout: String,
    /// The criterion parameter: size rung, `W` value or case label.
    pub param: String,
    /// Logical elements of the first input, for the summary.
    pub elems: usize,
    /// What criterion is told; `None` for vary sweeps, whose parameter must
    /// stay the x-axis of the plot.
    pub throughput: Option<Throughput>,
    /// Distinct bytes touched, for the summary's bandwidth column - known
    /// even when criterion gets no throughput.
    pub bytes: Option<u64>,
    /// Every input contiguous from offset 0 - what reference kernels accept.
    pub contiguous: bool,
    pub seed: u64,
    pub layouts: Vec<Layout>,
}

fn layouts_for<T>(shape: &Shape, n: usize, combo: &[Variant]) -> Vec<Layout> {
    let dims = shape.realize(n);
    combo.iter().map(|&v| make_layout::<T>(&dims, v)).collect()
}

fn all_contiguous(layouts: &[Layout]) -> bool {
    layouts.iter().all(|l| l.is_contiguous() && l.offset() == 0)
}

fn seed_for(label: &str) -> u64 {
    let mut h = DefaultHasher::new();
    label.hash(&mut h);
    SEED ^ h.finish()
}

fn fill_planned<T, B>(
    shape: String,
    layout: String,
    param: String,
    layouts: Vec<Layout>,
    builder: &dyn Fn(&[Layout]) -> Skeleton<T, B>,
    with_throughput: bool,
) -> Planned
where
    T: BenchScalar + ComputeFor<B>,
    B: Backend,
{
    let out = builder(&layouts).len();
    let touched: usize = layouts.iter().map(distinct_elems).sum::<usize>() + out;
    let bytes = (touched * size_of::<T>()) as u64;
    Planned {
        seed: seed_for(&format!("{shape}/{layout}/{param}")),
        shape,
        layout,
        param,
        elems: layouts[0].len(),
        throughput: with_throughput.then_some(Throughput::Bytes(bytes)),
        bytes: Some(bytes),
        contiguous: all_contiguous(&layouts),
        layouts,
    }
}

/// Physical working set of one case in bytes: every input allocation plus the
/// output, which is what must fit in a cache for the rung label to be honest.
fn footprint_bytes<T, B>(
    shape: &Shape,
    n: usize,
    combo: &[Variant],
    builder: &dyn Fn(&[Layout]) -> Skeleton<T, B>,
) -> usize
where
    T: BenchScalar + ComputeFor<B>,
    B: Backend,
{
    let layouts = layouts_for::<T>(shape, n, combo);
    let input_elems: usize = layouts.iter().map(buffer_len).sum();
    (input_elems + builder(&layouts).len()) * size_of::<T>()
}

/// The `N` whose footprint hits the rung's byte budget (or whose element
/// count matches an `Elems` rung). Footprint is affine in the element count
/// for every layout this module produces, so two probes pin the line exactly;
/// compiling the skeleton at the probe sizes is what picks up the output's
/// contribution (reductions shrink it, and only the plan knows by how much).
fn solve_n<T, B>(
    shape: &Shape,
    combo: &[Variant],
    size: SizeSpec,
    builder: &dyn Fn(&[Layout]) -> Skeleton<T, B>,
) -> usize
where
    T: BenchScalar + ComputeFor<B>,
    B: Backend,
{
    let Some(budget) = size.budget_bytes() else {
        let SizeSpec::Elems(e) = size else {
            unreachable!()
        };
        return shape.n_for(e);
    };

    let n1 = shape.n_for((shape.fixed_product() * 8).max(512));
    let n2 = shape.n_for(4 * shape.elems(n1));
    let (e1, e2) = (shape.elems(n1), shape.elems(n2));
    assert!(e2 > e1, "probe sizes collapsed for shape {}", shape.label());

    let f1 = footprint_bytes::<T, B>(shape, n1, combo, builder) as f64;
    let f2 = footprint_bytes::<T, B>(shape, n2, combo, builder) as f64;
    let slope = (f2 - f1) / (e2 - e1) as f64;
    assert!(
        slope > 0.0,
        "footprint does not grow with size; this workload cannot be size-swept"
    );
    let intercept = f1 - slope * e1 as f64;
    let target = ((budget as f64 - intercept) / slope).max(0.0) as usize;
    shape.n_for(target)
}

/// Allocate and fill the inputs of a planned case.
pub(crate) fn make_inputs<T, B>(planned: &Planned) -> Vec<Tensor<T, B>>
where
    T: BenchScalar + ComputeFor<B>,
    B: Backend,
{
    let mut rng = StdRng::seed_from_u64(planned.seed);
    planned
        .layouts
        .iter()
        .map(|l| {
            let buffer: Vec<T> = (0..buffer_len(l)).map(|_| T::random(&mut rng)).collect();
            Tensor::from_vec_with_layout_in(buffer, l.clone())
        })
        .collect()
}
