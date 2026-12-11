//! What gets timed: the line kinds and the lazy-case machinery they share.
//!
//! A *line* is one implementation measured across every case of its group's
//! sweep: `pure/f32` (the skeleton on `CpuPure`), `base/f32` (a reference
//! kernel), and so on. Lines are type-erased behind [`Line`] so a group can
//! hold lines of every element type and backend at once.
//!
//! # Laziness
//!
//! Criterion only calls a benchmark's closure when its id matches the
//! command-line filter. So a line registers each case with criterion having
//! done nothing but planning (sizes, layouts, throughput - no input data), and
//! builds the case inside the closure on its first call: inputs allocated,
//! preconditions checked, reference kernel validated. A filtered-out case
//! costs a skeleton compile and nothing else, and each case's inputs are
//! freed as soon as its benchmark finishes.
//!
//! # Reference lines
//!
//! `custom` and `plain` lines are checked against the group's oracle - the
//! untagged skeleton line on `CpuPure` for the same element type - before
//! their first case is timed, on every shape and layout of the sweep at a
//! small size. A kernel that computes the wrong thing usually computes it
//! faster, and its ratio would look like a win. They only run on contiguous,
//! offset-0 cases: they read flat slices.

use std::any::{Any, TypeId};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::hint::black_box;
use std::rc::Rc;
use std::sync::Arc;

use candela::backend::{Backend, ComputeFor, CpuPure};
use candela::custom_kernel::TensorIn;
use candela::skeleton::{MemoryMetrics, Skeleton, SkeletonSlot};
use candela::{Dimension, Layout, Tensor};
use criterion::measurement::WallTime;
use criterion::{Bencher, BenchmarkGroup, BenchmarkId};

use super::scalar::{BenchScalar, assert_agrees};
use super::sweep::{Planned, Point, Sweep, make_inputs};

pub(crate) type Builder<T, B> = Rc<dyn Fn(&[Layout]) -> Skeleton<T, B>>;
pub(crate) type Oracle<T> = Builder<T, CpuPure>;
pub(crate) type Expect = (Rc<dyn Fn(&MemoryMetrics) -> bool>, String);
pub(crate) type Kernel<T> = Arc<dyn Fn(&[TensorIn<'_, T>], &mut [T]) + Send + Sync>;
pub(crate) type PlainKernel<T> = Rc<dyn Fn(&[&[T]], &mut [T])>;
pub(crate) type Routine<T, B> = Rc<dyn Fn(&mut BuiltCase<T, B>, &mut Bencher<'_, WallTime>)>;

/// A case as a [`routine`](super::registry::Group::routine) line receives it.
pub struct BuiltCase<T, B: Backend> {
    pub skeleton: Skeleton<T, B>,
    pub inputs: Vec<Tensor<T, B>>,
}

/// `impl/dtype[/tag]`: the part of the criterion function id that names the
/// line. The group appends shape and layout segments when its sweep varies
/// them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LineName {
    pub imp: String,
    pub dtype: String,
    pub tag: Option<String>,
}

impl LineName {
    pub fn base(&self) -> String {
        match &self.tag {
            Some(tag) => format!("{}/{}/{}", self.imp, self.dtype, tag),
            None => format!("{}/{}", self.imp, self.dtype),
        }
    }
}

/// One measured benchmark, as the summary sees it.
#[derive(Clone, Debug)]
pub struct Record {
    pub full_id: String,
    pub group: String,
    pub line: LineName,
    pub shape: String,
    pub layout: String,
    pub param: String,
    pub elems: usize,
    pub throughput: Option<criterion::Throughput>,
    pub bytes: Option<u64>,
}

/// Untagged skeleton lines, keyed by `(T, B)`; reference lines look up the
/// `CpuPure` one for their element type.
#[derive(Default)]
pub(crate) struct Oracles(HashMap<TypeId, Box<dyn Any>>);

impl Oracles {
    pub fn insert<T: 'static, B: Backend + 'static>(
        &mut self,
        builder: Builder<T, B>,
        group: &str,
    ) {
        let previous = self.0.insert(TypeId::of::<(T, B)>(), Box::new(builder));
        assert!(
            previous.is_none(),
            "group {group} has two untagged skeleton lines for the same cell; tag one"
        );
    }

    pub fn get<T: 'static>(&self, group: &str, line: &str) -> Oracle<T> {
        self.0
            .get(&TypeId::of::<(T, CpuPure)>())
            .and_then(|b| b.downcast_ref::<Oracle<T>>())
            .cloned()
            .unwrap_or_else(|| {
                panic!(
                    "reference line {group}/{line} needs an untagged `pure/<dtype>` skeleton \
                     line in its group to validate against and take its output shape from"
                )
            })
    }
}

/// What a line needs from its group while it registers benchmarks.
pub(crate) struct RunCtx<'a, 'c> {
    pub cg: &'a mut BenchmarkGroup<'c, WallTime>,
    pub group: &'a str,
    pub sweep: &'a Sweep,
    pub oracles: &'a Oracles,
    pub test_mode: bool,
    pub ran: &'a RefCell<Vec<Record>>,
}

pub(crate) trait Line {
    fn name(&self) -> &LineName;
    /// Every case this line measures, planned but not built.
    fn plan_all(&self, sweep: &Sweep, oracles: &Oracles, group: &str) -> Vec<Planned>;
    fn run(&self, ctx: &mut RunCtx<'_, '_>);
}

/// The criterion function id: line name plus the shape and layout segments
/// the group's sweep varies.
fn function_id(sweep: &Sweep, name: &LineName, planned: &Planned) -> String {
    let mut f = name.base();
    if sweep.varies_shape() {
        f.push('/');
        f.push_str(&planned.shape);
    }
    if sweep.varies_layout() {
        f.push('/');
        f.push_str(&planned.layout);
    }
    f
}

pub(crate) fn record(group: &str, sweep: &Sweep, name: &LineName, planned: &Planned) -> Record {
    let function = function_id(sweep, name, planned);
    Record {
        full_id: format!("{group}/{function}/{}", planned.param),
        group: group.to_string(),
        line: name.clone(),
        shape: planned.shape.clone(),
        layout: planned.layout.clone(),
        param: planned.param.clone(),
        elems: planned.elems,
        throughput: planned.throughput.clone(),
        bytes: planned.bytes,
    }
}

/// Registers one criterion benchmark per planned case. `build` runs on the
/// first call of a case's closure (so only for cases the filter selects);
/// `validate` runs once, before the first case of the line is built.
fn run_points<S>(
    ctx: &mut RunCtx<'_, '_>,
    name: &LineName,
    points: Vec<(Point, Planned)>,
    small: &dyn Fn(Point) -> Planned,
    validate: &dyn Fn(),
    build: &dyn Fn(&Planned) -> S,
    measure: &dyn Fn(&mut S, &mut Bencher<'_, WallTime>),
) {
    let validated = Cell::new(false);
    let (group, sweep, test_mode, ran) = (ctx.group, ctx.sweep, ctx.test_mode, ctx.ran);

    for (p, planned) in points {
        let function = function_id(sweep, name, &planned);
        if let Some(t) = &planned.throughput {
            ctx.cg.throughput(t.clone());
        }
        let rec = record(group, sweep, name, &planned);

        let mut state: Option<S> = None;
        ctx.cg
            .bench_function(BenchmarkId::new(function, &planned.param), |b| {
                let s = state.get_or_insert_with(|| {
                    if !validated.replace(true) {
                        validate();
                    }
                    ran.borrow_mut().push(rec.clone());
                    // `cargo test --benches` runs each case once to prove it
                    // works; the small twin proves the same thing faster.
                    let target = if test_mode { small(p) } else { planned.clone() };
                    build(&target)
                });
                measure(s, b);
            });
    }
}

/// Turns a workload closure into a skeleton builder: one slot per layout, the
/// workload's output compiled over them.
pub(crate) fn builder_from<T, B, F>(workload: F) -> Builder<T, B>
where
    T: BenchScalar + ComputeFor<B>,
    B: Backend + 'static,
    F: Fn(&[SkeletonSlot<T, B>]) -> candela::skeleton::SkeletonPromise<T, B> + 'static,
{
    Rc::new(move |layouts: &[Layout]| {
        let slots: Vec<SkeletonSlot<T, B>> = layouts
            .iter()
            .map(|l| SkeletonSlot::new(l.clone()))
            .collect();
        workload(&slots)
            .into_skeleton(&slots)
            .expect("the workload did not compile into a skeleton")
    })
}

// ── skeleton lines ──────────────────────────────────────────────────────

struct SkelState<T, B: Backend> {
    skeleton: Skeleton<T, B>,
    inputs: Vec<Tensor<T, B>>,
    /// `run_into_with` state: the arena and the output buffer handed back
    /// every iteration.
    reuse: Option<(Vec<T>, Option<Vec<T>>)>,
}

fn build_skel<T, B>(
    builder: &Builder<T, B>,
    planned: &Planned,
    reuse: bool,
    expects: &[Expect],
    line: &str,
) -> SkelState<T, B>
where
    T: BenchScalar + ComputeFor<B>,
    B: Backend,
{
    let skeleton = builder(&planned.layouts);
    if !expects.is_empty() {
        let metrics = skeleton.memory_report();
        for (holds, what) in expects {
            assert!(
                holds(&metrics),
                "[{line}/{}] precondition failed: {what}\n{metrics:?}",
                planned.param
            );
        }
    }

    let inputs = make_inputs::<T, B>(planned);
    let reuse = reuse.then(|| {
        // `arena_aligned` includes the slack the executor needs to shift the
        // arena onto its alignment, so any allocation of this size fits.
        let mut arena = vec![T::default(); skeleton.memory_report().arena_aligned];
        // One untimed run produces a full-length output buffer with its pages
        // already faulted in, so the first timed iteration is in steady state.
        let refs: Vec<&Tensor<T, B>> = inputs.iter().collect();
        let warm = skeleton
            .run_into_with(&refs, Vec::new(), &mut arena)
            .unwrap();
        let out = warm.try_into_buffer().unwrap_or_else(|| {
            panic!(
                "[{line}] a _reuse line needs a skeleton that owns its output buffer; \
                 this one returns a buffer shared with something else"
            )
        });
        (arena, Some(out))
    });

    SkelState {
        skeleton,
        inputs,
        reuse,
    }
}

fn measure_skel<T, B>(state: &mut SkelState<T, B>, b: &mut Bencher<'_, WallTime>)
where
    T: BenchScalar + ComputeFor<B>,
    B: Backend,
{
    let SkelState {
        skeleton,
        inputs,
        reuse,
    } = state;
    let refs: Vec<&Tensor<T, B>> = inputs.iter().collect();
    match reuse {
        None => b.iter(|| skeleton.run(black_box(&refs)).unwrap()),
        Some((arena, out)) => b.iter(|| {
            let buffer = out.take().expect("output buffer was not handed back");
            let result = skeleton
                .run_into_with(black_box(&refs), buffer, arena)
                .unwrap();
            *out = result.try_into_buffer();
        }),
    }
}

/// `Skeleton::run` (or `run_into_with`, for `_reuse` lines) on the group's
/// workload.
pub(crate) struct SkeletonLine<T, B: Backend> {
    pub name: LineName,
    pub builder: Builder<T, B>,
    pub reuse: bool,
    pub expects: Vec<Expect>,
}

impl<T, B> Line for SkeletonLine<T, B>
where
    T: BenchScalar + ComputeFor<B>,
    B: Backend + 'static,
{
    fn name(&self) -> &LineName {
        &self.name
    }

    fn plan_all(&self, sweep: &Sweep, _: &Oracles, _: &str) -> Vec<Planned> {
        sweep
            .points()
            .into_iter()
            .map(|p| sweep.plan(p, &*self.builder, false))
            .collect()
    }

    fn run(&self, ctx: &mut RunCtx<'_, '_>) {
        let sweep = ctx.sweep;
        let builder = &*self.builder;
        let points = sweep
            .points()
            .into_iter()
            .map(|p| (p, sweep.plan(p, builder, false)))
            .collect();
        let line = format!("{}/{}", ctx.group, self.name.base());

        run_points(
            ctx,
            &self.name,
            points,
            &|p| sweep.plan(p, builder, true),
            &|| {},
            &|planned| build_skel(&self.builder, planned, self.reuse, &self.expects, &line),
            &measure_skel,
        );
    }
}

// ── reference lines ─────────────────────────────────────────────────────

/// Plans every contiguous case of the sweep against the oracle.
fn contiguous_points<T>(sweep: &Sweep, oracle: &Oracle<T>, line: &str) -> Vec<(Point, Planned)>
where
    T: BenchScalar + ComputeFor<CpuPure>,
{
    let points: Vec<(Point, Planned)> = sweep
        .points()
        .into_iter()
        .map(|p| (p, sweep.plan(p, &**oracle, false)))
        .filter(|(_, planned)| planned.contiguous)
        .collect();
    assert!(
        !points.is_empty(),
        "reference line {line} has no contiguous case in its group"
    );
    points
}

/// What a reference line produced on a planned case's inputs.
type Produce<'a, T> = dyn Fn(&Planned, &[Tensor<T, CpuPure>]) -> Vec<T> + 'a;

/// Runs the oracle and `got` on every contiguous shape/layout of the sweep at
/// the small size, and panics on the first disagreement.
fn validate_against<T>(sweep: &Sweep, oracle: &Oracle<T>, line: &str, got: &Produce<'_, T>)
where
    T: BenchScalar + ComputeFor<CpuPure>,
{
    for p in sweep.validation_points() {
        let planned = sweep.plan(p, &**oracle, true);
        if !planned.contiguous {
            continue;
        }
        let inputs = make_inputs::<T, CpuPure>(&planned);
        let refs: Vec<&Tensor<T, CpuPure>> = inputs.iter().collect();
        let expected = oracle(&planned.layouts)
            .run(&refs)
            .expect("skeleton failed on its own inputs");
        let case = format!("{}/{}/{}", planned.shape, planned.layout, planned.param);
        assert_agrees(&got(&planned, &inputs), expected.data(), line, &case);
    }
}

/// Wraps a reference kernel as a custom graph op, so it runs through the same
/// `Skeleton::run` path - same output allocation, same fixed per-run cost - as
/// the skeleton line it is compared against. The gap between the two lines is
/// then down to the kernel alone.
fn reference_builder<T>(oracle: Oracle<T>, kernel: Kernel<T>) -> Builder<T, CpuPure>
where
    T: BenchScalar + ComputeFor<CpuPure>,
{
    Rc::new(move |layouts: &[Layout]| {
        let shape = oracle(layouts).shape().to_vec();
        let slots: Vec<SkeletonSlot<T, CpuPure>> = layouts
            .iter()
            .map(|l| SkeletonSlot::new(l.clone()))
            .collect();
        let others: Vec<&SkeletonSlot<T, CpuPure>> = slots[1..].iter().collect();
        let kernel = kernel.clone();

        slots[0]
            .custom(
                &others,
                move |out, _, ins| kernel(ins, out),
                move |_| Ok(shape.clone()),
            )
            .expect("reference op rejected its own output shape")
            .into_skeleton(&slots)
            .unwrap()
    })
}

/// A reference kernel run as a custom graph op.
pub(crate) struct CustomLine<T> {
    pub name: LineName,
    pub kernel: Kernel<T>,
    pub reuse: bool,
}

impl<T> Line for CustomLine<T>
where
    T: BenchScalar + ComputeFor<CpuPure>,
{
    fn name(&self) -> &LineName {
        &self.name
    }

    fn plan_all(&self, sweep: &Sweep, oracles: &Oracles, group: &str) -> Vec<Planned> {
        let oracle = oracles.get::<T>(group, &self.name.base());
        let line = format!("{group}/{}", self.name.base());
        contiguous_points(sweep, &oracle, &line)
            .into_iter()
            .map(|(_, planned)| planned)
            .collect()
    }

    fn run(&self, ctx: &mut RunCtx<'_, '_>) {
        let sweep = ctx.sweep;
        let line = format!("{}/{}", ctx.group, self.name.base());
        let oracle = ctx.oracles.get::<T>(ctx.group, &self.name.base());
        let points = contiguous_points(sweep, &oracle, &line);
        let reference = reference_builder(oracle.clone(), self.kernel.clone());

        run_points(
            ctx,
            &self.name,
            points,
            &|p| sweep.plan(p, &*oracle, true),
            &|| {
                validate_against(sweep, &oracle, &line, &|planned, inputs| {
                    let refs: Vec<&Tensor<T, CpuPure>> = inputs.iter().collect();
                    reference(&planned.layouts)
                        .run(&refs)
                        .expect("reference skeleton failed on the benched inputs")
                        .data()
                        .to_vec()
                })
            },
            &|planned| build_skel(&reference, planned, self.reuse, &[], &line),
            &measure_skel,
        );
    }
}

/// A fresh output buffer of `len` elements, left uninitialized. This mirrors
/// the executor (`src/tensor/executor.rs`), which hands kernels an
/// uninitialized buffer: a zeroed one would add a write pass the skeleton
/// line does not pay. Every plain kernel must write every element.
#[allow(clippy::uninit_vec)]
fn fresh_output<T>(len: usize) -> Vec<T> {
    let mut buffer = Vec::with_capacity(len);
    unsafe { buffer.set_len(len) };
    buffer
}

struct PlainState<T> {
    inputs: Vec<Tensor<T, CpuPure>>,
    out_len: usize,
}

/// A reference kernel run as a plain loop outside the graph. Only for lines
/// that must not pay `Skeleton::run`'s fixed per-run cost because that cost is
/// what they are measured against (`overhead/run_floor`).
pub(crate) struct PlainLine<T> {
    pub name: LineName,
    pub kernel: PlainKernel<T>,
}

impl<T> Line for PlainLine<T>
where
    T: BenchScalar + ComputeFor<CpuPure>,
{
    fn name(&self) -> &LineName {
        &self.name
    }

    fn plan_all(&self, sweep: &Sweep, oracles: &Oracles, group: &str) -> Vec<Planned> {
        let oracle = oracles.get::<T>(group, &self.name.base());
        let line = format!("{group}/{}", self.name.base());
        contiguous_points(sweep, &oracle, &line)
            .into_iter()
            .map(|(_, planned)| planned)
            .collect()
    }

    fn run(&self, ctx: &mut RunCtx<'_, '_>) {
        let sweep = ctx.sweep;
        let line = format!("{}/{}", ctx.group, self.name.base());
        let oracle = ctx.oracles.get::<T>(ctx.group, &self.name.base());
        let points = contiguous_points(sweep, &oracle, &line);
        let kernel = &self.kernel;

        run_points(
            ctx,
            &self.name,
            points,
            &|p| sweep.plan(p, &*oracle, true),
            &|| {
                validate_against(sweep, &oracle, &line, &|planned, inputs| {
                    let data: Vec<&[T]> = inputs.iter().map(|t| t.data()).collect();
                    let mut out = vec![T::default(); oracle(&planned.layouts).len()];
                    kernel(&data, &mut out);
                    out
                })
            },
            &|planned| PlainState {
                inputs: make_inputs::<T, CpuPure>(planned),
                out_len: oracle(&planned.layouts).len(),
            },
            &|state: &mut PlainState<T>, b| {
                // Built once per sample batch, outside the timed loop, so the
                // tiny rungs measure the kernel rather than this bookkeeping.
                let data: Vec<&[T]> = state.inputs.iter().map(|t| t.data()).collect();
                let out_len = state.out_len;
                b.iter(|| {
                    let mut out = fresh_output::<T>(out_len);
                    kernel(black_box(&data), black_box(&mut out));
                    out
                })
            },
        );
    }
}

// ── routine lines ───────────────────────────────────────────────────────

/// The escape hatch: the harness sizes and builds the case, the line owns the
/// timed loop.
pub(crate) struct RoutineLine<T, B: Backend> {
    pub name: LineName,
    pub builder: Builder<T, B>,
    pub routine: Routine<T, B>,
}

impl<T, B> Line for RoutineLine<T, B>
where
    T: BenchScalar + ComputeFor<B>,
    B: Backend + 'static,
{
    fn name(&self) -> &LineName {
        &self.name
    }

    fn plan_all(&self, sweep: &Sweep, _: &Oracles, _: &str) -> Vec<Planned> {
        sweep
            .points()
            .into_iter()
            .map(|p| sweep.plan(p, &*self.builder, false))
            .collect()
    }

    fn run(&self, ctx: &mut RunCtx<'_, '_>) {
        let sweep = ctx.sweep;
        let builder = &*self.builder;
        let points = sweep
            .points()
            .into_iter()
            .map(|p| (p, sweep.plan(p, builder, false)))
            .collect();
        let routine = &self.routine;

        run_points(
            ctx,
            &self.name,
            points,
            &|p| sweep.plan(p, builder, true),
            &|| {},
            &|planned| BuiltCase {
                skeleton: builder(&planned.layouts),
                inputs: make_inputs::<T, B>(planned),
            },
            &|case, b| routine(case, b),
        );
    }
}
