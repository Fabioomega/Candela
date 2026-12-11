//! Groups and lines: registered first, run later.
//!
//! Bench files never touch criterion. They describe groups on a [`Suite`] -
//! `s.group(name, sweep)` - and add lines to them, in any order. When every
//! file has registered, [`Suite::run`] opens each criterion group exactly
//! once and runs all of its lines, so every line of a group lands in the same
//! summary plot. (Criterion writes a group's comparison plot from a single
//! `BenchmarkGroup`; opening the same name twice makes the last one win.)
//!
//! # Ids
//!
//! `<group>/<impl>/<dtype>[/<tag>][/<shape>][/<layout>]/<param>`, where the
//! shape and layout segments appear only when the group's sweep varies them,
//! and `<param>` is the size rung, the `W` value or the case label. Criterion
//! plots each function id as one line against the parameter, so everything
//! that should be a separate line is in the function id.

use std::cell::RefCell;
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::Arc;

use candela::backend::{Backend, ComputeFor, CpuPure};
use candela::custom_kernel::TensorIn;
use candela::skeleton::{MemoryMetrics, SkeletonPromise, SkeletonSlot};
use criterion::measurement::WallTime;
use criterion::{AxisScale, Bencher, Criterion, PlotConfiguration};

use super::line::{
    Builder, BuiltCase, CustomLine, Expect, Line, LineName, Oracles, PlainLine, Record,
    RoutineLine, RunCtx, SkeletonLine, builder_from, record,
};
use super::scalar::BenchScalar;
use super::sweep::Sweep;

/// What the ratio column of a group's summary table is relative to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Baseline {
    /// Another line of the same dtype on the same case (e.g. `"base"`).
    Line(&'static str),
    /// The same line on the same size with this layout (e.g. `"contig"`),
    /// per element.
    Layout(&'static str),
    /// The same line, shape and layout at this parameter value (e.g. the
    /// `W` value `"1024"` of a width sweep), per element.
    Param(&'static str),
    /// No ratio column.
    None,
}

/// How long criterion spends on each case.
#[derive(Clone, Copy, Debug)]
enum Tier {
    Fast,
    Heavy,
}

/// A backend and element type pair - `pure/f32` - as handed out by
/// [`for_cells!`](crate::harness::for_cells). Typed, so a workload closure
/// passed with it needs no annotations.
pub struct Cell<T, B> {
    imp: &'static str,
    dtype: &'static str,
    _types: PhantomData<fn() -> (T, B)>,
}

impl<T, B> Cell<T, B> {
    pub fn new(imp: &'static str, dtype: &'static str) -> Self {
        Self {
            imp,
            dtype,
            _types: PhantomData,
        }
    }
}

impl<T, B> Clone for Cell<T, B> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T, B> Copy for Cell<T, B> {}

/// An element type - `f32` - as handed out by
/// [`for_dtypes!`](crate::harness::for_dtypes).
pub struct Dtype<T> {
    label: &'static str,
    _type: PhantomData<fn() -> T>,
}

impl<T> Dtype<T> {
    pub fn new(label: &'static str) -> Self {
        Self {
            label,
            _type: PhantomData,
        }
    }
}

impl<T> Clone for Dtype<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for Dtype<T> {}

/// Every group of the suite, in registration order.
#[derive(Default)]
pub struct Suite {
    groups: Vec<Group>,
}

impl Suite {
    pub fn new() -> Self {
        Self::default()
    }

    /// Declares a group. One group answers one question and has at most one
    /// baseline; a name may only be declared once.
    pub fn group(&mut self, name: impl Into<String>, sweep: Sweep) -> &mut Group {
        let name = name.into();
        assert!(
            self.groups.iter().all(|g| g.name != name),
            "group {name} is declared twice; add every line to one declaration"
        );
        self.groups.push(Group {
            name,
            sweep,
            tier: Tier::Fast,
            baseline: None,
            lines: Vec::new(),
            oracles: Oracles::default(),
        });
        self.groups.last_mut().unwrap()
    }

    pub(crate) fn groups(&self) -> &[Group] {
        &self.groups
    }

    /// Opens each criterion group once and runs every line of it. Returns the
    /// benchmarks criterion actually ran (those the filter selected).
    pub(crate) fn run(&self, c: &mut Criterion, test_mode: bool) -> Vec<Record> {
        let ran = RefCell::new(Vec::new());
        for g in &self.groups {
            let mut cg = c.benchmark_group(&g.name);
            cg.plot_config(PlotConfiguration::default().summary_scale(AxisScale::Logarithmic));
            match g.tier {
                Tier::Fast => {
                    cg.sample_size(50)
                        .warm_up_time(std::time::Duration::from_millis(500))
                        .measurement_time(std::time::Duration::from_millis(1500));
                }
                Tier::Heavy => {
                    cg.sample_size(10)
                        .warm_up_time(std::time::Duration::from_secs(1))
                        .measurement_time(std::time::Duration::from_secs(3));
                }
            }

            let mut ctx = RunCtx {
                cg: &mut cg,
                group: &g.name,
                sweep: &g.sweep,
                oracles: &g.oracles,
                test_mode,
                ran: &ran,
            };
            for line in &g.lines {
                line.run(&mut ctx);
            }
            cg.finish();
        }
        ran.into_inner()
    }

    /// Every benchmark of the suite, planned but not run - what the
    /// report-only mode matches against results on disk.
    pub(crate) fn plan_all(&self) -> Vec<Record> {
        let mut records = Vec::new();
        for g in &self.groups {
            for line in &g.lines {
                for planned in line.plan_all(&g.sweep, &g.oracles, &g.name) {
                    records.push(record(&g.name, &g.sweep, line.name(), &planned));
                }
            }
        }
        records
    }
}

/// One criterion group: a sweep and the lines measured across it.
pub struct Group {
    pub(crate) name: String,
    sweep: Sweep,
    tier: Tier,
    baseline: Option<Baseline>,
    lines: Vec<Box<dyn Line>>,
    oracles: Oracles,
}

impl Group {
    /// Fewer, longer samples - for cases that take milliseconds or more.
    pub fn heavy(&mut self) -> &mut Self {
        self.tier = Tier::Heavy;
        self
    }

    /// Overrides the default baseline: `Line("base")` when the group has a
    /// `base` line, else `Layout("contig")` when it sweeps layouts, else none.
    pub fn baseline(&mut self, baseline: Baseline) -> &mut Self {
        self.baseline = Some(baseline);
        self
    }

    pub(crate) fn effective_baseline(&self) -> Baseline {
        if let Some(b) = self.baseline {
            return b;
        }
        if self.lines.iter().any(|l| l.name().imp == "base") {
            Baseline::Line("base")
        } else if self.sweep.varies_layout() {
            Baseline::Layout("contig")
        } else {
            Baseline::None
        }
    }

    /// `Skeleton::run` on `workload`, which gets one slot per input and
    /// returns the output. Registered when the returned handle is dropped.
    pub fn skeleton<T, B, F>(&mut self, cell: Cell<T, B>, workload: F) -> SkeletonHandle<'_, T, B>
    where
        T: BenchScalar + ComputeFor<B>,
        B: Backend + 'static,
        F: Fn(&[SkeletonSlot<T, B>]) -> SkeletonPromise<T, B> + 'static,
    {
        SkeletonHandle {
            imp: cell.imp,
            dtype: cell.dtype,
            builder: builder_from(workload),
            tag: None,
            reuse: false,
            expects: Vec::new(),
            group: self,
        }
    }

    /// A reference kernel run as a custom graph op, through the same
    /// `Skeleton::run` path as the skeleton lines. `ins[k].data()` is input
    /// `k`, contiguous from offset 0; the kernel must write every output
    /// element. Validated against the group's `pure/<dtype>` line.
    pub fn custom<T, K>(
        &mut self,
        dtype: Dtype<T>,
        imp: &'static str,
        kernel: K,
    ) -> CustomHandle<'_, T>
    where
        T: BenchScalar + ComputeFor<CpuPure>,
        K: Fn(&[TensorIn<'_, T>], &mut [T]) + Send + Sync + 'static,
    {
        CustomHandle {
            imp,
            dtype: dtype.label,
            kernel: Arc::new(kernel),
            tag: None,
            reuse: false,
            group: self,
        }
    }

    /// A reference kernel run as a plain loop outside the graph, into a fresh
    /// output buffer every iteration. Only for baselines that must not pay
    /// `Skeleton::run`'s fixed per-run cost. Validated like [`custom`](Self::custom).
    pub fn plain<T, K>(&mut self, dtype: Dtype<T>, imp: &'static str, kernel: K)
    where
        T: BenchScalar + ComputeFor<CpuPure>,
        K: Fn(&[&[T]], &mut [T]) + 'static,
    {
        self.lines.push(Box::new(PlainLine {
            name: LineName {
                imp: imp.to_string(),
                dtype: dtype.label.to_string(),
                tag: None,
            },
            kernel: Rc::new(kernel),
        }));
    }

    /// The escape hatch: the harness sizes and builds each case of
    /// `workload`, `routine` owns the timed loop.
    pub fn routine<T, B, F, R>(&mut self, cell: Cell<T, B>, tag: &str, workload: F, routine: R)
    where
        T: BenchScalar + ComputeFor<B>,
        B: Backend + 'static,
        F: Fn(&[SkeletonSlot<T, B>]) -> SkeletonPromise<T, B> + 'static,
        R: Fn(&mut BuiltCase<T, B>, &mut Bencher<'_, WallTime>) + 'static,
    {
        self.lines.push(Box::new(RoutineLine {
            name: LineName {
                imp: cell.imp.to_string(),
                dtype: cell.dtype.to_string(),
                tag: Some(tag.to_string()),
            },
            builder: builder_from(workload),
            routine: Rc::new(routine),
        }));
    }
}

/// A skeleton line being configured; registered when dropped.
pub struct SkeletonHandle<'g, T: BenchScalar + ComputeFor<B>, B: Backend + 'static> {
    group: &'g mut Group,
    imp: &'static str,
    dtype: &'static str,
    builder: Builder<T, B>,
    tag: Option<String>,
    reuse: bool,
    expects: Vec<Expect>,
}

impl<T: BenchScalar + ComputeFor<B>, B: Backend + 'static> SkeletonHandle<'_, T, B> {
    /// Also registers the `<impl>_reuse` twin: `run_into_with`, with the
    /// output buffer and arena allocated once and handed back every
    /// iteration. `<impl>` minus `<impl>_reuse` is what the allocations cost.
    pub fn and_reuse(&mut self) -> &mut Self {
        self.reuse = true;
        self
    }

    /// Appends `/<tag>` to the line name - for two workloads in one group.
    /// A tagged line is never the group's validation oracle.
    pub fn tag(&mut self, tag: &str) -> &mut Self {
        self.tag = Some(tag.to_string());
        self
    }

    /// A precondition on the compiled skeleton of every case: when it fails,
    /// the case measures something other than what the group claims, so the
    /// run stops.
    pub fn expect_memory(
        &mut self,
        holds: impl Fn(&MemoryMetrics) -> bool + 'static,
        what: &str,
    ) -> &mut Self {
        self.expects.push((Rc::new(holds), what.to_string()));
        self
    }
}

impl<T: BenchScalar + ComputeFor<B>, B: Backend + 'static> Drop for SkeletonHandle<'_, T, B> {
    fn drop(&mut self) {
        let tag = self.tag.take();
        if tag.is_none() {
            self.group
                .oracles
                .insert::<T, B>(self.builder.clone(), &self.group.name);
        }
        let mut push = |imp: String, reuse: bool| {
            self.group.lines.push(Box::new(SkeletonLine {
                name: LineName {
                    imp,
                    dtype: self.dtype.to_string(),
                    tag: tag.clone(),
                },
                builder: self.builder.clone(),
                reuse,
                expects: self.expects.clone(),
            }));
        };
        push(self.imp.to_string(), false);
        if self.reuse {
            push(format!("{}_reuse", self.imp), true);
        }
    }
}

/// A custom-op reference line being configured; registered when dropped.
pub struct CustomHandle<'g, T: BenchScalar + ComputeFor<CpuPure>> {
    group: &'g mut Group,
    imp: &'static str,
    dtype: &'static str,
    kernel: super::line::Kernel<T>,
    tag: Option<String>,
    reuse: bool,
}

impl<T: BenchScalar + ComputeFor<CpuPure>> CustomHandle<'_, T> {
    /// Also registers the `<impl>_reuse` twin (see
    /// [`SkeletonHandle::and_reuse`]).
    pub fn and_reuse(&mut self) -> &mut Self {
        self.reuse = true;
        self
    }

    /// Appends `/<tag>` to the line name.
    pub fn tag(&mut self, tag: &str) -> &mut Self {
        self.tag = Some(tag.to_string());
        self
    }
}

impl<T: BenchScalar + ComputeFor<CpuPure>> Drop for CustomHandle<'_, T> {
    fn drop(&mut self) {
        let tag = self.tag.take();
        let mut push = |imp: String, reuse: bool| {
            self.group.lines.push(Box::new(CustomLine {
                name: LineName {
                    imp,
                    dtype: self.dtype.to_string(),
                    tag: tag.clone(),
                },
                kernel: self.kernel.clone(),
                reuse,
            }));
        };
        push(self.imp.to_string(), false);
        if self.reuse {
            push(format!("{}_reuse", self.imp), true);
        }
    }
}
