# Benchmarks

One target, `bench_main`, containing every group. `benches/harness/` decides
*how* things are measured (sizing, layouts, pinning, the summary table);
`benches/ops/` says *what* is measured, one module per category.

```
cargo bench                          # everything (~1500 benchmarks)
cargo bench --features mkl           # adds the CpuMkl lines to every group
cargo bench -- "reduce/sum/"         # one group
cargo test --benches                 # run every case once, small: checks every reference kernel
```

Every run ends with a summary table (also written to
`target/criterion/candela/summary.md`). To redraw it from results already on
disk, without running anything:

```
CANDELA_BENCH_REPORT="reduce/" cargo bench
```

## Pinning

The bench binary pins itself to the performance cores before anything runs
and sizes rayon's pool to match - no wrapper script needed. On a hybrid CPU it
detects the P cores; to choose the set yourself, put it in the machine-local
`.cargo/config.toml`:

```toml
[env]
CANDELA_BENCH_CPUS = "0-11"   # or "all" to run unpinned
```

`RAYON_NUM_THREADS`, if set, still decides the pool size. The CPU set used is
recorded in the summary header. How it works is explained at the top of
`harness/pin.rs`.

## Reading a group

Ids are `<group>/<impl>/<dtype>[/<tag>][/<shape>][/<layout>]/<size>`. The
shape and layout segments only appear in groups that vary them. Inside a
group, each line (`pure/f32`, `base/f32`, `pure/f32/step`, ...) is one curve
of criterion's comparison plot.

| Line | What it is |
|---|---|
| `pure/<dtype>`, `mkl/<dtype>` | `Skeleton::run` on `CpuPure` / `CpuMkl` (mkl only under `--features mkl`) |
| `pure_reuse/<dtype>`, ... | `Skeleton::run_into_with`: output buffer and arena allocated once and handed back every iteration. `pure` minus `pure_reuse` is what the allocations cost |
| `base/<dtype>` | plain scalar loop, run as a custom graph op through the same `Skeleton::run` path, so the gap to `pure` is the kernel alone |
| `base_reuse/<dtype>` | the same kernel with the output buffer allocated once |
| `simd/<dtype>` | hand-written `wide` kernel at the backend's lane width (`f32x16`, `f64x8`), also as a custom op |

Two exceptions: `overhead/run_floor`'s `base/` is a plain loop outside the
graph (it is the baseline the run floor is measured against, so it must not
pay it), and full reductions have no `_reuse` lines (a one-element output is
not worth reusing).

Every reference line is checked against the group's `pure/<dtype>` line on
every shape and layout of the group, before its first case is timed. A kernel
that computes the wrong thing usually computes it faster.

Groups follow one rule: **a group answers one question and has one
baseline.** `binary/add` compares implementations (ratios against `base`);
`binary/add/layouts` compares layouts (ratios against the same line on
contiguous input, per element). Filters cover both: `"binary/add/"` matches
the two groups, `"binary/add/pure"` only the first.

The groups that ask a question about structure rather than implementations:

| Group | Question | Baseline |
|---|---|---|
| `<op>/layouts` | what padded, strided, transposed and broadcast inputs cost | contiguous input, per element |
| `<op>/width/<L2\|DRAM>` | what the row width `W` of a `[N, W]` input costs at a fixed size | `W = 1024`, per element |

Width sweeps exist for `reduce/{sum,max}` (full, along the inner axis, along
the outer axis), `fusion/softmax` and `unary/axby`, over `W` = 1, 3, 16, 64,
1023, 1024, 4096, 65536: an extent-1 inner axis, tiny rows, one `f32x16`
vector, a worst-case SIMD tail, the usual width, wide rows, a few huge rows.
For a full reduction or an element-wise op the memory is the same contiguous
run at every `W`, so a curve that isn't flat is iteration overhead. At
`W = 65536` the size rung only fits a few rows, so `elems` comes out below
the budget; the per-element ratio accounts for it.

## The summary table

One table per group and dtype: rows are cases, columns are lines, each cell is
the median time and `xN`, the time relative to the group's baseline on the
same case (lower is faster). Against a layout or a parameter baseline
(`Baseline::Layout`, `Baseline::Param`) the ratio is per element, because
every case of a rung has the same physical footprint but a strided layout or
an awkward width fits fewer elements. `summary.md` adds throughput, also for
width sweeps, whose criterion plots keep `W` on the x-axis instead.

## Sizes, shapes and layouts

- **Sizes** are byte budgets: `L1`, `L2`, `L3`, and `DRAM` = 8x L3 are solved
  so the case's *physical* footprint (every input allocation plus the output)
  fits the rung. `Elems(n)` is an exact logical element count. The `elems`
  column of the summary shows what a rung resolved to.
- **Shapes** are templates with a solved axis: `shape![N, 1024]` is as many
  rows of 1024 as the budget allows, `shape![N, N]` a square.
  `Sweep::new(1).size(L2).vary(shape![N, W], [..])` walks the `W` axis at a
  fixed size, with `W` on the plot's x-axis.
- **Layouts** are applied identically by every bench: `contig`, `transposed`
  (last two axes swapped), `step` (one cache line per element), `padded` (row
  pitch 2x), `bcast_outer` / `bcast_inner` (stride 0 on the first / last axis).
  Non-contiguous layouts default to the `L2` and `DRAM` rungs.

Throughput is distinct bytes touched (unique input elements read + output
written), comparable to STREAM numbers.

## Filtering

Criterion matches the filter as a regex against the full id:

```
cargo bench -- "binary/add/"            # add, and add/layouts
cargo bench -- "unary/.*/pure/f32/"     # one cell across the unary category
cargo bench -- "/DRAM"                  # the memory-bound rung everywhere
cargo bench -- "/step/"                 # every strided case
cargo bench -- "matmul/transposed_b/"   # one group
```

A filtered-out case costs a skeleton compile and nothing else: inputs are only
allocated for cases that run, and freed as soon as each one finishes.

## Writing a bench

```rust
pub fn register(s: &mut Suite) {
    let g = s.group("binary/add", Sweep::new(2).sizes(CACHE));

    for_cells!(|T, B, cell| {
        g.skeleton(cell, |x| &x[0] + &x[1]).and_reuse();
    });

    for_dtypes!(|T, dtype| {
        g.custom(dtype, "base", |ins, out| {
            for (o, (a, b)) in out.iter_mut().zip(ins[0].data().iter().zip(ins[1].data())) {
                *o = *a + *b;
            }
        });
    });
}
```

`for_cells!` runs its body once per backend and dtype with `T` and `B` as
concrete types, so the closures need no annotations or bounds. Keep those
bodies to registration calls and put real logic in plain functions.

Line kinds: `skeleton` (`.and_reuse()`, `.tag(..)`, `.expect_memory(..)` for
preconditions such as "no arena"), `custom` and `plain` (reference kernels,
validated against the group's `pure` line), and `routine` (the harness builds
the case, you own the timed loop).

The baseline is chosen for you (a `base` line if the group has one, else the
contiguous layout if the group varies layouts); override it with
`g.baseline(..)`. A width sweep, for example:

```rust
let g = s.group("unary/axby/width/L2", Sweep::new(1).size(SizeSpec::L2).vary(shape![N, W], WIDTHS));
g.baseline(Baseline::Param("1024"));
```

## Build settings every number depends on

- `.cargo/config.toml` sets `target-cpu=native`.
- `tracing` is a default feature; its spans are compiled in.
