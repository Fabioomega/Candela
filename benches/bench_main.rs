//! Entry point for the whole benchmark suite.
//!
//! One target, every group, so a single `cargo bench` produces one comparable
//! report. Select a subset with criterion's filter - `cargo bench -- "reduce/sum/"`
//! - rather than by building a different target. See `benches/README.md`.
//!
//! The order below matters: pinning first (it must precede every thread and
//! every cache-size query), then registration (cheap - nothing is planned or
//! allocated), then the run, then the summary table.

// The harness is an API for bench files; not every entry point (vary sweeps,
// routine lines, explicit baselines) is used by the current suite.
#[allow(dead_code, unused_imports)]
mod harness;
mod ops;

use criterion::Criterion;

fn main() {
    let pinning = harness::pin::apply();

    let mut suite = harness::Suite::new();
    ops::register_all(&mut suite);

    // Redraw the summary table from results already on disk, without running.
    if let Ok(filter) = std::env::var("CANDELA_BENCH_REPORT") {
        let filter = regex::Regex::new(&filter)
            .unwrap_or_else(|e| panic!("CANDELA_BENCH_REPORT is not a valid regex: {e}"));
        let records: Vec<_> = suite
            .plan_all()
            .into_iter()
            .filter(|r| filter.is_match(&r.full_id))
            .collect();
        harness::summary::print(&suite, &records, None);
        return;
    }

    let test_mode = harness::test_mode();
    let mut criterion = Criterion::default().configure_from_args();
    let ran = suite.run(&mut criterion, test_mode);
    criterion.final_summary();

    if !test_mode {
        harness::summary::print(&suite, &ran, Some(&pinning));
    }
}
