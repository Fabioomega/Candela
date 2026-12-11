//! The summary table printed at the end of a run.
//!
//! Criterion reports absolute times and draws plots; the questions the suite
//! asks are ratios - how far is `pure` from `base` at L2, what does a strided
//! layout cost. So after criterion is done, this module reads criterion's own
//! results back from disk and prints one table per group and dtype:
//!
//! - rows are cases (shape, layout, size), with the realized element count;
//! - columns are lines;
//! - each cell is the median time and `xN`, the time relative to the group's
//!   baseline on the same dtype and case (lower is faster). Against a layout
//!   or parameter baseline the ratio is per element: every layout of a rung,
//!   and every row width of a width sweep, has the same physical footprint
//!   but a different element count.
//!
//! The numbers come from `<criterion home>/**/new/benchmark.json` (criterion's
//! index of each benchmark, carrying its full id) and the sibling
//! `estimates.json` (median point estimate). The criterion home is found the
//! way criterion finds it: `CRITERION_HOME`, else `<cargo target dir>/criterion`.
//!
//! The same table, plus throughput, is written to
//! `<criterion home>/candela/summary.md`, with a header recording the
//! conditions of the run (CPU set, rayon threads, cache sizes, features,
//! commit). `CANDELA_BENCH_REPORT=<regex>` redraws the table from disk without
//! running anything.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::{env, fs};

use criterion::Throughput;

use super::line::Record;
use super::pin::Pinning;
use super::registry::{Baseline, Suite};
use super::sweep::cache_geometry;

/// Prints the table for `records` and writes `summary.md`. With `pinning`
/// (a real run) the header describes this run; without it (report-only) the
/// header of the most recent run is reused.
pub fn print(suite: &Suite, records: &[Record], pinning: Option<&Pinning>) {
    if records.is_empty() {
        return;
    }
    let home = criterion_home();
    let wanted: HashSet<&str> = records.iter().map(|r| r.full_id.as_str()).collect();
    let medians = read_medians(&home, &wanted);

    let header = match pinning {
        Some(p) => run_header(p),
        None => fs::read_to_string(home.join("candela").join("header.txt"))
            .map(|h| format!("{}(header of the most recent run)\n", h))
            .unwrap_or_else(|_| "(no header recorded for these results)\n".to_string()),
    };
    let legend = "time = median · xN = time relative to the group baseline, same dtype and case \
                  (lower is faster)\n";

    let mut terminal = format!("\n{header}{legend}");
    let mut markdown = format!("# Bench summary\n\n```text\n{header}```\n\n{legend}\n");

    for group in suite.groups() {
        let rows: Vec<&Record> = records.iter().filter(|r| r.group == group.name).collect();
        if rows.is_empty() {
            continue;
        }
        let baseline = group.effective_baseline();
        let mut dtypes: Vec<&str> = Vec::new();
        for r in &rows {
            if !dtypes.contains(&r.line.dtype.as_str()) {
                dtypes.push(&r.line.dtype);
            }
        }
        for dtype in dtypes {
            let of_dtype: Vec<&Record> = rows
                .iter()
                .copied()
                .filter(|r| r.line.dtype == dtype)
                .collect();
            let table = Table::build(&of_dtype, &medians, baseline);
            if table.is_empty() {
                continue;
            }
            let title = format!("{} · {dtype}{}", group.name, baseline_note(baseline));
            terminal.push_str(&table.render_terminal(&title));
            markdown.push_str(&table.render_markdown(&title));
        }
    }

    println!("{terminal}");

    let dir = home.join("candela");
    if fs::create_dir_all(&dir).is_ok() {
        let _ = fs::write(dir.join("summary.md"), markdown);
        if pinning.is_some() {
            let _ = fs::write(dir.join("header.txt"), &header);
        }
        println!("summary written to {}", dir.join("summary.md").display());
    }
}

fn baseline_note(baseline: Baseline) -> String {
    match baseline {
        Baseline::Line(l) => format!("   (x vs {l})"),
        Baseline::Layout(l) => format!("   (x = time per element vs same line, {l} layout)"),
        Baseline::Param(p) => format!("   (x = time per element vs same line at {p})"),
        Baseline::None => String::new(),
    }
}

/// The criterion output directory, resolved the way criterion resolves it.
fn criterion_home() -> PathBuf {
    if let Some(home) = env::var_os("CRITERION_HOME") {
        return PathBuf::from(home);
    }
    if let Some(target) = env::var_os("CARGO_TARGET_DIR") {
        return PathBuf::from(target).join("criterion");
    }
    if let Some(cargo) = env::var_os("CARGO")
        && let Ok(out) = std::process::Command::new(cargo)
            .args(["metadata", "--format-version", "1", "--no-deps"])
            .output()
        && let Ok(meta) = serde_json::from_slice::<serde_json::Value>(&out.stdout)
        && let Some(dir) = meta["target_directory"].as_str()
    {
        return PathBuf::from(dir).join("criterion");
    }
    PathBuf::from("target/criterion")
}

/// Median time in nanoseconds for every wanted full id found on disk.
fn read_medians(home: &Path, wanted: &HashSet<&str>) -> HashMap<String, f64> {
    let mut found = HashMap::new();
    let mut stack = vec![home.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                // Only `new/` holds the latest results; saved baselines and
                // `base/` hold older ones.
                if path.file_name().is_some_and(|n| n == "new") {
                    if let Some((id, median)) = read_one(&path)
                        && wanted.contains(id.as_str())
                    {
                        found.insert(id, median);
                    }
                } else {
                    stack.push(path);
                }
            }
        }
    }
    found
}

fn read_one(new_dir: &Path) -> Option<(String, f64)> {
    let bench: serde_json::Value =
        serde_json::from_slice(&fs::read(new_dir.join("benchmark.json")).ok()?).ok()?;
    let estimates: serde_json::Value =
        serde_json::from_slice(&fs::read(new_dir.join("estimates.json")).ok()?).ok()?;
    let id = bench["full_id"].as_str()?.to_string();
    let median = estimates["median"]["point_estimate"].as_f64()?;
    Some((id, median))
}

fn run_header(pinning: &Pinning) -> String {
    let cache = cache_geometry()
        .iter()
        .map(|(name, bytes)| format!("{name} {}", format_bytes(*bytes)))
        .collect::<Vec<_>>()
        .join(" · ");
    let features = if cfg!(feature = "mkl") {
        "mkl"
    } else {
        "default"
    };
    let git = std::process::Command::new("git")
        .args(["describe", "--always", "--dirty"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .map(|d| format!(" · git {d}"))
        .unwrap_or_default();
    format!(
        "candela benches · {} UTC · {cache}\n{} · features: {features}{git}\n",
        utc_now(),
        pinning.describe()
    )
}

/// Shape, layout and parameter labels of one row.
type RowKey = (String, String, String);

/// One cell: median ns, ratio to the baseline, throughput.
type Measured = Option<(f64, Option<f64>, Option<Throughput>)>;

/// One group x dtype: rows are cases, columns are lines.
struct Table {
    columns: Vec<String>,
    rows: Vec<Row>,
}

struct Row {
    label: String,
    elems: usize,
    /// Per column: median ns, ratio to baseline, throughput.
    cells: Vec<Measured>,
}

impl Table {
    fn build(records: &[&Record], medians: &HashMap<String, f64>, baseline: Baseline) -> Table {
        let column_of = |r: &Record| match &r.line.tag {
            Some(t) => format!("{}/{t}", r.line.imp),
            None => r.line.imp.clone(),
        };
        let row_key = |r: &Record| (r.shape.clone(), r.layout.clone(), r.param.clone());

        let mut columns: Vec<String> = Vec::new();
        let mut keys: Vec<RowKey> = Vec::new();
        for r in records {
            let c = column_of(r);
            if !columns.contains(&c) {
                columns.push(c);
            }
            let k = row_key(r);
            if !keys.contains(&k) {
                keys.push(k);
            }
        }

        // A row label names only what varies within the table: a group with
        // one shape and one layout is labeled by size alone.
        let varies = |part: fn(&RowKey) -> &String| keys.iter().any(|k| part(k) != part(&keys[0]));
        let (show_shape, show_layout) = (varies(|k| &k.0), varies(|k| &k.1));

        // Look up (median, elements) by (column, shape, layout, param).
        let lookup: HashMap<(String, RowKey), (f64, usize)> = records
            .iter()
            .filter_map(|r| {
                medians
                    .get(&r.full_id)
                    .map(|m| ((column_of(r), row_key(r)), (*m, r.elems)))
            })
            .collect();

        let rows = keys
            .iter()
            .filter_map(|key| {
                let in_row: Vec<&&Record> = records.iter().filter(|r| row_key(r) == *key).collect();
                let elems = in_row.first()?.elems;
                let cells: Vec<_> = columns
                    .iter()
                    .map(|col| {
                        let rec = in_row.iter().find(|r| column_of(r) == *col)?;
                        let (t, n) = *lookup.get(&(col.clone(), key.clone()))?;
                        let per_element = |other: RowKey| {
                            lookup
                                .get(&(col.clone(), other))
                                .map(|(tb, nb)| (t / n as f64) / (tb / *nb as f64))
                        };
                        let ratio = match baseline {
                            // Same case, so the same work: a plain time ratio.
                            Baseline::Line(b) => lookup
                                .get(&(b.to_string(), key.clone()))
                                .map(|(tb, _)| t / tb),
                            // Same footprint, not the same work - a strided
                            // case or a different row width fits a different
                            // number of elements in L2 - so per element.
                            Baseline::Layout(l) => {
                                per_element((key.0.clone(), l.to_string(), key.2.clone()))
                            }
                            Baseline::Param(p) => {
                                per_element((key.0.clone(), key.1.clone(), p.to_string()))
                            }
                            Baseline::None => None,
                        };
                        let rate = rec
                            .bytes
                            .map(Throughput::Bytes)
                            .or_else(|| rec.throughput.clone());
                        Some((t, ratio, rate))
                    })
                    .collect();
                cells.iter().any(Option::is_some).then(|| Row {
                    label: [(show_shape, &key.0), (show_layout, &key.1), (true, &key.2)]
                        .iter()
                        .filter(|(show, s)| *show && !s.is_empty())
                        .map(|(_, s)| s.as_str())
                        .collect::<Vec<_>>()
                        .join(" "),
                    elems,
                    cells,
                })
            })
            .collect();

        Table { columns, rows }
    }

    fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    fn render_terminal(&self, title: &str) -> String {
        let cell_text = |c: &Measured| match c {
            Some((t, Some(r), _)) => format!("{} x{r:.2}", format_time(*t)),
            Some((t, None, _)) => format_time(*t),
            None => "-".to_string(),
        };
        let mut grid: Vec<Vec<String>> = vec![
            ["case".to_string(), "elems".to_string()]
                .into_iter()
                .chain(self.columns.iter().cloned())
                .collect(),
        ];
        for row in &self.rows {
            grid.push(
                [row.label.clone(), format_count(row.elems)]
                    .into_iter()
                    .chain(row.cells.iter().map(cell_text))
                    .collect(),
            );
        }
        let widths: Vec<usize> = (0..grid[0].len())
            .map(|i| grid.iter().map(|r| r[i].chars().count()).max().unwrap_or(0))
            .collect();

        let mut out = format!("\n{title}\n");
        for line in &grid {
            for (i, cell) in line.iter().enumerate() {
                let pad = widths[i] - cell.chars().count();
                if i < 2 {
                    let _ = write!(out, "{cell}{}  ", " ".repeat(pad));
                } else {
                    let _ = write!(out, "{}{cell}  ", " ".repeat(pad));
                }
            }
            out.truncate(out.trim_end().len());
            out.push('\n');
        }
        out
    }

    fn render_markdown(&self, title: &str) -> String {
        let mut out = format!("## {title}\n\n| case | elems |");
        for c in &self.columns {
            let _ = write!(out, " {c} |");
        }
        out.push_str("\n|---|---:|");
        for _ in &self.columns {
            out.push_str("---:|");
        }
        out.push('\n');
        for row in &self.rows {
            let _ = write!(out, "| {} | {} |", row.label, format_count(row.elems));
            for cell in &row.cells {
                match cell {
                    Some((t, ratio, tp)) => {
                        let _ = write!(out, " {}", format_time(*t));
                        if let Some(r) = ratio {
                            let _ = write!(out, " x{r:.2}");
                        }
                        if let Some(tp) = tp {
                            let _ = write!(out, " ({})", format_rate(tp, *t));
                        }
                        out.push_str(" |");
                    }
                    None => out.push_str(" - |"),
                }
            }
            out.push('\n');
        }
        out.push('\n');
        out
    }
}

fn format_time(ns: f64) -> String {
    let (v, unit) = if ns < 1e3 {
        (ns, "ns")
    } else if ns < 1e6 {
        (ns / 1e3, "µs")
    } else if ns < 1e9 {
        (ns / 1e6, "ms")
    } else {
        (ns / 1e9, "s")
    };
    if v < 10.0 {
        format!("{v:.2}{unit}")
    } else if v < 100.0 {
        format!("{v:.1}{unit}")
    } else {
        format!("{v:.0}{unit}")
    }
}

fn format_rate(tp: &Throughput, ns: f64) -> String {
    match tp {
        Throughput::Bytes(b) | Throughput::BytesDecimal(b) => {
            format!("{:.1} GiB/s", *b as f64 / ns * 1e9 / (1u64 << 30) as f64)
        }
        Throughput::Elements(e) => format!("{:.2} Gelem/s", *e as f64 / ns),
        _ => String::new(),
    }
}

/// Three significant digits in binary units: `890`, `107K`, `1.67M`, `40M`.
fn format_count(n: usize) -> String {
    const K: f64 = 1024.0;
    let (v, unit) = if n as f64 >= K * K {
        (n as f64 / (K * K), "M")
    } else if n as f64 >= K {
        (n as f64 / K, "K")
    } else {
        return n.to_string();
    };
    let digits = if v < 10.0 {
        format!("{v:.2}")
    } else if v < 100.0 {
        format!("{v:.1}")
    } else {
        format!("{v:.0}")
    };
    let digits = if digits.contains('.') {
        digits
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_string()
    } else {
        digits
    };
    format!("{digits}{unit}")
}

fn format_bytes(n: usize) -> String {
    format!("{}B", format_count(n))
}

/// `YYYY-MM-DD HH:MM`, UTC, without a date crate (days-to-civil conversion
/// from Howard Hinnant's `chrono`-compatible algorithms).
fn utc_now() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let (days, rem) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02} {:02}:{:02}",
        rem / 3600,
        rem % 3600 / 60
    )
}
