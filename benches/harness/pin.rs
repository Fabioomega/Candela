//! CPU pinning: the bench process puts itself on the performance cores
//! before anything else runs.
//!
//! # How it works (read this before touching anything below)
//!
//! [`apply`] is the first call in `main`, and it must stay first. In order:
//!
//! 1. **Pick the CPU set.**
//!    - `CANDELA_BENCH_CPUS` wins when set: a list such as `0-11` or
//!      `0-5,8`, or `all` to opt out of pinning. The natural home for it is
//!      the machine-local `.cargo/config.toml`, under `[env]`.
//!    - Otherwise detect the P cores. Windows: `GetSystemCpuSetInformation`
//!      returns one record per logical processor with an `EfficiencyClass`;
//!      on a hybrid CPU the P cores have the highest class. Linux: hybrid
//!      Intel parts list their P cores in `/sys/devices/cpu_core/cpus`.
//!    - If every core is the same kind (no hybrid topology), nothing is
//!      pinned: there is nothing to avoid.
//! 2. **Restrict the process to the set.** Windows:
//!    `SetProcessAffinityMask` applies to every thread of the process,
//!    existing and future. Linux: `sched_setaffinity(0, ..)` applies to the
//!    calling thread only, and threads inherit their creator's mask - so it
//!    works because no other thread exists yet. That is the main reason this
//!    runs first.
//! 3. **Size rayon's global pool to the set.** The library parallelizes
//!    through rayon's global pool, which is created on first use with one
//!    thread per CPU of the *machine*, not of the mask. Building it here, with
//!    one thread per pinned CPU (or `RAYON_NUM_THREADS` if set), is the
//!    equivalent of the old `RAYON_NUM_THREADS=12` wrapper.
//! 4. Only after this does anything read the cache sizes (`sweep.rs`):
//!    `cache_size` asks the core it is running on, and P and E cores report
//!    different L1/L2 sizes.
//!
//! This reproduces what the old PowerShell wrapper did (process affinity
//! `0xFFF` on the i5-12600KF, `RAYON_NUM_THREADS=12`), so numbers stay
//! comparable with runs made that way. Threads are free to move between the
//! pinned cores; pinning each thread to one core would be a different regime.
//!
//! Limits: on Windows only processor group 0 (the first 64 logical CPUs) is
//! handled. macOS has no affinity API; the run continues unpinned.
//!
//! An explicit `CANDELA_BENCH_CPUS` that cannot be applied is an error. A
//! failed detection only warns, and the summary header says the run was
//! unpinned.

use std::env;

/// What [`apply`] did, for the summary header.
#[derive(Clone, Debug)]
pub struct Pinning {
    /// The pinned logical CPUs, or `None` when the process runs unpinned.
    pub cpus: Option<Vec<usize>>,
    /// Where the set came from.
    pub source: String,
    /// Threads in rayon's global pool.
    pub threads: usize,
}

impl Pinning {
    pub fn describe(&self) -> String {
        let cpus = match &self.cpus {
            Some(c) => format!("cpus {} ({})", format_list(c), self.source),
            None => format!("unpinned ({})", self.source),
        };
        format!("{cpus} · rayon {}", self.threads)
    }
}

/// Pins the process and builds rayon's global pool. Call it first in `main`.
pub fn apply() -> Pinning {
    let (mut cpus, mut source, explicit) = match env::var("CANDELA_BENCH_CPUS") {
        Ok(v) if v.trim().eq_ignore_ascii_case("all") => {
            (None, "CANDELA_BENCH_CPUS=all".to_string(), true)
        }
        Ok(v) => {
            let list = parse_list(&v)
                .unwrap_or_else(|e| panic!("CANDELA_BENCH_CPUS={v:?} is not a CPU list: {e}"));
            (Some(list), "CANDELA_BENCH_CPUS".to_string(), true)
        }
        Err(_) => match detect_performance_cores() {
            Some(list) => (Some(list), "P cores, detected".to_string(), false),
            None => (None, "no hybrid topology found".to_string(), false),
        },
    };

    if let Some(list) = &cpus
        && let Err(e) = set_process_affinity(list)
    {
        if explicit {
            panic!(
                "could not pin to CANDELA_BENCH_CPUS {}: {e}",
                format_list(list)
            );
        }
        eprintln!("warning: could not pin to the P cores ({e}); running unpinned");
        source = format!("pinning failed: {e}");
        cpus = None;
    }

    let threads = env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .or_else(|| cpus.as_ref().map(Vec::len))
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        });
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()
        .expect("rayon's global pool was already built; pin::apply must run first in main");

    Pinning {
        cpus,
        source,
        threads,
    }
}

/// `"0-11,14"` -> `[0, 1, ..., 11, 14]`.
fn parse_list(s: &str) -> Result<Vec<usize>, String> {
    let mut cpus = Vec::new();
    for part in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        match part.split_once('-') {
            Some((a, b)) => {
                let a: usize = a
                    .trim()
                    .parse()
                    .map_err(|_| format!("bad number in {part:?}"))?;
                let b: usize = b
                    .trim()
                    .parse()
                    .map_err(|_| format!("bad number in {part:?}"))?;
                if a > b {
                    return Err(format!("range {part:?} runs backwards"));
                }
                cpus.extend(a..=b);
            }
            None => cpus.push(part.parse().map_err(|_| format!("bad number {part:?}"))?),
        }
    }
    cpus.sort_unstable();
    cpus.dedup();
    if cpus.is_empty() {
        return Err("empty list".to_string());
    }
    Ok(cpus)
}

/// `[0, 1, 2, 5]` -> `"0-2,5"`.
fn format_list(cpus: &[usize]) -> String {
    let mut parts = Vec::new();
    let mut i = 0;
    while i < cpus.len() {
        let start = cpus[i];
        while i + 1 < cpus.len() && cpus[i + 1] == cpus[i] + 1 {
            i += 1;
        }
        parts.push(if cpus[i] == start {
            start.to_string()
        } else {
            format!("{start}-{}", cpus[i])
        });
        i += 1;
    }
    parts.join(",")
}

#[cfg(windows)]
fn detect_performance_cores() -> Option<Vec<usize>> {
    use windows_sys::Win32::System::SystemInformation::{
        CpuSetInformation, GetSystemCpuSetInformation, SYSTEM_CPU_SET_INFORMATION,
    };

    // First call: ask for the buffer size (fails with "insufficient buffer").
    let mut needed: u32 = 0;
    unsafe {
        GetSystemCpuSetInformation(
            std::ptr::null_mut(),
            0,
            &mut needed,
            std::ptr::null_mut(),
            0,
        );
    }
    if needed == 0 {
        return None;
    }

    // Records are variable-length (each starts with its own `Size`), so the
    // buffer is raw bytes, kept 8-aligned by allocating it as u64s.
    let mut buffer = vec![0u64; (needed as usize).div_ceil(8)];
    let ok = unsafe {
        GetSystemCpuSetInformation(
            buffer.as_mut_ptr().cast::<SYSTEM_CPU_SET_INFORMATION>(),
            needed,
            &mut needed,
            std::ptr::null_mut(),
            0,
        )
    };
    if ok == 0 {
        return None;
    }

    let bytes = buffer.as_ptr().cast::<u8>();
    let mut entries: Vec<(usize, u8)> = Vec::new();
    let mut offset = 0usize;
    while offset < needed as usize {
        let entry = unsafe { &*bytes.add(offset).cast::<SYSTEM_CPU_SET_INFORMATION>() };
        if entry.Size == 0 {
            break;
        }
        if entry.Type == CpuSetInformation {
            let set = unsafe { entry.Anonymous.CpuSet };
            if set.Group == 0 {
                entries.push((set.LogicalProcessorIndex as usize, set.EfficiencyClass));
            }
        }
        offset += entry.Size as usize;
    }

    performance_subset(entries)
}

#[cfg(target_os = "linux")]
fn detect_performance_cores() -> Option<Vec<usize>> {
    let list = std::fs::read_to_string("/sys/devices/cpu_core/cpus").ok()?;
    parse_list(list.trim()).ok()
}

#[cfg(not(any(windows, target_os = "linux")))]
fn detect_performance_cores() -> Option<Vec<usize>> {
    None
}

/// The CPUs of the highest efficiency class, or `None` when every CPU has the
/// same class (not a hybrid part).
#[cfg(windows)]
fn performance_subset(entries: Vec<(usize, u8)>) -> Option<Vec<usize>> {
    let top = entries.iter().map(|e| e.1).max()?;
    if entries.iter().all(|e| e.1 == top) {
        return None;
    }
    let mut cpus: Vec<usize> = entries.iter().filter(|e| e.1 == top).map(|e| e.0).collect();
    cpus.sort_unstable();
    Some(cpus)
}

#[cfg(windows)]
fn set_process_affinity(cpus: &[usize]) -> Result<(), String> {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, SetProcessAffinityMask};

    let mut mask: usize = 0;
    for &cpu in cpus {
        if cpu >= usize::BITS as usize {
            return Err(format!("CPU {cpu} is outside processor group 0"));
        }
        mask |= 1 << cpu;
    }
    let ok = unsafe { SetProcessAffinityMask(GetCurrentProcess(), mask) };
    if ok == 0 {
        return Err(format!(
            "SetProcessAffinityMask(0x{mask:X}) failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn set_process_affinity(cpus: &[usize]) -> Result<(), String> {
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    for &cpu in cpus {
        unsafe { libc::CPU_SET(cpu, &mut set) };
    }
    let rc = unsafe { libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &set) };
    if rc != 0 {
        return Err(format!(
            "sched_setaffinity failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    Ok(())
}

#[cfg(not(any(windows, target_os = "linux")))]
fn set_process_affinity(_: &[usize]) -> Result<(), String> {
    Err("this OS has no process affinity API".to_string())
}
