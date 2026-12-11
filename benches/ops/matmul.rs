//! Matrix multiplication at explicit shapes: square, batched, a transposed
//! right-hand side, and `a @ b + c` (fused into one `MatMulSum` node).
//! Throughput is flops (`2·m·n·k·batch`).

use candela::Layout;
use candela::backend::Backend;
use criterion::Throughput;

use crate::harness::{Case, Suite, Sweep, for_cells};

const SQUARE: [usize; 3] = [128, 512, 2048];

fn flops(m: usize, n: usize, k: usize, batch: usize) -> Throughput {
    Throughput::Elements((2 * m * n * k * batch) as u64)
}

fn square_cases() -> Sweep {
    Sweep::cases(SQUARE.map(|n| {
        Case::new(format!("{n}x{n}x{n}"), vec![Layout::new([n, n]), Layout::new([n, n])])
            .throughput(flops(n, n, n, 1))
    }))
}

fn batched_cases() -> Sweep {
    Sweep::cases([(32usize, 128usize), (8, 512)].map(|(batch, n)| {
        Case::new(
            format!("{batch}x{n}x{n}x{n}"),
            vec![Layout::new([batch, n, n]), Layout::new([batch, n, n])],
        )
        .throughput(flops(n, n, n, batch))
    }))
}

fn transposed_cases() -> Sweep {
    Sweep::cases(SQUARE.map(|n| {
        Case::new(
            format!("{n}x{n}x{n}"),
            vec![
                Layout::new([n, n]),
                Layout::from_strided(&[n, n], &[1, n as i32], 0),
            ],
        )
        .throughput(flops(n, n, n, 1))
    }))
}

fn matmul_sum_cases() -> Sweep {
    Sweep::cases(SQUARE.map(|n| {
        Case::new(
            format!("{n}x{n}x{n}"),
            vec![Layout::new([n, n]), Layout::new([n, n]), Layout::new([n, n])],
        )
        .throughput(flops(n, n, n, 1))
    }))
}

pub fn register(s: &mut Suite) {
    let g = s.group("matmul/square", square_cases());
    g.heavy();
    for_cells!(|T, B, cell| {
        g.skeleton(cell, |x| x[0].matmul(&x[1]).unwrap());
    });

    let g = s.group("matmul/batched", batched_cases());
    g.heavy();
    for_cells!(|T, B, cell| {
        g.skeleton(cell, |x| x[0].matmul(&x[1]).unwrap());
    });

    let g = s.group("matmul/transposed_b", transposed_cases());
    g.heavy();
    for_cells!(|T, B, cell| {
        let mut line = g.skeleton(cell, |x| x[0].matmul(&x[1]).unwrap());
        // A backend that takes arbitrary strides must reach the kernel with
        // the transposed view intact; a copy would make this group measure
        // copy + matmul.
        if B::SUPPORTS_NON_CONTIGUOUS_MATMUL {
            line.expect_memory(
                |m| m.arena_bytes == 0 && m.captured_bytes == 0,
                "the transposed right-hand side reaches the kernel without a copy",
            );
        }
    });

    let g = s.group("matmul/matmul_sum", matmul_sum_cases());
    g.heavy();
    for_cells!(|T, B, cell| {
        g.skeleton(cell, |x| x[0].matmul(&x[1]).unwrap() + &x[2]);
    });
}
