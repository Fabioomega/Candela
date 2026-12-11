//! Chains the graph is expected to fuse: `fusion/<chain>` (backend against a
//! plain loop, and a hand-fused SIMD kernel where one exists),
//! `fusion/softmax` and its row-width sweeps `fusion/softmax/width/<L2|DRAM>`.

use candela::FloatLikeTensorElement;

use crate::harness::{
    Baseline, BenchScalar, CACHE, SizeSpec, Suite, Sweep, for_cells, for_dtypes, shape,
};

/// Row widths of the width sweeps: an extent-1 inner axis, tiny rows, one
/// f32x16 vector, a worst-case SIMD tail, the default, wide rows, a few huge
/// rows.
const WIDTHS: [usize; 8] = [1, 3, 16, 64, 1023, 1024, 4096, 65536];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Chain {
    AffineCollapse,
    Chain2,
    Chain4,
    RecipScaled,
    Sigmoid,
}

impl Chain {
    const ALL: [Chain; 5] = [
        Chain::AffineCollapse,
        Chain::Chain2,
        Chain::Chain4,
        Chain::RecipScaled,
        Chain::Sigmoid,
    ];

    fn name(self) -> &'static str {
        match self {
            Chain::AffineCollapse => "affine_collapse",
            Chain::Chain2 => "chain2",
            Chain::Chain4 => "chain4",
            Chain::RecipScaled => "recip_scaled",
            Chain::Sigmoid => "sigmoid",
        }
    }

    fn scalar<T: BenchScalar>(self, x: T) -> T {
        match self {
            Chain::AffineCollapse => (x + T::from_f64(1.0)) * T::from_f64(2.0) - T::from_f64(3.0),
            Chain::Chain2 => x.b_exp().b_ln(),
            Chain::Chain4 => {
                let y = (x * T::from_f64(2.0) + T::from_f64(1.0)).b_exp();
                let y = (y * T::from_f64(0.1) + T::from_f64(0.5)).b_tanh();
                let y = (y * T::from_f64(1.5) + T::from_f64(0.2)).b_exp();
                (y * T::from_f64(0.05) + T::from_f64(0.1)).b_ln()
            }
            Chain::RecipScaled => x.b_recip() * T::from_f64(3.0),
            Chain::Sigmoid => ((x * T::from_f64(-1.0)).b_exp() + T::from_f64(1.0)).b_recip(),
        }
    }
}

pub fn register(s: &mut Suite) {
    for chain in Chain::ALL {
        let g = s.group(format!("fusion/{}", chain.name()), Sweep::new(1).sizes(CACHE));

        for_cells!(|T, B, cell| {
            g.skeleton(cell, move |x| {
                let x = &x[0];
                match chain {
                    Chain::AffineCollapse => {
                        (x + T::from_f64(1.0)) * T::from_f64(2.0) - T::from_f64(3.0)
                    }
                    Chain::Chain2 => x.exp().ln(),
                    Chain::Chain4 => {
                        let y = (x * T::from_f64(2.0) + T::from_f64(1.0)).exp();
                        let y = (y * T::from_f64(0.1) + T::from_f64(0.5)).tanh();
                        let y = (y * T::from_f64(1.5) + T::from_f64(0.2)).exp();
                        (y * T::from_f64(0.05) + T::from_f64(0.1)).ln()
                    }
                    Chain::RecipScaled => x.recip() * T::from_f64(3.0),
                    Chain::Sigmoid => ((-x).exp() + T::from_f64(1.0)).recip(),
                }
            })
            .and_reuse();
        });

        for_dtypes!(|T, dtype| {
            g.custom(dtype, "base", move |ins, out| {
                for (o, x) in out.iter_mut().zip(ins[0].data()) {
                    *o = chain.scalar(*x);
                }
            })
            .and_reuse();
            if chain == Chain::Chain4 {
                g.custom(dtype, "simd", |ins, out| T::simd_chain4(ins[0].data(), out));
            }
            if chain == Chain::Sigmoid {
                g.custom(dtype, "simd", |ins, out| T::simd_sigmoid(ins[0].data(), out));
            }
        });
    }

    // Softmax over rows of 1024, then the row width walked at a fixed size
    // (per element against `W = 1024`): width is the dimension softmax is
    // defined by.
    let mut groups = vec![(
        "fusion/softmax".to_string(),
        Sweep::new(1)
            .shape(shape![N, 1024])
            .sizes([SizeSpec::L2, SizeSpec::L3, SizeSpec::Dram]),
        None,
    )];
    for size in [SizeSpec::L2, SizeSpec::Dram] {
        groups.push((
            format!("fusion/softmax/width/{}", size.label()),
            Sweep::new(1).size(size).vary(shape![N, W], WIDTHS),
            Some(Baseline::Param("1024")),
        ));
    }
    for (name, sweep, baseline) in groups {
        let g = s.group(name, sweep);
        if let Some(b) = baseline {
            g.baseline(b);
        }
        for_cells!(|T, B, cell| {
            g.skeleton(cell, |x| {
                let m = x[0].max_axis(-1, true).unwrap();
                let e = (&x[0] - &m).exp();
                let s = e.sum_axis(-1, true).unwrap();
                e / s
            });
        });
    }
}
