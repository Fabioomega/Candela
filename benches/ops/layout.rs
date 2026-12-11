//! Layout machinery: materializing a strided tensor, a view in front of an
//! op, and an op reading strided inputs.

use candela::{Dimension, FloatLikeTensorElement};

use crate::harness::{SizeSpec, Suite, Sweep, Variant, for_cells, shape};

const SIZES: [SizeSpec; 3] = [SizeSpec::L2, SizeSpec::L3, SizeSpec::Dram];

pub fn register(s: &mut Suite) {
    // Square, so the transposed layout has an outer axis to swap.
    let g = s.group(
        "layout/as_contiguous",
        Sweep::new(1)
            .shape(shape![N, N])
            .layouts([Variant::Contig, Variant::Transposed])
            .sizes(SIZES)
            .layout_sizes(SIZES),
    );
    for_cells!(|T, B, cell| {
        g.skeleton(cell, |x| x[0].as_contiguous());
    });

    // The same op with and without a (free) view in front of it. The input
    // is [N, 64] and the view flattens it, so the view is valid at every size.
    let g = s.group(
        "layout/view_then_op",
        Sweep::new(1).shape(shape![N, 64]).sizes(SIZES),
    );
    for_cells!(|T, B, cell| {
        g.skeleton(cell, |x| {
            let flat = x[0].view([x[0].len()]).unwrap();
            flat * T::from_f64(2.0) + T::from_f64(1.0)
        })
        .tag("view");
        g.skeleton(cell, |x| &x[0] * T::from_f64(2.0) + T::from_f64(1.0))
            .tag("noview");
    });

    let g = s.group(
        "layout/strided_op",
        Sweep::new(1)
            .shape(shape![N, 256])
            .layouts([Variant::Contig, Variant::Padded, Variant::Step])
            .sizes(SIZES)
            .layout_sizes(SIZES),
    );
    for_cells!(|T, B, cell| {
        g.skeleton(cell, |x| &x[0] * T::from_f64(2.0) + T::from_f64(1.0));
    });
}
