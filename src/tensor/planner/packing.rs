use std::cmp::Reverse;

use fx_hash::FxHashMap;
use typed_index_collections::TiVec;

use crate::tensor::planner::ALIGNMENT_BYTES;
use crate::tensor::planner::buffer::{Buffer, BufferId, BufferProvenance};
use crate::tensor::planner::lower::InstrPos;

const fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }
    a
}

pub const fn alignment_of<T>() -> usize {
    match size_of::<T>() {
        0 => 1,
        size => ALIGNMENT_BYTES / gcd(ALIGNMENT_BYTES, size),
    }
}

////////////////////////////////////////////////////////////////

pub struct PackedBuffer {
    pub buffer: BufferId,
    pub offset: usize,
}

// Black magic to get alignment for powers of 2
const fn align_up(offset: usize, align: usize) -> usize {
    (offset + align - 1) & !(align - 1)
}

fn fit_len(
    slots: &[PackedBuffer],
    start: InstrPos,
    end: InstrPos,
    len: usize,
    alignment: usize,
    bufid2buffer: &TiVec<BufferId, Buffer>,
) -> usize {
    let mut last_offset: usize = 0;
    let mut best_offset: Option<usize> = None;
    let mut best_gap: usize = usize::MAX;

    for p in slots {
        let b = &bufid2buffer[p.buffer];

        if b.lifetime.start <= end && start <= b.lifetime.end {
            let aligned_offset = align_up(last_offset, alignment);

            if p.offset > aligned_offset {
                let gap = p.offset - aligned_offset;

                if gap >= len && gap - len < best_gap {
                    best_offset = Some(aligned_offset);
                    best_gap = gap - len;
                }
            }

            last_offset = last_offset.max(p.offset + b.len);
        }
    }

    best_offset.unwrap_or_else(|| align_up(last_offset, alignment))
}

pub struct PackedBuffersOrder {
    pub arena_size: usize,
    pub offsets: FxHashMap<BufferId, usize>,
}

pub fn greedy_offset_pack_buffers(
    bufid2buffer: &TiVec<BufferId, Buffer>,
    alignment: usize,
) -> PackedBuffersOrder {
    debug_assert!(
        alignment.is_power_of_two(),
        "alignment must be a power of two"
    );

    let mut order: Vec<BufferId> = (0..bufid2buffer.len())
        .map(BufferId)
        .filter(|&id| matches!(bufid2buffer[id].provenance, BufferProvenance::Local))
        .collect();

    order.sort_unstable_by_key(|&id| {
        let s = &bufid2buffer[id];
        (Reverse(s.len), s.lifetime.start)
    });

    let mut packed_order: Vec<PackedBuffer> = Vec::with_capacity(bufid2buffer.len());
    let mut last_offset: usize = 0;

    for id in order.iter() {
        let buffer = &bufid2buffer[*id];

        if buffer.len == 0 {
            continue;
        }

        let fit = fit_len(
            &packed_order,
            buffer.lifetime.start,
            buffer.lifetime.end,
            buffer.len,
            alignment,
            bufid2buffer,
        );

        let packed = PackedBuffer {
            buffer: *id,
            offset: fit,
        };
        last_offset = last_offset.max(fit + buffer.len);

        let pos = packed_order.partition_point(|s| s.offset <= fit);
        packed_order.insert(pos, packed);
    }

    PackedBuffersOrder {
        arena_size: last_offset,
        offsets: packed_order
            .into_iter()
            .map(|el| (el.buffer, el.offset))
            .collect(),
    }
}

#[cfg(test)]
#[path = "packing_tests.rs"]
mod tests;
