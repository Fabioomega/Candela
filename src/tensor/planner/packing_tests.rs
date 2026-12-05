use super::*;
use crate::tensor::planner::lifetime::Lifetime;
use proptest::prelude::*;

/// One buffer to pack. `start` and `end` are inclusive instruction positions.
struct Spec {
    len: usize,
    start: usize,
    end: usize,
    provenance: BufferProvenance,
}

/// A buffer that lives on the arena, so the packer has to place it.
const fn local(len: usize, start: usize, end: usize) -> Spec {
    Spec {
        len,
        start,
        end,
        provenance: BufferProvenance::Local,
    }
}

/// A buffer backed by memory from somewhere else, so the packer must skip it.
const fn kept_out(provenance: BufferProvenance, len: usize, start: usize, end: usize) -> Spec {
    Spec {
        len,
        start,
        end,
        provenance,
    }
}

type Buffers = TiVec<BufferId, Buffer>;

fn build(specs: Vec<Spec>) -> Buffers {
    specs
        .into_iter()
        .map(|s| Buffer {
            lifetime: Lifetime {
                start: InstrPos(s.start),
                end: InstrPos(s.end),
            },
            provenance: s.provenance,
            len: s.len,
        })
        .collect()
}

fn span(buffers: &Buffers, id: BufferId) -> (usize, usize) {
    let lifetime = &buffers[id].lifetime;
    (lifetime.start.0, lifetime.end.0)
}

fn check_invariants(buffers: &Buffers, alignment: usize) -> PackedBuffersOrder {
    let packed = greedy_offset_pack_buffers(buffers, alignment);

    let mut expected: Vec<usize> = (0..buffers.len())
        .filter(|&i| {
            let b = &buffers[BufferId(i)];
            matches!(b.provenance, BufferProvenance::Local) && b.len > 0
        })
        .collect();
    let mut got: Vec<usize> = packed.offsets.keys().map(|id| id.0).collect();
    expected.sort_unstable();
    got.sort_unstable();
    assert_eq!(
        expected, got,
        "the packer must place exactly the non-empty local buffers",
    );

    let placed: Vec<(BufferId, usize)> = packed.offsets.iter().map(|(&id, &o)| (id, o)).collect();

    for (i, &(a, a_off)) in placed.iter().enumerate() {
        for &(b, b_off) in placed.iter().skip(i + 1) {
            let (a_start, a_end) = span(buffers, a);
            let (b_start, b_end) = span(buffers, b);
            let a_len = buffers[a].len;
            let b_len = buffers[b].len;

            let alive_together = a_start <= b_end && b_start <= a_end;
            let share_memory = a_off < b_off + b_len && b_off < a_off + a_len;

            assert!(
                !(alive_together && share_memory),
                "buffers {} [{}..={}] @ {}..{} and {} [{}..={}] @ {}..{} are alive together \
                 and share memory",
                a.0,
                a_start,
                a_end,
                a_off,
                a_off + a_len,
                b.0,
                b_start,
                b_end,
                b_off,
                b_off + b_len,
            );
        }
    }

    for &(id, offset) in &placed {
        let len = buffers[id].len;

        assert!(
            offset + len <= packed.arena_size,
            "buffer {} runs to {} past the arena end {}",
            id.0,
            offset + len,
            packed.arena_size,
        );

        assert_eq!(
            offset % alignment,
            0,
            "buffer {} sits at {}, not a multiple of {}",
            id.0,
            offset,
            alignment,
        );
    }

    let high_water = placed
        .iter()
        .map(|&(id, offset)| offset + buffers[id].len)
        .max()
        .unwrap_or(0);
    assert_eq!(packed.arena_size, high_water);

    packed
}

fn at(packed: &PackedBuffersOrder, id: usize) -> usize {
    *packed
        .offsets
        .get(&BufferId(id))
        .unwrap_or_else(|| panic!("buffer {id} was not placed"))
}

#[test]
fn alignment_of_common_types() {
    assert_eq!(alignment_of::<u8>(), 128);
    assert_eq!(alignment_of::<u16>(), 64);
    assert_eq!(alignment_of::<f32>(), 32);
    assert_eq!(alignment_of::<f64>(), 16);
}

#[test]
fn alignment_of_zst_is_one() {
    assert_eq!(alignment_of::<()>(), 1);
}

#[test]
fn alignment_of_is_a_power_of_two_block_of_bytes() {
    macro_rules! check {
        ($($t:ty),*) => {$({
            let align = alignment_of::<$t>();
            assert!(
                align.is_power_of_two(),
                "alignment_of::<{}>() = {} is not a power of two",
                stringify!($t),
                align,
            );
            assert_eq!(
                (align * size_of::<$t>()) % ALIGNMENT_BYTES,
                0,
                "alignment_of::<{}>() = {} elements is not a whole number of {}-byte blocks",
                stringify!($t),
                align,
                ALIGNMENT_BYTES,
            );
        })*};
    }

    check!(
        u8, u16, u32, u64, u128, f32, f64, [u8; 3], [u8; 12], [u8; 96], [f64; 5]
    );
}

#[test]
fn empty_input_needs_no_arena() {
    let packed = check_invariants(&build(vec![]), 32);
    assert_eq!(packed.arena_size, 0);
    assert!(packed.offsets.is_empty());
}

#[test]
fn a_single_buffer_sits_at_the_base() {
    let packed = check_invariants(&build(vec![local(10, 0, 5)]), 1);
    assert_eq!(at(&packed, 0), 0);
    assert_eq!(packed.arena_size, 10);
}

#[test]
fn non_local_buffers_are_left_out_of_the_arena() {
    let packed = check_invariants(
        &build(vec![
            kept_out(BufferProvenance::Global, 1024, 0, 3),
            kept_out(BufferProvenance::Foreign, 512, 1, 3),
            kept_out(BufferProvenance::External, 8, 2, 3),
            kept_out(BufferProvenance::Outside, 64, 3, 3),
        ]),
        32,
    );

    assert!(packed.offsets.is_empty());
    assert_eq!(packed.arena_size, 0);
}

#[test]
fn non_local_buffers_do_not_reserve_space_around_local_ones() {
    let packed = check_invariants(
        &build(vec![
            local(8, 0, 1),
            kept_out(BufferProvenance::Foreign, 4096, 0, 3),
            local(8, 2, 3),
        ]),
        1,
    );

    assert_eq!(at(&packed, 0), 0);
    assert_eq!(at(&packed, 2), 0);
    assert_eq!(packed.arena_size, 8);
}

#[test]
fn zero_length_buffers_take_no_space() {
    let packed = check_invariants(
        &build(vec![local(0, 0, 5), local(0, 0, 5), local(8, 0, 5)]),
        1,
    );

    assert!(!packed.offsets.contains_key(&BufferId(0)));
    assert!(!packed.offsets.contains_key(&BufferId(1)));
    assert_eq!(packed.arena_size, 8);
}

#[test]
fn disjoint_lifetimes_all_share_the_base() {
    let packed = check_invariants(
        &build(vec![local(8, 0, 1), local(8, 2, 3), local(8, 4, 5)]),
        1,
    );

    for id in 0..3 {
        assert_eq!(at(&packed, id), 0, "buffer {id} did not reuse the base");
    }
    assert_eq!(packed.arena_size, 8);
}

#[test]
fn simultaneous_buffers_stack() {
    let packed = check_invariants(
        &build(vec![local(8, 0, 9), local(4, 0, 9), local(2, 0, 9)]),
        1,
    );

    assert_eq!(at(&packed, 0), 0);
    assert_eq!(at(&packed, 1), 8);
    assert_eq!(at(&packed, 2), 12);
    assert_eq!(packed.arena_size, 14);
}

#[test]
fn touching_lifetimes_do_not_share() {
    let packed = check_invariants(&build(vec![local(8, 0, 5), local(8, 5, 9)]), 1);

    assert_ne!(
        at(&packed, 0),
        at(&packed, 1),
        "a buffer dying at step 5 shared memory with one born at step 5",
    );
    assert_eq!(packed.arena_size, 16);
}

#[test]
fn dead_regions_are_reused_by_later_buffers() {
    let packed = check_invariants(
        &build(vec![
            local(1024, 0, 1),
            local(1, 1, 2),
            local(1024, 3, 4),
            local(1, 4, 5),
        ]),
        1,
    );

    assert_eq!(at(&packed, 0), at(&packed, 2));
    assert_eq!(at(&packed, 1), at(&packed, 3));
    assert_eq!(packed.arena_size, 1025);
}

#[test]
fn stacked_buffers_are_padded_up_to_the_alignment() {
    // Both buffers tie on size and birth, so which one lands at the base is
    // up to the sort; only the pair of offsets is fixed.
    let packed = check_invariants(&build(vec![local(8, 0, 9), local(8, 0, 9)]), 32);

    let mut offsets = [at(&packed, 0), at(&packed, 1)];
    offsets.sort_unstable();

    assert_eq!(offsets, [0, 32]);
    assert_eq!(packed.arena_size, 40);
}

#[test]
fn reuse_still_starts_at_the_base_under_alignment() {
    let packed = check_invariants(&build(vec![local(8, 0, 1), local(8, 2, 3)]), 32);

    assert_eq!(at(&packed, 0), 0);
    assert_eq!(at(&packed, 1), 0);
}

// Occupied over one window: [0,10), [14,20), [30,40).
// Gaps: 4 elements at 10, 10 elements at 20.
fn gapped_skyline() -> (Buffers, Vec<PackedBuffer>) {
    let buffers = build(vec![local(10, 0, 9), local(6, 0, 9), local(10, 0, 9)]);

    let slots = vec![
        PackedBuffer {
            buffer: BufferId(0),
            offset: 0,
        },
        PackedBuffer {
            buffer: BufferId(1),
            offset: 14,
        },
        PackedBuffer {
            buffer: BufferId(2),
            offset: 30,
        },
    ];

    (buffers, slots)
}

fn fit_skyline(start: usize, end: usize, len: usize, alignment: usize) -> usize {
    let (buffers, slots) = gapped_skyline();
    fit_len(
        &slots,
        InstrPos(start),
        InstrPos(end),
        len,
        alignment,
        &buffers,
    )
}

#[test]
fn fit_len_prefers_the_tighter_gap() {
    assert_eq!(fit_skyline(0, 9, 3, 1), 10);
}

#[test]
fn fit_len_takes_a_gap_it_exactly_fills() {
    assert_eq!(fit_skyline(0, 9, 4, 1), 10);
}

#[test]
fn fit_len_skips_a_gap_one_element_too_small() {
    assert_eq!(fit_skyline(0, 9, 5, 1), 20);
}

#[test]
fn fit_len_appends_when_no_gap_is_big_enough() {
    assert_eq!(fit_skyline(0, 9, 11, 1), 40);
}

#[test]
fn fit_len_ignores_buffers_that_are_not_alive_together() {
    assert_eq!(fit_skyline(20, 30, 11, 1), 0);
}

#[test]
fn fit_len_aligns_the_gap_it_picks() {
    assert_eq!(fit_skyline(0, 9, 3, 4) % 4, 0);
}

/// Raw generated buffer: `(len, start, end, provenance roll)`.
type RawSpec = (usize, usize, usize, u8);

/// Rolls 0..=3 pick one of the four non-local provenances; anything higher is local.
fn provenance_from(roll: u8) -> BufferProvenance {
    match roll {
        0 => BufferProvenance::Global,
        1 => BufferProvenance::Foreign,
        2 => BufferProvenance::External,
        3 => BufferProvenance::Outside,
        _ => BufferProvenance::Local,
    }
}

fn build_raw(raw: &[RawSpec]) -> Buffers {
    build(
        raw.iter()
            .map(|&(len, start, end, roll)| Spec {
                len,
                start,
                end,
                provenance: provenance_from(roll),
            })
            .collect(),
    )
}

prop_compose! {
    fn arb_specs(max_buffers: usize)(
        raw in prop::collection::vec(
            (0usize..64, 0usize..24, 0usize..24, 0u8..12),
            1..=max_buffers,
        )
    ) -> Vec<RawSpec> {
        raw.into_iter()
            .map(|(len, a, b, roll)| (len, a.min(b), a.max(b), roll))
            .collect()
    }
}

proptest! {
    #[test]
    fn packing_never_overlaps(specs in arb_specs(24), shift in 0u32..8) {
        check_invariants(&build_raw(&specs), 1usize << shift);
    }

    #[test]
    fn packing_never_exceeds_the_unpacked_total(specs in arb_specs(24), shift in 0u32..8) {
        let alignment = 1usize << shift;
        let buffers = build_raw(&specs);
        let packed = greedy_offset_pack_buffers(&buffers, alignment);

        let unpacked: usize = buffers
            .iter()
            .filter(|b| matches!(b.provenance, BufferProvenance::Local))
            .map(|b| align_up(b.len, alignment))
            .sum();

        prop_assert!(
            packed.arena_size <= unpacked,
            "packed to {} but {} would fit every buffer separately",
            packed.arena_size,
            unpacked,
        );
    }

    #[test]
    fn fully_sequential_buffers_need_only_the_largest(
        lens in prop::collection::vec(1usize..512, 1..12),
        shift in 0u32..8,
    ) {
        let specs: Vec<Spec> = lens
            .iter()
            .enumerate()
            .map(|(i, &len)| local(len, i * 2, i * 2 + 1))
            .collect();

        let packed = check_invariants(&build(specs), 1usize << shift);

        prop_assert_eq!(packed.arena_size, *lens.iter().max().unwrap());
    }
}
