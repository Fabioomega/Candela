use rayon::prelude::*;
use std::iter::zip;
use std::ops::ControlFlow;

use crate::{
    Dimension, Layout,
    tensor::{MAX_DIMS, storage::TensorIn},
};

pub struct Extent<const N: usize> {
    counter: [usize; MAX_DIMS],
    rows_remaining: usize,
    rows_until_wrap: usize,
    inner_start: usize,
    inner_end: usize,
    offsets: [usize; N],
}

#[inline(always)]
unsafe fn next_chunk<'a, T>(chunks: &mut std::slice::ChunksExactMut<'a, T>) -> &'a mut [T] {
    let chunk = chunks.next();
    debug_assert!(chunk.is_some(), "walk emitted more chunks than `out` holds");
    // SAFETY: the caller drives this iterator in lockstep with the walk, which
    // yields exactly as many chunks as `out` was split into.
    unsafe { chunk.unwrap_unchecked() }
}

fn simplify_layout<const N: usize>(
    layouts: [&Layout; N],
) -> (usize, [usize; MAX_DIMS], [[i32; MAX_DIMS]; N]) {
    let rank: usize = layouts[0].shape().len();
    let mut shape = [0usize; MAX_DIMS];
    let mut strides = [[0i32; MAX_DIMS]; N];

    let mut w: usize = 0;

    shape[0] = layouts[0].shape()[0];
    for i in 0..N {
        strides[i][0] = layouts[i].stride()[0];
    }

    for i in 1..rank {
        // Chop leading ones
        if shape[w] == 1 {
            shape[w] = layouts[0].shape()[i];
            for n in 0..N {
                strides[n][w] = layouts[n].stride()[i];
            }
            continue;
        }

        // Skip ones / chop traling ones
        if layouts[0].shape()[i] == 1 {
            continue;
        }

        let mut mergeable = true;
        for n in 0..N {
            if strides[n][w] != layouts[n].stride()[i] * (layouts[n].shape()[i] as i32) {
                mergeable = false;
                break;
            }
        }

        if mergeable {
            shape[w] *= layouts[0].shape()[i];
        } else {
            w += 1;
            shape[w] = layouts[0].shape()[i];
        }

        for n in 0..N {
            strides[n][w] = layouts[n].stride()[i];
        }
    }

    (w + 1, shape, strides)
}

pub struct DimWalker<'a, const N: usize> {
    rank: usize,
    layouts: [&'a Layout; N],
    shape: [usize; MAX_DIMS],
    strides: [[i32; MAX_DIMS]; N],
    /// Distance between neighbouring elements inside a row.
    elem_stride: [isize; N],
    /// Distance from the start of one row to the start of the next.
    row_step: [isize; N],
    /// The jump taken when dim `d` ticks over, from where the last row step
    /// left the walk to the first row of the next block. Only `0..rank - 2` is
    /// meaningful; see `DimWalker::new` for how it is derived.
    carry: [[isize; MAX_DIMS]; N],
    row_len: usize,
    is_fully_contiguous: bool,
}

const fn pad_const<const N: usize, const M: usize>(src: [usize; N]) -> [usize; M] {
    assert!(N <= M);
    let mut dst = [0; M];
    let mut i = 0;
    while i < N {
        dst[i] = src[i];
        i += 1;
    }
    dst
}

impl<'a, const N: usize> DimWalker<'a, N> {
    #[inline]
    pub fn new(layouts: [&'a Layout; N]) -> Self {
        assert!(layouts.windows(2).all(|w| w[0].shape() == w[1].shape()));

        if layouts.iter().all(|l| l.is_contiguous()) {
            let rank = 2;
            let len = layouts[0].len();

            return Self {
                rank,
                layouts,
                shape: pad_const([1, len]),
                strides: [[1; MAX_DIMS]; N],
                elem_stride: [1; N],
                row_step: [0; N], // for a single row the value don't matter
                carry: [[0; MAX_DIMS]; N],
                row_len: len,
                is_fully_contiguous: true,
            };
        }

        let (mut rank, mut shape, mut strides) = simplify_layout(layouts);

        if rank == 1 {
            shape[1] = shape[0];
            shape[0] = 1;

            for i in 0..N {
                strides[i][1] = strides[i][0];
            }

            rank += 1;
        }

        let last = rank - 1;

        let elem_stride: [isize; N] = std::array::from_fn(|n| strides[n][last] as isize);
        let row_step: [isize; N] = std::array::from_fn(|n| strides[n][last - 1] as isize);
        let carry: [[isize; MAX_DIMS]; N] = std::array::from_fn(|n| {
            let mut carry = [0isize; MAX_DIMS];
            let mut travelled = row_step[n] * shape[last - 1] as isize;

            for d in (0..last - 1).rev() {
                let stride = strides[n][d] as isize;
                carry[d] = stride - travelled;
                travelled += stride * (shape[d] as isize - 1);
            }

            carry
        });

        Self {
            rank,
            layouts,
            shape,
            strides,
            elem_stride,
            row_step,
            carry,
            row_len: shape[rank - 1],
            is_fully_contiguous: false,
        }
    }

    #[inline]
    pub fn whole(&self) -> Extent<N> {
        let counter: [usize; MAX_DIMS] = [0; MAX_DIMS];
        let offsets: [usize; N] = self.layouts.map(|l| l.offset());

        let last = self.rank - 1;
        let n_rows: usize = self.shape[0..last].iter().product();

        Extent {
            counter,
            rows_remaining: n_rows,
            rows_until_wrap: self.shape[last - 1],
            inner_start: 0,
            inner_end: 0,
            offsets,
        }
    }

    #[inline]
    pub fn extent(&self, start: usize, end: usize) -> Extent<N> {
        let mut counter: [usize; MAX_DIMS] = [0; MAX_DIMS];
        let mut offsets: [usize; N] = self.layouts.map(|l| l.offset());

        let last = self.rank - 1;

        let start_pos = start / self.row_len;
        let end_pos = end / self.row_len;

        let mut acc = start_pos;

        for i in (0..last).rev() {
            // start
            counter[i] = acc % self.shape[i];
            acc /= self.shape[i];

            for n in 0..N {
                offsets[n] = offsets[n]
                    .wrapping_add_signed(counter[i] as isize * self.strides[n][i] as isize);
            }
        }

        let rows_remaining: usize = end_pos - start_pos;
        let rows_until_wrap: usize = self.shape[last - 1] - counter[last - 1];
        let inner_start = start % self.row_len;
        let inner_end = end % self.row_len;

        Extent {
            counter,
            rows_remaining,
            rows_until_wrap,
            inner_start,
            inner_end,
            offsets,
        }
    }

    #[inline]
    pub fn row(&self) -> (usize, [isize; N]) {
        (self.row_len, self.elem_stride)
    }

    #[inline]
    pub fn is_fully_contiguous(&self) -> bool {
        self.is_fully_contiguous
    }

    #[inline]
    fn walk<A, B>(
        &self,
        acc: A,
        extent: Extent<N>,
        mut f: impl FnMut(A, [usize; N], usize) -> ControlFlow<B, A>,
        mut step: impl FnMut([usize; N]) -> [usize; N],
    ) -> ControlFlow<B, A> {
        let mut offsets: [usize; N] = extent.offsets;

        let mut off_start = offsets.clone();
        off_start.iter_mut().enumerate().for_each(|(i, x)| {
            *x = x.wrapping_add_signed(self.elem_stride[i] * extent.inner_start as isize)
        });

        if extent.rows_remaining == 0 {
            return f(acc, off_start, extent.inner_end - extent.inner_start);
        }

        // start
        let mut acc = f(acc, off_start, self.row_len - extent.inner_start)?;
        offsets = step(offsets);

        // regular
        for _ in 1..extent.rows_remaining {
            acc = f(acc, offsets, self.row_len)?;
            offsets = step(offsets);
        }

        // end
        if extent.inner_end != 0 {
            acc = f(acc, offsets, extent.inner_end)?;
        }

        ControlFlow::Continue(acc)
    }

    #[inline]
    pub fn try_fold_with_extent<A, B>(
        &self,
        extent: Extent<N>,
        init: A,
        f: impl FnMut(A, [usize; N], usize) -> ControlFlow<B, A>,
    ) -> ControlFlow<B, A> {
        let last = self.rank - 1;

        let row_step: [isize; N] = self.row_step;

        if self.rank == 2 {
            let step = |mut offsets: [usize; N]| {
                for i in 0..N {
                    offsets[i] = offsets[i].wrapping_add_signed(row_step[i]);
                }

                offsets
            };

            return self.walk(init, extent, f, step);
        }

        if self.rank == 3 {
            let mut rows_until_wrap = extent.rows_until_wrap;

            let step = |mut offsets: [usize; N]| {
                for i in 0..N {
                    offsets[i] = offsets[i].wrapping_add_signed(row_step[i]);
                }

                rows_until_wrap -= 1;
                // TODO: This should be a for loop, but it had worse performance on L1-sized
                // shapes. Does that even matter? Maybe change this to a for loop to look prettier.
                if rows_until_wrap == 0 {
                    rows_until_wrap = self.shape[1];
                    for i in 0..N {
                        offsets[i] = offsets[i].wrapping_add_signed(self.carry[i][0]);
                    }
                }

                offsets
            };

            return self.walk(init, extent, f, step);
        }

        let mut counter: [usize; MAX_DIMS] = extent.counter;

        let mut rows_until_wrap = extent.rows_until_wrap;

        let step = |mut offsets: [usize; N]| {
            for i in 0..N {
                offsets[i] = offsets[i].wrapping_add_signed(row_step[i]);
            }

            rows_until_wrap -= 1;
            // TODO: This should be a for loop, but it had worse performance on L1-sized
            // shapes. Does that even matter? Maybe change this to a for loop to look prettier.
            if rows_until_wrap == 0 {
                rows_until_wrap = self.shape[last - 1];

                let last_counter = last - 2;
                counter[last_counter] += 1;
                let mut step_dim = last_counter;
                for dim in (1..last - 1).rev() {
                    if counter[dim] == self.shape[dim] {
                        counter[dim] = 0;
                        counter[dim - 1] += 1;
                        step_dim = dim - 1;
                        continue;
                    }
                    break;
                }

                for i in 0..N {
                    offsets[i] = offsets[i].wrapping_add_signed(self.carry[i][step_dim]);
                }
            }

            offsets
        };

        self.walk(init, extent, f, step)
    }

    #[inline]
    pub fn try_fold<A, B>(
        &self,
        init: A,
        f: impl FnMut(A, [usize; N], usize) -> ControlFlow<B, A>,
    ) -> ControlFlow<B, A> {
        let extent = self.whole();
        self.try_fold_with_extent(extent, init, f)
    }

    #[inline]
    pub fn fold_with_extent<A>(
        &self,
        extent: Extent<N>,
        init: A,
        mut f: impl FnMut(A, [usize; N], usize) -> A,
    ) -> A {
        match self.try_fold_with_extent(extent, init, |acc, offsets, len| {
            ControlFlow::<!, A>::Continue(f(acc, offsets, len))
        }) {
            ControlFlow::Continue(acc) => acc,
            ControlFlow::Break(never) => match never {},
        }
    }

    #[inline]
    pub fn fold<A>(&self, init: A, f: impl FnMut(A, [usize; N], usize) -> A) -> A {
        let extent = self.whole();
        self.fold_with_extent(extent, init, f)
    }

    #[inline]
    pub fn for_each_with_extent(&self, extent: Extent<N>, mut f: impl FnMut([usize; N], usize)) {
        self.fold_with_extent(extent, (), |(), offsets, len| f(offsets, len));
    }

    #[inline]
    pub fn for_each(&self, mut f: impl FnMut([usize; N])) {
        let extent = self.whole();
        self.for_each_with_extent(extent, |offsets, _| f(offsets));
    }

    #[inline]
    pub fn par_for_each<T, F>(
        &self,
        min_serial_bytes: usize,
        task_bytes: usize,
        out: &mut [T],
        f: F,
    ) where
        T: Sync + Send,
        F: Fn(&mut [T], [usize; N]) + Sync + Send,
    {
        if out.len() * size_of::<T>() < min_serial_bytes {
            let extent = self.whole();
            let mut chunks = out.chunks_exact_mut(self.row_len);

            let x = |offsets: [usize; N], _| {
                let chunk = unsafe { next_chunk(&mut chunks) };
                f(chunk, offsets)
            };

            self.for_each_with_extent(extent, x);
        } else {
            // At least one element per task, however small the budget.
            let partition_size: usize = (task_bytes / size_of::<T>()).max(1);

            out.par_chunks_mut(partition_size)
                .enumerate()
                .for_each(|(i, chunk)| {
                    let extent = self.extent(i * partition_size, i * partition_size + chunk.len());
                    let mut rest: &mut [T] = chunk;

                    let x = |offsets: [usize; N], len: usize| {
                        let (head, tail) = std::mem::take(&mut rest).split_at_mut(len);
                        f(head, offsets);
                        rest = tail;
                    };

                    self.for_each_with_extent(extent, x);
                });
        }
    }
}

///////////////////////////////////////////////////////////////

pub fn par_for_each_contiguous<T, F>(
    min_serial_bytes: usize,
    task_bytes: usize,
    out: &mut [T],
    f: F,
) where
    T: Sync + Send + Clone,
    F: Fn(usize, &mut [T]) + Sync + Send,
{
    if out.len() * size_of::<T>() < min_serial_bytes {
        f(0, out);
    } else {
        // Rayon splits an indexed iterator down to a single element unless it
        // is told where to stop; `task_bytes` is that floor.
        let partition_size: usize = (task_bytes / size_of::<T>()).max(1);

        out.par_chunks_mut(partition_size)
            .enumerate()
            .for_each(|(i, chunk)| {
                f(i * partition_size, chunk);
            });
    }
}

///////////////////////////////////////////////////////////////

#[inline]
pub fn fold_ref<'a, T, B, F>(inp: TensorIn<'a, T>, init: B, mut f: F) -> B
where
    F: FnMut(B, &'a T) -> B,
{
    let l = inp.layout();
    let inp = inp.data();

    let walker = DimWalker::new([l]);

    let (len, strides) = walker.row();
    match strides {
        [1] => walker.fold(init, |acc, offsets, _| {
            let offset = offsets[0];
            inp[offset..offset + len].iter().fold(acc, &mut f)
        }),
        [0] => walker.fold(init, |mut acc, offsets, _| {
            let offset = offsets[0];
            // SAFETY: a well-formed layout only ever visits in-bounds
            // positions of its own buffer.
            let el = unsafe { inp.get_unchecked(offset) };
            for _ in 0..len {
                acc = f(acc, el);
            }
            acc
        }),
        [s] => walker.fold(init, |mut acc, offsets, _| {
            let mut offset = offsets[0];
            for _ in 0..len {
                debug_assert!(offset < inp.len());
                // SAFETY: a well-formed layout only ever visits in-bounds
                // positions of its own buffer.
                acc = f(acc, unsafe { inp.get_unchecked(offset) });
                offset = offset.wrapping_add_signed(s);
            }
            acc
        }),
    }
}

#[inline]
pub fn fold_chunk<'a, 'b, T: Clone, B, R, E>(
    inp: TensorIn<'a, T>,
    init: B,
    mut ch: R,
    mut elem: E,
) -> B
where
    R: FnMut(B, &'a [T]) -> B,
    E: FnMut(B, T) -> B,
{
    let l = inp.layout();
    let inp = inp.data();

    let walker = DimWalker::new([l]);
    let acc = init;

    let (len, strides) = walker.row();
    match strides {
        [1] => walker.fold(acc, |acc, offsets, _| {
            let offset = offsets[0];
            ch(acc, &inp[offset..offset + len])
        }),
        [0] => walker.fold(acc, |mut acc, offsets, _| {
            let temp = inp[offsets[0]].clone();
            for _ in 0..len {
                acc = elem(acc, temp.clone())
            }

            acc
        }),
        [s] => walker.fold(acc, |mut acc, offsets, _| {
            let mut offset = offsets[0];
            for _ in 0..len {
                debug_assert!(offset < inp.len());
                // SAFETY: a well-formed layout only ever visits in-bounds
                // positions of its own buffer.
                acc = elem(acc, unsafe { inp.get_unchecked(offset) }.clone());
                offset = offset.wrapping_add_signed(s);
            }

            acc
        }),
    }
}

///////////////////////////////////////////////////////////////

#[inline]
pub fn map_chunk<'a, 'b, T: Clone, R, E>(
    inp: TensorIn<'a, T>,
    out: &'b mut [T],
    mut ch: R,
    mut elem: E,
) where
    R: FnMut(&'a [T], &'b mut [T]),
    E: FnMut(T) -> T,
{
    let l = inp.layout();
    let inp = inp.data();

    assert!(l.len() == out.len());

    let walker = DimWalker::new([l]);

    let (len, strides) = walker.row();
    let mut chunks = out.chunks_exact_mut(len);
    match strides {
        [1] => walker.for_each(|offsets| {
            let chunk = unsafe { next_chunk(&mut chunks) };
            let offset = offsets[0];
            ch(&inp[offset..offset + len], chunk);
        }),
        [0] => walker.for_each(|offsets| {
            let chunk = unsafe { next_chunk(&mut chunks) };
            let temp = inp[offsets[0]].clone();

            chunk.fill(elem(temp));
        }),
        [s] => walker.for_each(|offsets| {
            let chunk = unsafe { next_chunk(&mut chunks) };
            let mut offset = offsets[0];
            for o in chunk.iter_mut() {
                debug_assert!(offset < inp.len());
                // SAFETY: a well-formed layout only ever visits in-bounds
                // positions of its own buffer.
                *o = elem(unsafe { inp.get_unchecked(offset) }.clone());
                offset = offset.wrapping_add_signed(s);
            }
        }),
    }
}

#[inline]
pub fn map_chunk_inplace<'a, T: Clone, R, E>(out: &mut [T], l: &Layout, mut ch: R, mut elem: E)
where
    R: FnMut(&mut [T]),
    E: FnMut(T) -> T,
{
    assert!(l.last() < out.len());

    let walker = DimWalker::new([l]);

    let (len, strides) = walker.row();
    match strides {
        [1] => walker.for_each(|offsets| {
            let offset = offsets[0];
            ch(&mut out[offset..offset + len]);
        }),
        [0] => walker.for_each(|offsets| {
            let offset = offsets[0];
            let temp = out[offset].clone();

            out[offset..offset + len].fill(elem(temp));
        }),
        [s] => walker.for_each(|offsets| {
            let mut offset = offsets[0];
            for _ in 0..len {
                debug_assert!(offset < out.len());
                // SAFETY: a well-formed layout only ever visits in-bounds
                // positions of its own buffer.
                out[offset] = elem(unsafe { out.get_unchecked(offset) }.clone());
                offset = offset.wrapping_add_signed(s);
            }
        }),
    }
}

///////////////////////////////////////////////////////////////

pub fn map2<T: Clone, F: Fn(T, T) -> T>(
    inp1: TensorIn<'_, T>,
    inp2: TensorIn<'_, T>,
    out: &mut [T],
    f: F,
) {
    let l1 = inp1.layout();
    let l2 = inp2.layout();
    let inp1 = inp1.data();
    let inp2 = inp2.data();

    assert!(l1.len() == l2.len() && out.len() == l1.len());

    let walker = DimWalker::new([l1, l2]);

    let (len, strides) = walker.row();
    let mut chunks = out.chunks_exact_mut(len);
    match strides {
        [1, 1] => {
            walker.for_each(|offsets| {
                let chunk = unsafe { next_chunk(&mut chunks) };
                let it1 = inp1[offsets[0]..offsets[0] + len].iter();
                let it2 = inp2[offsets[1]..offsets[1] + len].iter();

                for (o, (x, y)) in chunk.iter_mut().zip(zip(it1, it2)) {
                    *o = f(x.clone(), y.clone());
                }
            });
        }
        [0, 0] => {
            walker.for_each(|offsets| {
                let chunk = unsafe { next_chunk(&mut chunks) };
                chunk.fill(f(inp1[offsets[0]].clone(), inp2[offsets[1]].clone()));
            });
        }
        [0, _] => {
            walker.for_each(|offsets| {
                let chunk = unsafe { next_chunk(&mut chunks) };
                let x = inp1[offsets[0]].clone();

                for (o, y) in chunk
                    .iter_mut()
                    .zip(inp2[offsets[1]..offsets[1] + len].iter())
                {
                    *o = f(x.clone(), y.clone());
                }
            });
        }
        [_, 0] => {
            walker.for_each(|offsets| {
                let chunk = unsafe { next_chunk(&mut chunks) };
                let y = inp2[offsets[1]].clone();

                for (o, x) in chunk
                    .iter_mut()
                    .zip(inp1[offsets[0]..offsets[0] + len].iter())
                {
                    *o = f(x.clone(), y.clone());
                }
            });
        }
        [s1, s2] => {
            walker.for_each(|offsets| {
                let chunk = unsafe { next_chunk(&mut chunks) };
                let mut pos1 = offsets[0];
                let mut pos2 = offsets[1];

                for o in chunk.iter_mut() {
                    debug_assert!(pos1 < inp1.len());
                    debug_assert!(pos2 < inp2.len());
                    // SAFETY: a well-formed layout only ever visits in-bounds
                    // positions of its own buffer.
                    *o = unsafe {
                        f(
                            inp1.get_unchecked(pos1).clone(),
                            inp2.get_unchecked(pos2).clone(),
                        )
                    };
                    pos1 = pos1.wrapping_add_signed(s1);
                    pos2 = pos2.wrapping_add_signed(s2);
                }
            });
        }
    }
}

pub fn map2_rayon<T, F>(
    c_serial: usize,
    s_serial: usize,
    task_bytes: usize,
    inp1: &[T],
    l1: &Layout,
    inp2: &[T],
    l2: &Layout,
    out: &mut [T],
    f: F,
) where
    T: Clone + Send + Sync,
    F: Fn(T, T) -> T + Send + Sync,
{
    let walker = DimWalker::new([l1, l2]);

    if walker.is_fully_contiguous {
        par_for_each_contiguous(c_serial, task_bytes, out, |i, chunk| {
            let (o1, o2) = (l1.offset() + i, l2.offset() + i);
            let len = chunk.len();
            let it1 = inp1[o1..o1 + len].iter();
            let it2 = inp2[o2..o2 + len].iter();

            for (o, (x, y)) in chunk.iter_mut().zip(zip(it1, it2)) {
                *o = f(x.clone(), y.clone());
            }
        });
        return;
    }

    let (_, strides) = walker.row();
    match strides {
        [1, 1] => {
            walker.par_for_each(s_serial, task_bytes, out, |chunk, offsets| {
                let len = chunk.len();

                let it1 = inp1[offsets[0]..offsets[0] + len].iter();
                let it2 = inp2[offsets[1]..offsets[1] + len].iter();

                for (o, (x, y)) in chunk.iter_mut().zip(zip(it1, it2)) {
                    *o = f(x.clone(), y.clone());
                }
            });
        }
        [0, 0] => {
            walker.par_for_each(s_serial, task_bytes, out, |chunk, offsets| {
                chunk.fill(f(inp1[offsets[0]].clone(), inp2[offsets[1]].clone()));
            });
        }
        [0, _] => {
            walker.par_for_each(s_serial, task_bytes, out, |chunk, offsets| {
                let len = chunk.len();

                let x = inp1[offsets[0]].clone();

                for (o, y) in chunk
                    .iter_mut()
                    .zip(inp2[offsets[1]..offsets[1] + len].iter())
                {
                    *o = f(x.clone(), y.clone());
                }
            });
        }
        [_, 0] => {
            walker.par_for_each(s_serial, task_bytes, out, |chunk, offsets| {
                let len = chunk.len();

                let y = inp2[offsets[1]].clone();

                for (o, x) in chunk
                    .iter_mut()
                    .zip(inp1[offsets[0]..offsets[0] + len].iter())
                {
                    *o = f(x.clone(), y.clone());
                }
            });
        }
        [s1, s2] => {
            walker.par_for_each(s_serial, task_bytes, out, |chunk, offsets| {
                let mut pos1 = offsets[0];
                let mut pos2 = offsets[1];

                for o in chunk.iter_mut() {
                    debug_assert!(pos1 < inp1.len());
                    debug_assert!(pos2 < inp2.len());
                    // SAFETY: a well-formed layout only ever visits in-bounds
                    // positions of its own buffer.
                    *o = unsafe {
                        f(
                            inp1.get_unchecked(pos1).clone(),
                            inp2.get_unchecked(pos2).clone(),
                        )
                    };
                    pos1 = pos1.wrapping_add_signed(s1);
                    pos2 = pos2.wrapping_add_signed(s2);
                }
            });
        }
    }
}

/// Assumes that the output is contiguous! Don't run on this otherwise!
///
/// Assumes the ordering (out, inp) for `f`
#[inline]
pub fn map2_inplace_rayon<'a, T, F>(
    c_serial: usize,
    s_serial: usize,
    task_bytes: usize,
    out: &mut [T],
    inp: &[T],
    l: &Layout,
    f: F,
) where
    T: Clone + Send + Sync,
    F: Fn(T, T) -> T + Send + Sync,
{
    let walker = DimWalker::new([l]);

    if walker.is_fully_contiguous {
        par_for_each_contiguous(c_serial, task_bytes, out, |i, chunk| {
            let o = l.offset() + i;
            let it = inp[o..o + chunk.len()].iter();

            for (o, x) in chunk.iter_mut().zip(it) {
                *o = f(o.clone(), x.clone());
            }
        });
        return;
    }

    let (_, strides) = walker.row();
    match strides {
        [1] => {
            walker.par_for_each(s_serial, task_bytes, out, |chunk, offsets| {
                let len = chunk.len();

                let it = inp[offsets[0]..offsets[0] + len].iter();

                for (o, x) in chunk.iter_mut().zip(it) {
                    *o = f(o.clone(), x.clone());
                }
            });
        }
        [0] => {
            walker.par_for_each(s_serial, task_bytes, out, |chunk, offsets| {
                let x = inp[offsets[0]].clone();

                chunk.iter_mut().for_each(|o| *o = f(o.clone(), x.clone()));
            });
        }
        [s] => {
            walker.par_for_each(s_serial, task_bytes, out, |chunk, offsets| {
                let mut pos = offsets[0];

                for o in chunk.iter_mut() {
                    debug_assert!(pos < inp.len());
                    // SAFETY: a well-formed layout only ever visits in-bounds
                    // positions of its own buffer.
                    *o = unsafe { f(o.clone(), inp.get_unchecked(pos).clone()) };
                    pos = pos.wrapping_add_signed(s);
                }
            });
        }
    }
}

/// Assumes that the output is contiguous! Don't run on this otherwise!
///
/// Assumes the ordering (out, inp) for `f`
#[inline]
pub fn map2_inplace<'a, T: Clone, F>(out: &mut [T], inp: TensorIn<'_, T>, f: F)
where
    F: Fn(T, T) -> T,
{
    let l = inp.layout();
    let inp = inp.data();

    assert_eq!(out.len(), l.len());

    let walker = DimWalker::new([l]);

    let (len, strides) = walker.row();
    let mut chunks = out.chunks_exact_mut(len);
    match strides {
        [1] => {
            walker.for_each(|offsets| {
                let chunk = unsafe { next_chunk(&mut chunks) };
                let it = inp[offsets[0]..offsets[0] + len].iter();

                for (o, x) in chunk.iter_mut().zip(it) {
                    *o = f(o.clone(), x.clone());
                }
            });
        }
        [0] => {
            walker.for_each(|offsets| {
                let chunk = unsafe { next_chunk(&mut chunks) };
                let x = inp[offsets[0]].clone();

                chunk.iter_mut().for_each(|o| *o = f(o.clone(), x.clone()));
            });
        }
        [s] => {
            walker.for_each(|offsets| {
                let chunk = unsafe { next_chunk(&mut chunks) };
                let mut pos = offsets[0];

                for o in chunk.iter_mut() {
                    debug_assert!(pos < inp.len());
                    // SAFETY: a well-formed layout only ever visits in-bounds
                    // positions of its own buffer.
                    *o = unsafe { f(o.clone(), inp.get_unchecked(pos).clone()) };
                    pos = pos.wrapping_add_signed(s);
                }
            });
        }
    }
}

#[inline]
pub fn all2<T, F>(inp1: TensorIn<'_, T>, inp2: TensorIn<'_, T>, mut f: F) -> bool
where
    F: FnMut(&T, &T) -> bool,
{
    let l1 = inp1.layout();
    let l2 = inp2.layout();
    let inp1 = inp1.data();
    let inp2 = inp2.data();

    let walker = DimWalker::new([l1, l2]);

    let (len, strides) = walker.row();
    let walk = match strides {
        [1, 1] => walker.try_fold((), |(), offsets, _| {
            let it1 = inp1[offsets[0]..offsets[0] + len].iter();
            let it2 = inp2[offsets[1]..offsets[1] + len].iter();

            if zip(it1, it2).all(|(x, y)| f(x, y)) {
                ControlFlow::Continue(())
            } else {
                ControlFlow::Break(())
            }
        }),
        [0, 0] => walker.try_fold((), |(), offsets, _| {
            if f(&inp1[offsets[0]], &inp2[offsets[1]]) {
                ControlFlow::Continue(())
            } else {
                ControlFlow::Break(())
            }
        }),
        [0, _] => walker.try_fold((), |(), offsets, _| {
            let x = &inp1[offsets[0]];

            if inp2[offsets[1]..offsets[1] + len].iter().all(|y| f(x, y)) {
                ControlFlow::Continue(())
            } else {
                ControlFlow::Break(())
            }
        }),
        [_, 0] => walker.try_fold((), |(), offsets, _| {
            let y = &inp2[offsets[1]];

            if inp1[offsets[0]..offsets[0] + len].iter().all(|x| f(x, y)) {
                ControlFlow::Continue(())
            } else {
                ControlFlow::Break(())
            }
        }),
        [s1, s2] => walker.try_fold((), |(), offsets, _| {
            let mut pos1 = offsets[0];
            let mut pos2 = offsets[1];

            for _ in 0..len {
                debug_assert!(pos1 < inp1.len());
                debug_assert!(pos2 < inp2.len());
                // SAFETY: a well-formed layout only ever visits in-bounds
                // positions of its own buffer.
                let (x, y) = unsafe { (inp1.get_unchecked(pos1), inp2.get_unchecked(pos2)) };

                if !f(x, y) {
                    return ControlFlow::Break(());
                }

                pos1 = pos1.wrapping_add_signed(s1);
                pos2 = pos2.wrapping_add_signed(s2);
            }

            ControlFlow::Continue(())
        }),
    };

    walk.is_continue()
}

///////////////////////////////////////////////////////////////
