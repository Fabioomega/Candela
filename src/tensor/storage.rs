use std::iter::zip;
use std::ops::Index;
use std::sync::Arc;

use crate::OpError;
use crate::tensor::iter::{InformedIter, Iter, StepInfo};
use crate::tensor::mem_formats::layout::{Layout, validate_shape};
use crate::tensor::traits::Dimension;
use crate::tensor::walker::all2;

//////////////////////////////////////////////////////////////////////////////////////////////////

#[derive(Debug)]
pub struct Storage<T> {
    storage: Arc<Vec<T>>,
}

impl<T> Storage<T> {
    #[inline]
    pub fn from_arc(buffer: Arc<Vec<T>>) -> Self {
        Self { storage: buffer }
    }

    #[inline]
    pub fn from_vec(vector: Vec<T>) -> Self {
        Self {
            storage: Arc::new(vector),
        }
    }

    #[inline]
    pub(crate) fn try_into_buffer(self) -> Option<Vec<T>> {
        Arc::into_inner(self.storage)
    }

    #[inline]
    pub fn data(&self) -> &[T] {
        &self.storage
    }

    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.data().as_ptr()
    }
}

impl<T: Clone> Storage<T> {
    #[inline]
    pub fn from_scalar(scalar: T, len: usize) -> Self {
        Self {
            storage: Arc::new(vec![scalar; len]),
        }
    }

    #[inline]
    pub fn deep_clone(&self) -> Self {
        let b = self.storage.to_vec();
        Storage::from_vec(b)
    }
}

impl<T> Clone for Storage<T> {
    fn clone(&self) -> Self {
        Storage::from_arc(self.storage.clone())
    }
}

//////////////////////////////////////////////////////////////////////////////////////////////////

#[derive(Debug)]
pub struct TensorData<T> {
    pub(crate) storage: Storage<T>,
    layout: Layout,
}

impl<T: Clone> TensorData<T> {
    #[inline]
    pub fn new(storage: Storage<T>, layout: Layout) -> Self {
        Self { storage, layout }
    }

    #[inline]
    pub fn from_scalar(scalar: T, shape: &[usize]) -> Self {
        validate_shape(shape).unwrap_or_else(|e| panic!("{}", e));
        let len: usize = shape.iter().product();

        Self {
            storage: Storage::from_scalar(scalar, len),
            layout: Layout::new(shape),
        }
    }

    #[inline]
    pub fn from_vec(vector: Vec<T>, shape: &[usize], offset: usize) -> Self {
        validate_shape(shape).unwrap_or_else(|e| panic!("{}", e));
        let expected: usize = shape.iter().product();
        assert!(
            vector.len() == expected,
            "buffer length {} does not match shape {:?} (product {})",
            vector.len(),
            shape,
            expected
        );

        Self {
            storage: Storage::from_vec(vector),
            layout: Layout::new(shape).with_offset(offset),
        }
    }

    #[inline]
    pub fn from_vec_with_layout(vector: Vec<T>, layout: Layout) -> Self {
        assert!(
            layout.stride().iter().all(|s| *s >= 0),
            "negative strides are not supported"
        );
        assert!(
            layout.last() < vector.len(),
            "the layout indexes outside of the buffer"
        );

        Self {
            storage: Storage::from_vec(vector),
            layout,
        }
    }

    #[inline]
    pub fn data(&self) -> &[T] {
        self.storage.data()
    }

    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.storage.as_ptr().wrapping_add(self.offset())
    }

    #[inline]
    pub fn iter(&self) -> Iter<'_, T> {
        Iter::new(self.storage.data(), self.layout())
    }

    /// Iterate over the backing buffer using `layout` instead of this storage's own
    /// layout. Useful for traversals more exotic than the safe interface exposes.
    ///
    /// # Safety
    ///
    /// `layout` must be a valid transformation of this storage's current layout -
    /// every index it addresses must fall within the backing buffer. A layout
    /// derived from this storage's layout (a view, slice, transpose, or broadcast
    /// of it) upholds this; an unrelated layout may read out of bounds and is
    /// undefined behaviour. The `debug_assert!` below is only a coarse guard, not
    /// a full bounds check.
    #[inline]
    pub unsafe fn iter_as_layout<'a>(&'a self, layout: &'a Layout) -> Iter<'a, T> {
        debug_assert!(
            self.layout().len() >= layout.len() && self.layout.offset() >= layout.offset()
        );
        Iter::new(self.storage.data(), layout)
    }

    #[inline]
    pub fn informed_iter(&self) -> InformedIter<'_, T> {
        InformedIter::new(self.storage.data(), &self.layout)
    }

    #[inline]
    pub fn deep_clone(&self) -> Self {
        Self {
            storage: self.storage.deep_clone(),
            layout: self.layout.clone(),
        }
    }

    #[inline]
    pub fn get(&self, index: &[usize]) -> Result<&T, OpError> {
        if self.layout.shape().len() != index.len() {
            return Err(OpError::NotEnoughAxes(
                self.layout.shape().len(),
                index.len(),
            ));
        }

        let mut pos: i64 = 0;

        for (i, (&stride, &step)) in zip(self.layout.stride(), index).enumerate() {
            if step >= self.shape()[i] {
                return Err(OpError::IndexOutOfBounds);
            }

            pos += stride as i64 * step as i64;
        }

        Ok(unsafe { &(*self.as_ptr().wrapping_add(pos as usize)) })
    }

    #[inline]
    pub fn item(&self) -> &T {
        unsafe { &(*self.as_ptr()) }
    }

    #[inline]
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    #[inline]
    pub fn as_tensor_storage(&self) -> TensorStorage<T> {
        TensorStorage::new(
            StorageKind::Global(self.storage.storage.clone()),
            self.layout.clone(),
        )
    }
}

impl<T: Clone> Clone for TensorData<T> {
    fn clone(&self) -> Self {
        Self {
            storage: self.storage.clone(),
            layout: self.layout.clone(),
        }
    }
}

impl<T> Dimension for TensorData<T> {
    #[inline]
    fn layout(&self) -> &Layout {
        &self.layout
    }
}

impl<T> PartialEq for TensorData<T>
where
    T: Copy + PartialEq,
{
    fn eq(&self, other: &Self) -> bool {
        if self.layout.len() != other.layout.len() {
            return false;
        }

        all2(
            TensorIn::new(self.data(), self.layout()),
            TensorIn::new(other.data(), other.layout()),
            |&el1, &el2| el1 == el2,
        )
    }
}

impl<T> Index<&[usize]> for TensorData<T>
where
    T: Copy,
{
    type Output = T;

    fn index(&self, index: &[usize]) -> &Self::Output {
        self.get(index).expect("index is out of bounds, probably")
    }
}

impl<T: std::fmt::Display + Copy> std::fmt::Display for TensorData<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut indent = 0;
        let mut in_seq = false;

        debug_assert!(!self.shape().is_empty(), "TensorData rank must be >= 1");
        let last = self.shape().len() - 1;

        for step in self.informed_iter() {
            match step {
                StepInfo::EnterDimension(dim) => {
                    write!(f, "{:indent$}[", "", indent = indent)?;
                    indent += 2;

                    if dim != last {
                        writeln!(f)?;
                    }
                }
                StepInfo::ExitDimension(dim) => {
                    indent -= 2;
                    in_seq = false;

                    if dim != last {
                        write!(f, "{:indent$}", "", indent = indent)?;
                    }

                    writeln!(f, "]")?;
                }
                StepInfo::Value(v) => {
                    if in_seq {
                        write!(f, ", ")?;
                    }

                    write!(f, "{:>4}", v)?;

                    in_seq = true;
                }
                _ => {}
            }
        }

        Ok(())
    }
}

//////////////////////////////////////////////////////////////////////////////////////////////////

#[derive(Clone)]
pub(crate) enum StorageKind<T> {
    Global(Arc<Vec<T>>),
    Local { ptr: *mut T, len: usize },
}

impl<T> StorageKind<T> {
    pub fn from_vec(v: Vec<T>) -> Self {
        StorageKind::Global(Arc::new(v))
    }

    pub fn from_local(ptr: *mut T, len: usize) -> Self {
        StorageKind::Local { ptr, len }
    }
}

#[derive(Clone)]
pub(crate) struct TensorStorage<T> {
    pub storage: StorageKind<T>,
    layout: Layout,
}

impl<T: Clone> TensorStorage<T> {
    #[inline]
    pub fn new(storage: StorageKind<T>, layout: Layout) -> Self {
        Self { storage, layout }
    }

    #[inline]
    pub fn from_storage(s: &Storage<T>, layout: Layout) -> Self {
        Self {
            storage: StorageKind::Global(s.storage.clone()),
            layout,
        }
    }

    #[inline]
    pub fn with_layout(&self, layout: Layout) -> Self {
        Self {
            storage: self.storage.clone(),
            layout,
        }
    }

    #[inline]
    pub fn into_layout(mut self, layout: Layout) -> Self {
        self.layout = layout;

        self
    }

    #[inline]
    pub fn mut_data(&mut self) -> Option<&mut [T]> {
        match &mut self.storage {
            StorageKind::Global(buffer) => Arc::get_mut(buffer).map(|buffer| buffer.as_mut()),
            StorageKind::Local { ptr, len } => unsafe {
                Some(std::slice::from_raw_parts_mut(*ptr, *len))
            },
        }
    }

    #[inline]
    pub fn as_in(&self) -> TensorIn<'_, T> {
        match &self.storage {
            StorageKind::Local { ptr, len } => TensorIn::new(
                unsafe { std::slice::from_raw_parts(*ptr, *len) },
                &self.layout,
            ),
            StorageKind::Global(v) => TensorIn::new(&v, &self.layout),
        }
    }

    #[inline]
    pub fn into_data(self) -> TensorData<T> {
        if let StorageKind::Global(v) = self.storage {
            TensorData::new(Storage::from_arc(v), self.layout)
        } else {
            unreachable!("arenas cannot become TensorData at all")
        }
    }
}

impl<T> Dimension for TensorStorage<T> {
    fn layout(&self) -> &Layout {
        &self.layout
    }
}

#[derive(Clone, Copy)]
pub struct TensorIn<'a, T> {
    data: &'a [T],
    layout: &'a Layout,
}

impl<'a, T> TensorIn<'a, T> {
    pub(crate) fn new(data: &'a [T], layout: &'a Layout) -> Self {
        Self { data, layout }
    }

    #[inline]
    pub fn data(&self) -> &'a [T] {
        self.data
    }

    #[inline]
    pub fn as_ptr(&self) -> *const T {
        self.data.as_ptr().wrapping_add(self.offset())
    }

    #[inline]
    pub unsafe fn iter_as_layout<'b>(&'b self, layout: &'b Layout) -> Iter<'b, T> {
        debug_assert!(
            self.layout().len() >= layout.len() && self.layout.offset() >= layout.offset()
        );

        Iter::new(self.data(), layout)
    }
}

impl<'a, T> Dimension for TensorIn<'a, T> {
    fn layout(&self) -> &Layout {
        &self.layout
    }
}
