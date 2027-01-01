#![cfg_attr(not(feature = "std"), no_std)]

//! Idiomatic, zero-`unsafe` pure-Rust GPU/SIMT programming library for `rustc_codegen_njvm`.
//!
//! User kernels are written in normal safe Rust using `#[gpu_kernel(workgroup = [64, 1, 1])]`,
//! `#[gpu_shared]`, `Buffer<T>`, `BufferMut<T>`, `Shared<T, N>`, `gpu::*`, and `sync::*`,
//! and dispatched from host Rust in the same file via `my_kernel::dispatch([gx, gy, gz], ...)`
//! accepting either `&[T]`/`&mut [T]` (auto H2D/D2H) or explicit device-resident `&GpuBuf<T>`.

mod host;
pub use host::{
    BufferReadGuard, BufferWriteGuard, GpuBuf, GpuError, IntoBufferArg, IntoBufferMutArg,
    KernelScalar, ParamPacker, dispatch_raw, init, is_available, rt, shutdown,
};

use core::cell::UnsafeCell;
use core::mem::MaybeUninit;
use core::sync::atomic::{AtomicU32 as CoreAtomicU32, Ordering};

pub use njvm_gpu_macros::{gpu_kernel, gpu_shared};

/// Raw `extern "C"` symbols intercepted by `cg_njvm`.
pub mod raw {
    unsafe extern "C" {
        pub fn __njvm_gpu_global_id_x() -> u32;
        pub fn __njvm_gpu_global_id_y() -> u32;
        pub fn __njvm_gpu_global_id_z() -> u32;

        pub fn __njvm_gpu_local_id_x() -> u32;
        pub fn __njvm_gpu_local_id_y() -> u32;
        pub fn __njvm_gpu_local_id_z() -> u32;

        pub fn __njvm_gpu_workgroup_id_x() -> u32;
        pub fn __njvm_gpu_workgroup_id_y() -> u32;
        pub fn __njvm_gpu_workgroup_id_z() -> u32;

        pub fn __njvm_gpu_workgroup_size_x() -> u32;
        pub fn __njvm_gpu_workgroup_size_y() -> u32;
        pub fn __njvm_gpu_workgroup_size_z() -> u32;

        pub fn __njvm_gpu_num_workgroups_x() -> u32;
        pub fn __njvm_gpu_num_workgroups_y() -> u32;
        pub fn __njvm_gpu_num_workgroups_z() -> u32;

        pub fn __njvm_gpu_subgroup_id() -> u32;
        pub fn __njvm_gpu_subgroup_local_id() -> u32;
        pub fn __njvm_gpu_subgroup_size() -> u32;

        pub fn __njvm_gpu_workgroup_barrier();
        pub fn __njvm_gpu_workgroup_memory_barrier();
        pub fn __njvm_gpu_subgroup_barrier();
        pub fn __njvm_gpu_device_memory_barrier();

        pub fn __njvm_gpu_kernel_workgroup_size(x: u32, y: u32, z: u32);
    }
}

/// 3D unsigned coordinate / dimension vector (zero-cost when inlined).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dim3 {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

/// Thread, workgroup, and subgroup coordinate queries.
pub mod gpu {
    use crate::{Dim3, raw};

    #[inline(always)]
    pub fn global_id() -> Dim3 {
        Dim3 {
            x: unsafe { raw::__njvm_gpu_global_id_x() },
            y: unsafe { raw::__njvm_gpu_global_id_y() },
            z: unsafe { raw::__njvm_gpu_global_id_z() },
        }
    }

    #[inline(always)]
    pub fn local_id() -> Dim3 {
        Dim3 {
            x: unsafe { raw::__njvm_gpu_local_id_x() },
            y: unsafe { raw::__njvm_gpu_local_id_y() },
            z: unsafe { raw::__njvm_gpu_local_id_z() },
        }
    }

    #[inline(always)]
    pub fn workgroup_id() -> Dim3 {
        Dim3 {
            x: unsafe { raw::__njvm_gpu_workgroup_id_x() },
            y: unsafe { raw::__njvm_gpu_workgroup_id_y() },
            z: unsafe { raw::__njvm_gpu_workgroup_id_z() },
        }
    }

    #[inline(always)]
    pub fn workgroup_size() -> Dim3 {
        Dim3 {
            x: unsafe { raw::__njvm_gpu_workgroup_size_x() },
            y: unsafe { raw::__njvm_gpu_workgroup_size_y() },
            z: unsafe { raw::__njvm_gpu_workgroup_size_z() },
        }
    }

    #[inline(always)]
    pub fn num_workgroups() -> Dim3 {
        Dim3 {
            x: unsafe { raw::__njvm_gpu_num_workgroups_x() },
            y: unsafe { raw::__njvm_gpu_num_workgroups_y() },
            z: unsafe { raw::__njvm_gpu_num_workgroups_z() },
        }
    }

    /// Subgroup (warp / wavefront / SIMD-group) queries.
    pub mod subgroup {
        use crate::raw;

        #[inline(always)]
        pub fn id() -> u32 {
            unsafe { raw::__njvm_gpu_subgroup_id() }
        }

        #[inline(always)]
        pub fn lane_id() -> u32 {
            unsafe { raw::__njvm_gpu_subgroup_local_id() }
        }

        #[inline(always)]
        pub fn size() -> u32 {
            unsafe { raw::__njvm_gpu_subgroup_size() }
        }
    }
}

/// Workgroup, subgroup, and device synchronization barriers.
pub mod sync {
    use crate::raw;

    /// Workgroup execution + memory barrier.
    #[inline(always)]
    pub fn workgroup() {
        unsafe { raw::__njvm_gpu_workgroup_barrier() }
    }

    /// Workgroup memory fence without execution barrier.
    #[inline(always)]
    pub fn workgroup_memory() {
        unsafe { raw::__njvm_gpu_workgroup_memory_barrier() }
    }

    /// Subgroup execution + memory barrier.
    #[inline(always)]
    pub fn subgroup() {
        unsafe { raw::__njvm_gpu_subgroup_barrier() }
    }

    /// Device-scope memory barrier.
    #[inline(always)]
    pub fn device_memory() {
        unsafe { raw::__njvm_gpu_device_memory_barrier() }
    }
}

// ---------------- Bounds-Checked Device Buffers ----------------

/// Read-only device memory buffer carrying its element length.
///
/// In `#[gpu_kernel]`, a `Buffer<T>` parameter lowers to `(ptr: *const T, len: u32)`.
#[derive(Clone, Copy)]
pub struct Buffer<T: Copy> {
    ptr: *const T,
    len: usize,
}

impl<T: Copy> Buffer<T> {
    /// Construct from a raw device pointer and element count.
    ///
    /// # Safety
    /// `ptr` must be valid for reads of `len` elements of `T`.
    #[inline(always)]
    pub unsafe fn from_raw_parts(ptr: *const T, len: usize) -> Self {
        Self { ptr, len }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Bounds-checked element read.
    #[inline(always)]
    pub fn get(&self, index: usize) -> Option<T> {
        if index < self.len {
            Some(unsafe { self.ptr.add(index).read() })
        } else {
            None
        }
    }

    /// Construct a loop-hoisted contiguous cursor covering `offset..offset + len`.
    #[inline(always)]
    pub fn cursor(self, offset: u32, len: u32) -> Option<Cursor<T>> {
        let off_us = offset as usize;
        let len_us = len as usize;
        if off_us <= self.len && len_us <= self.len - off_us {
            Some(Cursor {
                base: self.ptr,
                off: offset,
                len,
            })
        } else {
            None
        }
    }

    /// Construct a loop-hoisted strided cursor covering `len` elements at `offset + i * stride`.
    #[inline(always)]
    pub fn strided_cursor(self, offset: u32, len: u32, stride: u32) -> Option<StridedCursor<T>> {
        let off = offset as usize;
        let n = len as usize;
        let s = stride as usize;
        if n > 0 && off < self.len && (n - 1) * s < self.len - off {
            Some(StridedCursor {
                base: self.ptr,
                off: offset,
                stride,
                len,
            })
        } else {
            None
        }
    }

    /// Construct a loop-hoisted 2D row-major grid view (`width * height <= self.len`).
    #[inline(always)]
    pub fn grid_2d(self, width: u32, height: u32) -> Option<Grid2D<T>> {
        if (width as usize) * (height as usize) <= self.len {
            Some(Grid2D {
                base: self.ptr,
                width,
                height,
            })
        } else {
            None
        }
    }
}

/// Read-write device memory buffer carrying its element length.
///
/// In `#[gpu_kernel]`, a `BufferMut<T>` parameter lowers to `(ptr: *mut T, len: u32)`.
pub struct BufferMut<T: Copy> {
    ptr: *mut T,
    len: usize,
}

impl<T: Copy> BufferMut<T> {
    /// Construct from a raw device pointer and element count.
    ///
    /// # Safety
    /// `ptr` must be valid for reads and writes of `len` elements of `T`.
    #[inline(always)]
    pub unsafe fn from_raw_parts(ptr: *mut T, len: usize) -> Self {
        Self { ptr, len }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Bounds-checked element read.
    #[inline(always)]
    pub fn get(&self, index: usize) -> Option<T> {
        if index < self.len {
            Some(unsafe { self.ptr.add(index).read() })
        } else {
            None
        }
    }

    /// Bounds-checked element write (out-of-bounds writes are ignored).
    #[inline(always)]
    pub fn set(&mut self, index: usize, value: T) {
        if index < self.len {
            unsafe {
                self.ptr.add(index).write(value);
            }
        }
    }

    #[inline(always)]
    pub fn as_buffer(&self) -> Buffer<T> {
        Buffer {
            ptr: self.ptr,
            len: self.len,
        }
    }
}


// ---------------- Loop-Hoisted Checked Views (Zero-Branch Inner Loops) ----------------

/// Compile-time bounded `u32` index guaranteed to satisfy `self.get() < N`.
///
/// Enables zero-branch indexing into fixed-size `Shared<T, N>` tiles while keeping
/// `u32` induction variables and constant trip counts visible to GPU compilers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub struct Bounded<const N: u32>(u32);

impl<const N: u32> Bounded<N> {
    /// Construct a bounded index if `v < N`.
    #[inline(always)]
    pub fn new(v: u32) -> Option<Self> {
        if v < N {
            Some(Self(v))
        } else {
            None
        }
    }

    /// Construct a bounded index, clamping out-of-range values to `0` (non-divergent).
    #[inline(always)]
    pub fn clamped(v: u32) -> Self {
        const { assert!(N > 0, "Bounded<N> requires N > 0") };
        Self(if v < N { v } else { 0 })
    }

    #[inline(always)]
    pub fn get(self) -> u32 {
        self.0
    }
}

/// Loop-hoisted contiguous read-only slice view preserving the immutable base pointer
/// (enabling `__restrict` / `NonWritable` alias analysis) with a `u32` index.
#[derive(Clone, Copy)]
pub struct Cursor<T: Copy> {
    base: *const T,
    off: u32,
    len: u32,
}

impl<T: Copy> Cursor<T> {
    #[inline(always)]
    pub fn len(self) -> u32 {
        self.len
    }

    /// Read element `k` if `k < self.len` (serves directly as the `while let Some(v)` loop condition).
    #[inline(always)]
    pub fn get(self, k: u32) -> Option<T> {
        if k < self.len {
            Some(unsafe { self.base.add((self.off + k) as usize).read() })
        } else {
            None
        }
    }

    /// Pair this contiguous view with a strided view (immutable, zero `&mut self`).
    #[inline(always)]
    pub fn zip_strided(self, other: StridedCursor<T>) -> ZipCursor<T> {
        let len = if self.len < other.len {
            self.len
        } else {
            other.len
        };
        ZipCursor {
            a_base: self.base,
            a_off: self.off,
            b_base: other.base,
            b_off: other.off,
            b_stride: other.stride,
            len,
        }
    }

    /// Pair this contiguous view with another contiguous view.
    #[inline(always)]
    pub fn zip(self, other: Cursor<T>) -> ZipCursor<T> {
        let len = if self.len < other.len {
            self.len
        } else {
            other.len
        };
        ZipCursor {
            a_base: self.base,
            a_off: self.off,
            b_base: other.base,
            b_off: other.off,
            b_stride: 1,
            len,
        }
    }
}

/// Loop-hoisted strided read-only view preserving the immutable base pointer.
#[derive(Clone, Copy)]
pub struct StridedCursor<T: Copy> {
    base: *const T,
    off: u32,
    stride: u32,
    len: u32,
}

impl<T: Copy> StridedCursor<T> {
    #[inline(always)]
    pub fn len(self) -> u32 {
        self.len
    }

    #[inline(always)]
    pub fn get(self, k: u32) -> Option<T> {
        if k < self.len {
            Some(unsafe { self.base.add((self.off + k * self.stride) as usize).read() })
        } else {
            None
        }
    }
}

/// Loop-hoisted paired view over a contiguous sequence `a` and a strided sequence `b`.
///
/// Bounds are verified once before the loop; `get(k)` checks only `k < len` (the loop condition)
/// and keeps both base pointers immutable for `__restrict` / `NonWritable` optimization.
#[derive(Clone, Copy)]
pub struct ZipCursor<T: Copy> {
    a_base: *const T,
    a_off: u32,
    b_base: *const T,
    b_off: u32,
    b_stride: u32,
    len: u32,
}

impl<T: Copy> ZipCursor<T> {
    #[inline(always)]
    pub fn len(self) -> u32 {
        self.len
    }

    #[inline(always)]
    pub fn get(self, k: u32) -> Option<(T, T)> {
        if k < self.len {
            let av = unsafe { self.a_base.add((self.a_off + k) as usize).read() };
            let bv = unsafe { self.b_base.add((self.b_off + k * self.b_stride) as usize).read() };
            Some((av, bv))
        } else {
            None
        }
    }
}

/// Bounds-checked 2D row-major read-only grid view (`width * height <= buf.len`).
#[derive(Clone, Copy)]
pub struct Grid2D<T: Copy> {
    base: *const T,
    width: u32,
    height: u32,
}

impl<T: Copy> Grid2D<T> {
    #[inline(always)]
    pub fn width(self) -> u32 {
        self.width
    }

    #[inline(always)]
    pub fn height(self) -> u32 {
        self.height
    }

    /// Checked read of cell `(x, y)`.
    #[inline(always)]
    pub fn get(self, x: u32, y: u32) -> Option<T> {
        if x < self.width && y < self.height {
            Some(unsafe { self.base.add((y * self.width + x) as usize).read() })
        } else {
            None
        }
    }

    /// Verify once that `(x, y)` is strictly interior (`1 <= x < width - 1`, `1 <= y < height - 1`),
    /// returning a branchless 5-point stencil accessor that preserves the immutable base pointer.
    #[inline(always)]
    pub fn interior(self, x: u32, y: u32) -> Option<InteriorCell2D<T>> {
        if x > 0 && x + 1 < self.width && y > 0 && y + 1 < self.height {
            Some(InteriorCell2D {
                base: self.base,
                idx: y * self.width + x,
                stride: self.width,
            })
        } else {
            None
        }
    }
}

/// Branchless 5-point stencil accessor for a verified interior 2D grid cell.
#[derive(Clone, Copy)]
pub struct InteriorCell2D<T: Copy> {
    base: *const T,
    idx: u32,
    stride: u32,
}

impl<T: Copy> InteriorCell2D<T> {
    #[inline(always)]
    pub fn center(self) -> T {
        unsafe { self.base.add(self.idx as usize).read() }
    }

    #[inline(always)]
    pub fn left(self) -> T {
        unsafe { self.base.add((self.idx - 1) as usize).read() }
    }

    #[inline(always)]
    pub fn right(self) -> T {
        unsafe { self.base.add((self.idx + 1) as usize).read() }
    }

    #[inline(always)]
    pub fn up(self) -> T {
        unsafe { self.base.add((self.idx - self.stride) as usize).read() }
    }

    #[inline(always)]
    pub fn down(self) -> T {
        unsafe { self.base.add((self.idx + self.stride) as usize).read() }
    }
}

// ---------------- Workgroup Shared Memory ----------------

/// Workgroup-shared fixed-size array declared with `#[gpu_shared]`.
///
/// Following GPU SIMT conventions (similar to CubeCL), `load` and `store` are safe and
/// bounds-checked; cross-thread ordering is established via `sync::workgroup()`.
#[repr(transparent)]
pub struct Shared<T, const N: usize> {
    data: UnsafeCell<MaybeUninit<[T; N]>>,
}

unsafe impl<T, const N: usize> Sync for Shared<T, N> {}

impl<T, const N: usize> Shared<T, N> {
    pub const fn new() -> Self {
        Self {
            data: UnsafeCell::new(MaybeUninit::uninit()),
        }
    }

    #[inline(always)]
    pub const fn len(&self) -> usize {
        N
    }

    #[inline(always)]
    pub const fn is_empty(&self) -> bool {
        N == 0
    }

    #[inline(always)]
    fn as_ptr(&self) -> *mut T {
        self.data.get() as *mut T
    }
}

impl<T: Copy, const N: usize> Shared<T, N> {
    /// Bounds-checked read from workgroup-shared memory.
    #[inline(always)]
    pub fn get(&self, index: usize) -> Option<T> {
        if index < N {
            Some(unsafe { self.as_ptr().add(index).read() })
        } else {
            None
        }
    }

    /// Safe SIMT read from workgroup-shared memory (clamps index to 0 if out of bounds).
    #[inline(always)]
    pub fn load(&self, index: usize) -> T {
        const { assert!(N > 0, "Shared<T, N> requires N > 0") };
        let idx = if index < N { index } else { 0 };
        unsafe { self.as_ptr().add(idx).read() }
    }

    /// Safe bounds-checked write to workgroup-shared memory (out-of-bounds writes are ignored).
    #[inline(always)]
    pub fn store(&self, index: usize, value: T) {
        if index < N {
            unsafe {
                self.as_ptr().add(index).write(value);
            }
        }
    }

    /// Zero-branch read from shared memory using a compile-time bounded index.
    #[inline(always)]
    pub fn load_bounded<const M: u32>(&self, idx: Bounded<M>) -> T {
        const { assert!((M as usize) <= N, "Bounded<M> exceeds Shared<T, N> capacity") };
        unsafe { self.as_ptr().add(idx.0 as usize).read() }
    }

    /// Zero-branch write to shared memory using a compile-time bounded index.
    #[inline(always)]
    pub fn store_bounded<const M: u32>(&self, idx: Bounded<M>, value: T) {
        const { assert!((M as usize) <= N, "Bounded<M> exceeds Shared<T, N> capacity") };
        unsafe { self.as_ptr().add(idx.0 as usize).write(value) };
    }

    /// Zero-branch 2D tile read from shared memory (`row * C + col`).
    #[inline(always)]
    pub fn load_2d<const R: u32, const C: u32>(&self, row: Bounded<R>, col: Bounded<C>) -> T {
        const { assert!((R as usize) * (C as usize) <= N, "2D tile exceeds Shared<T, N> capacity") };
        unsafe { self.as_ptr().add((row.0 * C + col.0) as usize).read() }
    }

    /// Zero-branch 2D tile write to shared memory (`row * C + col`).
    #[inline(always)]
    pub fn store_2d<const R: u32, const C: u32>(&self, row: Bounded<R>, col: Bounded<C>, value: T) {
        const { assert!((R as usize) * (C as usize) <= N, "2D tile exceeds Shared<T, N> capacity") };
        unsafe { self.as_ptr().add((row.0 * C + col.0) as usize).write(value) };
    }
}

// ---------------- Safe 32-bit GPU Atomics ----------------

/// Safe 32-bit unsigned atomic for device or workgroup-shared memory
/// (portable across Vulkan SPIR-V 1.5 and macOS Metal MSL 3.x).
#[repr(transparent)]
pub struct AtomicU32 {
    inner: CoreAtomicU32,
}

impl AtomicU32 {
    pub const fn new(val: u32) -> Self {
        Self {
            inner: CoreAtomicU32::new(val),
        }
    }

    #[inline(always)]
    pub fn load(&self) -> u32 {
        self.inner.load(Ordering::SeqCst)
    }

    #[inline(always)]
    pub fn store(&self, val: u32) {
        self.inner.store(val, Ordering::SeqCst)
    }

    #[inline(always)]
    pub fn fetch_add(&self, val: u32) -> u32 {
        self.inner.fetch_add(val, Ordering::SeqCst)
    }

    #[inline(always)]
    pub fn fetch_sub(&self, val: u32) -> u32 {
        self.inner.fetch_sub(val, Ordering::SeqCst)
    }

    #[inline(always)]
    pub fn fetch_and(&self, val: u32) -> u32 {
        self.inner.fetch_and(val, Ordering::SeqCst)
    }

    #[inline(always)]
    pub fn fetch_or(&self, val: u32) -> u32 {
        self.inner.fetch_or(val, Ordering::SeqCst)
    }

    #[inline(always)]
    pub fn fetch_xor(&self, val: u32) -> u32 {
        self.inner.fetch_xor(val, Ordering::SeqCst)
    }

    #[inline(always)]
    pub fn swap(&self, val: u32) -> u32 {
        self.inner.swap(val, Ordering::SeqCst)
    }

    #[inline(always)]
    pub fn compare_exchange(&self, expected: u32, desired: u32) -> Result<u32, u32> {
        self.inner
            .compare_exchange(expected, desired, Ordering::SeqCst, Ordering::SeqCst)
    }
}

impl<const N: usize> Shared<AtomicU32, N> {
    /// Access an atomic element in workgroup-shared memory.
    #[inline(always)]
    pub fn atomic(&self, index: usize) -> Option<&AtomicU32> {
        if index < N {
            Some(unsafe { &*self.as_ptr().add(index) })
        } else {
            None
        }
    }
}

/// Minimal `#[panic_handler]` for `#![no_std]` GPU kernel crates.
#[macro_export]
macro_rules! gpu_panic_handler {
    () => {
        #[panic_handler]
        fn __njvm_gpu_panic(_info: &core::panic::PanicInfo) -> ! {
            loop {}
        }
    };
}

/// Prelude importing the everyday device and host GPU programming surface.
pub mod prelude {
    pub use crate::{
        AtomicU32, Bounded, Buffer, BufferMut, Cursor, Dim3, GpuBuf, GpuError, Grid2D,
        InteriorCell2D, Shared, StridedCursor, ZipCursor, gpu, gpu_kernel, gpu_panic_handler,
        gpu_shared, sync,
    };
}
