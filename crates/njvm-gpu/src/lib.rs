#![no_std]

//! Idiomatic, zero-`unsafe` pure-Rust GPU/SIMT programming library for `rustc_codegen_njvm`.
//!
//! User kernels are written in normal safe Rust using `#[gpu_kernel(workgroup = [64, 1, 1])]`,
//! `#[gpu_shared]`, `Buffer<T>`, `BufferMut<T>`, `Shared<T, N>`, `gpu::*`, and `sync::*`.
//! The `#[gpu_kernel]` proc-macro expands `Buffer<T>` / `BufferMut<T>` parameters into the
//! `(ptr, len)` C-ABI expected by `njvm-vk-run` and `njvm-metal-run`, keeping all FFI and
//! pointer construction isolated inside the generated entry shim.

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

/// Prelude importing the everyday GPU programming surface.
pub mod prelude {
    pub use crate::{
        AtomicU32, Buffer, BufferMut, Dim3, Shared, gpu, gpu_kernel, gpu_panic_handler, gpu_shared,
        sync,
    };
}
