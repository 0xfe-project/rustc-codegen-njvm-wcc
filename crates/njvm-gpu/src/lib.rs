#![no_std]

//! Pure-Rust GPU/SIMT intrinsics and declarative macros for `rustc_codegen_njvm`.
//!
//! All intrinsics lower directly in `cg_njvm` to architecture-independent `njvm-ir` GPU
//! primitives (`GpuBuiltin`, `GpuBarrier`, `GpuSharedVar`/`GpuSharedAddr`, `GpuKernel`,
//! and `Op::Atomic`), which `njvm-gpu-lower` (Shady Restructurizer) and `njvm-spirv`
//! compile to Vulkan 1.2+ SPIR-V 1.5 (`PhysicalStorageBuffer64`).

use core::cell::UnsafeCell;
use core::mem::MaybeUninit;
use core::sync::atomic::{AtomicU32, AtomicU64, Ordering};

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

// ---------------- Thread / Workgroup / Subgroup Coordinates ----------------

#[inline(always)]
pub fn global_invocation_id_x() -> u32 {
    unsafe { raw::__njvm_gpu_global_id_x() }
}

#[inline(always)]
pub fn global_invocation_id_y() -> u32 {
    unsafe { raw::__njvm_gpu_global_id_y() }
}

#[inline(always)]
pub fn global_invocation_id_z() -> u32 {
    unsafe { raw::__njvm_gpu_global_id_z() }
}

#[inline(always)]
pub fn local_invocation_id_x() -> u32 {
    unsafe { raw::__njvm_gpu_local_id_x() }
}

#[inline(always)]
pub fn local_invocation_id_y() -> u32 {
    unsafe { raw::__njvm_gpu_local_id_y() }
}

#[inline(always)]
pub fn local_invocation_id_z() -> u32 {
    unsafe { raw::__njvm_gpu_local_id_z() }
}

#[inline(always)]
pub fn workgroup_id_x() -> u32 {
    unsafe { raw::__njvm_gpu_workgroup_id_x() }
}

#[inline(always)]
pub fn workgroup_id_y() -> u32 {
    unsafe { raw::__njvm_gpu_workgroup_id_y() }
}

#[inline(always)]
pub fn workgroup_id_z() -> u32 {
    unsafe { raw::__njvm_gpu_workgroup_id_z() }
}

#[inline(always)]
pub fn workgroup_size_x() -> u32 {
    unsafe { raw::__njvm_gpu_workgroup_size_x() }
}

#[inline(always)]
pub fn workgroup_size_y() -> u32 {
    unsafe { raw::__njvm_gpu_workgroup_size_y() }
}

#[inline(always)]
pub fn workgroup_size_z() -> u32 {
    unsafe { raw::__njvm_gpu_workgroup_size_z() }
}

#[inline(always)]
pub fn num_workgroups_x() -> u32 {
    unsafe { raw::__njvm_gpu_num_workgroups_x() }
}

#[inline(always)]
pub fn num_workgroups_y() -> u32 {
    unsafe { raw::__njvm_gpu_num_workgroups_y() }
}

#[inline(always)]
pub fn num_workgroups_z() -> u32 {
    unsafe { raw::__njvm_gpu_num_workgroups_z() }
}

#[inline(always)]
pub fn subgroup_id() -> u32 {
    unsafe { raw::__njvm_gpu_subgroup_id() }
}

#[inline(always)]
pub fn subgroup_local_id() -> u32 {
    unsafe { raw::__njvm_gpu_subgroup_local_id() }
}

#[inline(always)]
pub fn subgroup_size() -> u32 {
    unsafe { raw::__njvm_gpu_subgroup_size() }
}

// ---------------- Synchronization Barriers ----------------

/// Workgroup execution + memory barrier (`OpControlBarrier` Workgroup).
#[inline(always)]
pub fn workgroup_barrier() {
    unsafe { raw::__njvm_gpu_workgroup_barrier() }
}

/// Alias for `workgroup_barrier`.
#[inline(always)]
pub fn sync_workgroup() {
    workgroup_barrier()
}

/// Workgroup memory fence without execution barrier.
#[inline(always)]
pub fn workgroup_memory_barrier() {
    unsafe { raw::__njvm_gpu_workgroup_memory_barrier() }
}

/// Subgroup execution + memory barrier.
#[inline(always)]
pub fn subgroup_barrier() {
    unsafe { raw::__njvm_gpu_subgroup_barrier() }
}

/// Device-scope memory barrier.
#[inline(always)]
pub fn device_memory_barrier() {
    unsafe { raw::__njvm_gpu_device_memory_barrier() }
}

/// Optional inline kernel workgroup-size declaration for plain `extern "C" fn` kernels.
#[inline(always)]
pub fn declare_workgroup_size(x: u32, y: u32, z: u32) {
    unsafe { raw::__njvm_gpu_kernel_workgroup_size(x, y, z) }
}

// ---------------- Workgroup Shared Memory ----------------

/// Workgroup-shared fixed-size array declared via `shared_memory!` or
/// `#[unsafe(link_section = ".njvm.gpu.shared")]`.
#[repr(transparent)]
pub struct SharedArray<T, const N: usize> {
    data: UnsafeCell<MaybeUninit<[T; N]>>,
}

unsafe impl<T, const N: usize> Sync for SharedArray<T, N> {}

impl<T: Copy, const N: usize> SharedArray<T, N> {
    pub const fn uninit() -> Self {
        Self {
            data: UnsafeCell::new(MaybeUninit::uninit()),
        }
    }

    #[inline(always)]
    pub fn as_ptr(&self) -> *mut T {
        self.data.get() as *mut T
    }

    #[inline(always)]
    pub unsafe fn read(&self, index: usize) -> T {
        unsafe { self.as_ptr().add(index).read() }
    }

    #[inline(always)]
    pub unsafe fn write(&self, index: usize, value: T) {
        unsafe { self.as_ptr().add(index).write(value) }
    }
}

// ---------------- Device & Shared Atomics ----------------

#[inline(always)]
pub unsafe fn atomic_load_u32(ptr: *const u32) -> u32 {
    unsafe { (*(ptr as *const AtomicU32)).load(Ordering::SeqCst) }
}

#[inline(always)]
pub unsafe fn atomic_store_u32(ptr: *mut u32, val: u32) {
    unsafe { (*(ptr as *const AtomicU32)).store(val, Ordering::SeqCst) }
}

#[inline(always)]
pub unsafe fn atomic_add_u32(ptr: *mut u32, val: u32) -> u32 {
    unsafe { (*(ptr as *const AtomicU32)).fetch_add(val, Ordering::SeqCst) }
}

#[inline(always)]
pub unsafe fn atomic_sub_u32(ptr: *mut u32, val: u32) -> u32 {
    unsafe { (*(ptr as *const AtomicU32)).fetch_sub(val, Ordering::SeqCst) }
}

#[inline(always)]
pub unsafe fn atomic_and_u32(ptr: *mut u32, val: u32) -> u32 {
    unsafe { (*(ptr as *const AtomicU32)).fetch_and(val, Ordering::SeqCst) }
}

#[inline(always)]
pub unsafe fn atomic_or_u32(ptr: *mut u32, val: u32) -> u32 {
    unsafe { (*(ptr as *const AtomicU32)).fetch_or(val, Ordering::SeqCst) }
}

#[inline(always)]
pub unsafe fn atomic_xor_u32(ptr: *mut u32, val: u32) -> u32 {
    unsafe { (*(ptr as *const AtomicU32)).fetch_xor(val, Ordering::SeqCst) }
}

#[inline(always)]
pub unsafe fn atomic_xchg_u32(ptr: *mut u32, val: u32) -> u32 {
    unsafe { (*(ptr as *const AtomicU32)).swap(val, Ordering::SeqCst) }
}

#[inline(always)]
pub unsafe fn atomic_cas_u32(ptr: *mut u32, expected: u32, desired: u32) -> u32 {
    match unsafe {
        (*(ptr as *const AtomicU32)).compare_exchange(
            expected,
            desired,
            Ordering::SeqCst,
            Ordering::SeqCst,
        )
    } {
        Ok(v) | Err(v) => v,
    }
}

#[inline(always)]
pub unsafe fn atomic_add_u64(ptr: *mut u64, val: u64) -> u64 {
    unsafe { (*(ptr as *const AtomicU64)).fetch_add(val, Ordering::SeqCst) }
}

// ---------------- Declarative Macros ----------------

/// Declare a GPU compute kernel entry point with compile-time `workgroup_size`.
///
/// Example:
/// ```ignore
/// njvm_gpu::gpu_kernel! {
///     workgroup_size = [64, 1, 1],
///     pub fn saxpy(a: f32, x: *const f32, y: *const f32, out: *mut f32, n: u32) {
///         let i = njvm_gpu::global_invocation_id_x();
///         if i < n {
///             unsafe { *out.add(i as usize) = a * *x.add(i as usize) + *y.add(i as usize); }
///         }
///     }
/// }
/// ```
#[macro_export]
macro_rules! gpu_kernel {
    (
        workgroup_size = [$x:literal, $y:literal, $z:literal],
        $(#[$meta:meta])*
        $vis:vis fn $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) $body:block
    ) => {
        $(#[$meta])*
        #[unsafe(no_mangle)]
        #[unsafe(link_section = concat!(".njvm.gpu.kernel.", stringify!($x), "x", stringify!($y), "x", stringify!($z)))]
        $vis extern "C" fn $name( $($arg : $ty),* ) $body
    };
    (
        workgroup_size = $x:literal,
        $(#[$meta:meta])*
        $vis:vis fn $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) $body:block
    ) => {
        $crate::gpu_kernel! {
            workgroup_size = [$x, 1, 1],
            $(#[$meta])*
            $vis fn $name( $($arg : $ty),* ) $body
        }
    };
}

/// Declare a workgroup-shared memory array.
///
/// Example:
/// ```ignore
/// njvm_gpu::shared_memory! {
///     static SDATA: [f32; 64];
/// }
/// ```
#[macro_export]
macro_rules! shared_memory {
    ($vis:vis static $name:ident : [$ty:ty; $len:expr];) => {
        #[unsafe(link_section = ".njvm.gpu.shared")]
        $vis static $name: $crate::SharedArray<$ty, $len> = $crate::SharedArray::uninit();
    };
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
