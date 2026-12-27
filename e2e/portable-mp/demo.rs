#![no_std]
#![no_main]

use core::panic::PanicInfo;

unsafe extern "C" {
    fn printf(fmt: *const u8, ...) -> i32;
}

#[panic_handler]
fn panic(_: &PanicInfo) -> ! {
    loop {}
}

fn fib(n: i32) -> i32 {
    if n <= 1 { n } else { fib(n - 1) + fib(n - 2) }
}

fn sum_squares(n: i64) -> i64 {
    let mut i: i64 = 1;
    let mut acc: i64 = 0;
    while i <= n {
        acc = acc + i * i;
        i = i + 1;
    }
    acc
}

fn blend(a: f64, b: f64) -> f64 {
    a * 2.5 + b * 1.25
}

#[unsafe(no_mangle)]
pub extern "C" fn main() -> i32 {
    let f = fib(20);
    let s = sum_squares(100);
    let v = blend(10.0, 8.0);
    unsafe {
        printf(
            b"RUST_CG_NJVM_PORTABLE_OK fib20=%d sumsq100=%lld blend=%.1f\n\0".as_ptr(),
            f,
            s,
            v,
        );
    }
    if f == 6765 && s == 338350 && v == 35.0 { 0 } else { 1 }
}
