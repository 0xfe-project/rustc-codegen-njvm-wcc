#![feature(explicit_tail_calls)]
use std::hint::black_box;

#[inline(never)]
fn sum_become(n: u64, acc: u64) -> u64 {
    if n == 0 {
        acc
    } else {
        become sum_become(n - 1, acc.wrapping_add(n))
    }
}

#[inline(never)]
fn sum_tail(n: u64, acc: u64) -> u64 {
    if n == 0 {
        acc
    } else {
        sum_tail(n - 1, acc.wrapping_add(n))
    }
}

#[inline(never)]
fn gcd_tail(a: u64, b: u64) -> u64 {
    if b == 0 {
        a
    } else {
        gcd_tail(b, a % b)
    }
}

#[inline(never)]
fn bounce_a(n: u64, acc: u64) -> u64 {
    if n == 0 {
        acc
    } else {
        become bounce_b(n - 1, acc.wrapping_add(1))
    }
}

#[inline(never)]
fn bounce_b(n: u64, acc: u64) -> u64 {
    if n == 0 {
        acc
    } else {
        become bounce_a(n - 1, acc.wrapping_add(2))
    }
}

#[inline(never)]
fn indirect_target(x: u64, y: u64) -> u64 {
    x.wrapping_mul(3).wrapping_add(y)
}

#[inline(never)]
fn indirect_tail(x: u64, y: u64) -> u64 {
    let f: fn(u64, u64) -> u64 = black_box(indirect_target);
    become f(x, y)
}

#[inline(never)]
fn check_overflow_ops() {
    // 32-bit signed
    assert_eq!(black_box(i32::MAX).overflowing_add(1), (i32::MIN, true));
    assert_eq!(black_box(i32::MIN).overflowing_sub(1), (i32::MAX, true));
    assert_eq!(black_box(i32::MAX).overflowing_mul(2), (-2, true));
    assert_eq!(black_box(i32::MIN).overflowing_mul(-1), (i32::MIN, true));
    assert_eq!(black_box(12345i32).overflowing_mul(6789), (83810205, false));

    // 32-bit unsigned
    assert_eq!(black_box(u32::MAX).overflowing_add(1), (0, true));
    assert_eq!(black_box(0u32).overflowing_sub(1), (u32::MAX, true));
    assert_eq!(black_box(u32::MAX).overflowing_mul(2), (u32::MAX - 1, true));
    assert_eq!(black_box(70000u32).overflowing_mul(70000), (605032704, true));
    assert_eq!(black_box(1000u32).overflowing_add(2000), (3000, false));

    // 64-bit signed
    assert_eq!(black_box(i64::MAX).overflowing_add(1), (i64::MIN, true));
    assert_eq!(black_box(i64::MIN).overflowing_sub(1), (i64::MAX, true));
    assert_eq!(black_box(i64::MAX).overflowing_mul(2), (-2, true));
    assert_eq!(black_box(i64::MIN).overflowing_mul(-1), (i64::MIN, true));
    assert_eq!(black_box(i64::MAX).overflowing_mul(i64::MAX), (1, true));
    assert_eq!(black_box(123456789i64).overflowing_mul(987654321), (121932631112635269, false));

    // 64-bit unsigned
    assert_eq!(black_box(u64::MAX).overflowing_add(1), (0, true));
    assert_eq!(black_box(0u64).overflowing_sub(1), (u64::MAX, true));
    assert_eq!(black_box(u64::MAX).overflowing_mul(2), (u64::MAX - 1, true));
    assert_eq!(black_box(u64::MAX).overflowing_mul(u64::MAX), (1, true));
    assert_eq!(black_box(123456789u64).overflowing_add(987654321), (1111111110, false));

    // Checked arithmetic branch fusion path
    let mut acc: i64 = 1;
    for i in 1..=1000i64 {
        acc = (acc * 3 + i - (acc >> 2)) & 0x0fff_ffff;
    }
    assert!(acc > 0);
}

fn main() {
    check_overflow_ops();

    // Explicit become tail recursion (2M frames: overflows stack without ReturnCall)
    let d_become = sum_become(black_box(2_000_000), black_box(0));
    assert_eq!(d_become, 2_000_000u64 * 2_000_001 / 2);

    // Mutual become tail recursion (1M frames)
    let d_mutual = bounce_a(black_box(1_000_000), black_box(0));
    assert_eq!(d_mutual, 1_500_000);

    // Indirect become tail call
    let ind = indirect_tail(black_box(10), black_box(7));
    assert_eq!(ind, 37);

    // Regular Rust tail recursion: 2M frames under O1/O2 (verified by NJVM IR tail_call pass)
    let depth = if cfg!(debug_assertions) { 4_000 } else { 2_000_000 };
    let d_tail = sum_tail(black_box(depth), black_box(0));
    assert_eq!(d_tail, depth * (depth + 1) / 2);

    let g = gcd_tail(black_box(1_000_000_007), black_box(618_033_989));
    assert_eq!(g, 1);

    println!("OVERFLOW_TAILCALL_PASS become={} mutual={} tail={} ind={} gcd={}", d_become, d_mutual, d_tail, ind, g);
}
