use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

static COUNTER: AtomicU64 = AtomicU64::new(10);

struct Point {
    x: i64,
    y: i64,
}

enum Shape {
    Circle(f64),
    Rect(Point, Point),
}

trait Describe {
    fn describe(&self) -> String;
}

impl Describe for Shape {
    fn describe(&self) -> String {
        match self {
            Shape::Circle(r) => format!("circle(r={:.1})", r),
            Shape::Rect(a, b) => format!("rect({}x{})", (b.x - a.x).abs(), (b.y - a.y).abs()),
        }
    }
}

fn dyn_describe(d: &dyn Describe) -> String {
    d.describe()
}

fn main() {
    let mut v: Vec<i64> = (1..=10).map(|x| x * x).collect();
    v.push(999);
    let sum: i64 = v.iter().sum();

    let mut map: HashMap<String, i64> = HashMap::new();
    map.insert("alpha".to_string(), 42);
    map.insert("beta".to_string(), 100);
    map.insert("gamma".to_string(), sum);

    let s1 = Shape::Circle(3.5);
    let s2 = Shape::Rect(Point { x: 1, y: 2 }, Point { x: 6, y: 10 });
    let d1 = dyn_describe(&s1);
    let d2 = dyn_describe(&s2);

    let prev = COUNTER.fetch_add(5, Ordering::SeqCst);
    let now = COUNTER.load(Ordering::SeqCst);
    let big: u128 = (1u128 << 70) + 12345;
    let big_lo = (big & 0xffff) as u64;

    println!(
        "STD_SHOWCASE_PASS sum={} alpha={} gamma={} s1={} s2={} atomic={}->{} big_lo={}",
        sum, map["alpha"], map["gamma"], d1, d2, prev, now, big_lo
    );
    assert_eq!(sum, 1384);
    assert_eq!(map["alpha"], 42);
    assert_eq!(map["gamma"], 1384);
    assert_eq!(prev, 10);
    assert_eq!(now, 15);
    assert_eq!(big_lo, 12345);
}
