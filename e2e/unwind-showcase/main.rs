use std::panic::{self, AssertUnwindSafe};
use std::sync::{Arc, Mutex};
use std::thread;

struct Guard {
    tag: &'static str,
    log: Arc<Mutex<Vec<&'static str>>>,
}

impl Drop for Guard {
    fn drop(&mut self) {
        self.log.lock().unwrap().push(self.tag);
    }
}

#[inline(never)]
fn level2(log: Arc<Mutex<Vec<&'static str>>>, boom: bool, code: i32) -> i32 {
    let _g2 = Guard { tag: "g2", log: log.clone() };
    if boom {
        panic!("boom-at-level2: {}", code);
    }
    100
}

#[inline(never)]
fn level1(log: Arc<Mutex<Vec<&'static str>>>, boom: bool) -> i32 {
    let _g1 = Guard { tag: "g1", log: log.clone() };
    let v = level2(log, boom, 42);
    v + 23
}

fn main() {
    // 1. Normal non-panicking path
    let log0 = Arc::new(Mutex::new(Vec::new()));
    let r0 = panic::catch_unwind(AssertUnwindSafe(|| level1(log0.clone(), false)));
    assert_eq!(r0.unwrap(), 123);
    assert_eq!(*log0.lock().unwrap(), vec!["g2", "g1"]);

    // 2. Panic + Drop LIFO across 2 frames + payload inspection
    let log1 = Arc::new(Mutex::new(Vec::new()));
    let r1 = panic::catch_unwind(AssertUnwindSafe(|| level1(log1.clone(), true)));
    let err1 = r1.expect_err("expected panic");
    let msg1 = err1.downcast_ref::<String>().map(|s| s.as_str()).unwrap_or("");
    assert_eq!(msg1, "boom-at-level2: 42");
    assert_eq!(*log1.lock().unwrap(), vec!["g2", "g1"]);

    // 3. Nested catch_unwind + resume_unwind rethrow
    let log2 = Arc::new(Mutex::new(Vec::new()));
    let r2 = panic::catch_unwind(AssertUnwindSafe(|| {
        let _outer = Guard { tag: "outer", log: log2.clone() };
        let inner = panic::catch_unwind(AssertUnwindSafe(|| {
            let _inner = Guard { tag: "inner", log: log2.clone() };
            panic!("rethrow-me");
        }));
        let payload = inner.expect_err("inner should catch");
        panic::resume_unwind(payload);
    }));
    let err2 = r2.expect_err("outer should catch rethrow");
    assert_eq!(err2.downcast_ref::<&str>().copied(), Some("rethrow-me"));
    assert_eq!(*log2.lock().unwrap(), vec!["inner", "outer"]);

    // 4. Multi-threaded TLS isolation: 4 threads concurrently unwinding
    let handles: Vec<_> = (0..4).map(|tid| {
        thread::spawn(move || {
            let tlog = Arc::new(Mutex::new(Vec::new()));
            let res = panic::catch_unwind(AssertUnwindSafe(|| level1(tlog.clone(), true)));
            assert!(res.is_err());
            assert_eq!(*tlog.lock().unwrap(), vec!["g2", "g1"]);
            tid * 10
        })
    }).collect();
    let total: i32 = handles.into_iter().map(|h| h.join().unwrap()).sum();
    assert_eq!(total, 60);

    println!("UNWIND_SHOWCASE_PASS drops_ok=true nested_rethrow=true threads_sum={}", total);
}
