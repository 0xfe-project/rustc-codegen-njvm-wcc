use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_njvm_gpu_rt_lib_rs(manifest_dir: &Path) -> PathBuf {
    if let Ok(p) = env::var("NJVM_GPU_RT_SRC") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return pb;
        }
        let candidate = pb.join("src/lib.rs");
        if candidate.is_file() {
            return candidate;
        }
    }

    let cargo = env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let manifest_path = manifest_dir.join("Cargo.toml");
    let out = Command::new(&cargo)
        .args(["metadata", "--format-version", "1", "--offline", "--manifest-path"])
        .arg(&manifest_path)
        .output()
        .expect("cg_njvm build.rs: failed to run cargo metadata");
    assert!(
        out.status.success(),
        "cg_njvm build.rs: cargo metadata failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = String::from_utf8(out.stdout).expect("cargo metadata utf8");

    let marker = r#""manifest_path":""#;
    let mut search = json.as_str();
    while let Some(pos) = search.find(marker) {
        let after = &search[pos + marker.len()..];
        if let Some(end) = after.find('"') {
            let raw_path = &after[..end];
            let unescaped = raw_path.replace(r"\", r"");
            let pb = PathBuf::from(&unescaped);
            if pb.file_name().and_then(|f| f.to_str()) == Some("Cargo.toml")
                && pb
                    .parent()
                    .and_then(|d| d.file_name())
                    .and_then(|n| n.to_str())
                    == Some("njvm")
            {
                if let Some(njvm_repo) = pb.parent().and_then(|d| d.parent()) {
                    let rt_lib = njvm_repo.join("njvm-gpu-rt").join("src").join("lib.rs");
                    if rt_lib.is_file() {
                        return rt_lib;
                    }
                }
            }
            search = &after[end + 1..];
        } else {
            break;
        }
    }
    panic!("cg_njvm build.rs: could not locate njvm-gpu-rt/src/lib.rs from cargo metadata");
}

fn find_profile_dir(out_dir: &Path) -> Option<PathBuf> {
    let mut cur = out_dir;
    while let Some(parent) = cur.parent() {
        if cur.file_name().and_then(|n| n.to_str()) == Some("build") {
            return Some(parent.to_path_buf());
        }
        cur = parent;
    }
    None
}

fn main() {
    println!("cargo:rerun-if-env-changed=NJVM_GPU_RT_SRC");
    println!("cargo:rerun-if-changed=Cargo.toml");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let target = env::var("TARGET").unwrap();
    let rustc = env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());

    let rt_lib_rs = find_njvm_gpu_rt_lib_rs(&manifest_dir);
    let rt_dir = rt_lib_rs.parent().unwrap();
    println!("cargo:rerun-if-changed={}", rt_lib_rs.display());
    for extra in ["vulkan.rs", "metal.rs"] {
        let p = rt_dir.join(extra);
        if p.exists() {
            println!("cargo:rerun-if-changed={}", p.display());
        }
    }

    let is_msvc = target.contains("-msvc");
    let lib_filename = if is_msvc {
        "njvm_gpu_rt.lib"
    } else {
        "libnjvm_gpu_rt.a"
    };
    let out_archive = out_dir.join(lib_filename);

    let mut cmd = Command::new(&rustc);
    cmd.args([
        "--edition=2021",
        "--crate-name",
        "njvm_gpu_rt",
        "--crate-type=staticlib",
        "-C",
        "opt-level=3",
        "-C",
        "panic=abort",
        "--target",
        &target,
    ])
    .arg(&rt_lib_rs)
    .arg("-o")
    .arg(&out_archive);
    cmd.env_remove("CARGO_ENCODED_RUSTFLAGS");
    cmd.env_remove("RUSTFLAGS");

    let status = cmd
        .status()
        .expect("cg_njvm build.rs: failed to invoke rustc for njvm-gpu-rt");
    assert!(
        status.success(),
        "cg_njvm build.rs: failed to build libnjvm_gpu_rt.a from {}",
        rt_lib_rs.display()
    );

    let mut final_path = out_archive.clone();
    if let Some(profile_dir) = find_profile_dir(&out_dir) {
        let sibling = profile_dir.join(lib_filename);
        if fs::copy(&out_archive, &sibling).is_ok() {
            final_path = sibling;
        }
    }

    println!("cargo:rustc-env=CG_NJVM_DEFAULT_GPU_RT={}", final_path.display());
    println!("cargo:rustc-env=CG_NJVM_GPU_RT_SRC={}", rt_lib_rs.display());
    println!("cargo:rustc-env=CG_NJVM_HOST_TARGET={target}");
}
