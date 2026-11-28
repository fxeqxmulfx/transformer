//! Import the original FP32 Kernite kernels and SplitMix64 from immutable Git objects.
use std::{env, fs, path::PathBuf, process::Command};

const REV: &str = "a9a2231893f3dc64683bf6e2d8574960b4739d60";

fn main() {
    println!("cargo:rerun-if-env-changed=GROKKING_SOURCE");
    println!("cargo:rerun-if-changed=build.rs");
    let repo = env::var_os("GROKKING_SOURCE")
        .map(PathBuf::from)
        .or_else(|| {
            env::var_os("HOME").map(|dir| PathBuf::from(dir).join("rust_projects/grokking"))
        })
        .expect("set GROKKING_SOURCE to a checkout of fxeqxmulfx/grokking");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let mut modules = String::new();
    for (name, source) in [
        ("random", "domain/data"),
        ("gemm", "infrastructure/gemm"),
        ("ops", "infrastructure/ops"),
        ("rotate", "infrastructure/rotate"),
    ] {
        let object = format!("{REV}:experiments/rotate90_complex/src/{source}.rs");
        let result = Command::new("git")
            .arg("-C")
            .arg(&repo)
            .args(["show", &object])
            .output()
            .expect("git show");
        assert!(
            result.status.success(),
            "missing {object} in {}: {}",
            repo.display(),
            String::from_utf8_lossy(&result.stderr)
        );
        let path = out.join(format!("{name}.rs"));
        fs::write(&path, result.stdout).unwrap();
        modules.push_str(&format!(
            "#[allow(dead_code)] #[path={path:?}] mod {name};\n"
        ));
    }
    fs::write(out.join("upstream.rs"), modules).unwrap();
}
