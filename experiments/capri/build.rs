//! Compile the same pinned GPT primitives and scoring code as the real rotary model.
use std::{env, fs, path::PathBuf, process::Command};

const REVISION: &str = "5a37c515639f23037d191b0659a5a0853984328d";

fn main() {
    let root = PathBuf::from("../../.lake/reproduction/gpt")
        .canonicalize()
        .expect("prepare the pinned GPT checkout in .lake/reproduction/gpt");
    let git = |args: &[&str]| {
        Command::new("git")
            .arg("-C")
            .arg(&root)
            .args(args)
            .output()
            .unwrap()
    };
    let head = git(&["rev-parse", "HEAD"]);
    assert!(head.status.success());
    assert_eq!(String::from_utf8(head.stdout).unwrap().trim(), REVISION);
    assert!(
        git(&["diff", "--quiet", REVISION, "--", "research"])
            .status
            .success()
    );
    println!(
        "cargo:rerun-if-changed={}",
        root.join(".git/HEAD").display()
    );

    let rotary = root.join("research/main_model/rotary_native/src");
    let suite = root.join("research/complex_geometry_suite/native/src");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let mut modules = String::new();
    for (directory, names) in [
        (
            &rotary,
            "attention base_ops ordinary_attention ordinary_forward rotary stable_loss",
        ),
        (&suite, "blake data gemm metrics pcg random"),
    ] {
        for name in names.split_whitespace() {
            let path = directory.join(format!("{name}.rs"));
            println!("cargo:rerun-if-changed={}", path.display());
            modules.push_str(&format!(
                "#[allow(dead_code, clippy::all)] #[path={path:?}] mod {name};\n"
            ));
        }
    }
    let forward = fs::read_to_string(rotary.join("main.rs")).unwrap();
    let (_, tail) = forward
        .split_once("#[cfg(test)]\nmod loss_precision {")
        .expect("missing pinned loss oracle");
    let (body, _) = tail
        .split_once("\n}\n")
        .expect("unterminated pinned loss oracle");
    modules.push_str(&format!("#[cfg(test)] mod loss_precision {{{body}\n}}\n"));
    fs::write(out.join("upstream.rs"), modules).unwrap();
}
