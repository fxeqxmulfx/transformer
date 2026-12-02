//! Compile the same pinned GPT primitives and scoring code as the real rotary model.
use std::{env, fs, path::PathBuf, process::Command};

const REVISION: &str = "5a37c515639f23037d191b0659a5a0853984328d";

fn replace(source: &str, needle: &str, with: &str) -> String {
    assert_eq!(
        source.matches(needle).count(),
        1,
        "expected one match for {needle}"
    );
    source.replace(needle, with)
}

// Keep the pinned RMS arithmetic and adjoint, with an identity path for each
// disabled projection. The packed parts are Q, K and V, in that order.
fn with_qk_norm_parts(source: &str) -> String {
    let mut source = replace(
        source,
        "    fn norm_forward_sum",
        r#"    fn skip_head_norm(skip: pred, part: u32, norm_parts: u32) {
        let bit: u32;
        shr.u32(bit, norm_parts, part);
        and.b32(bit, bit, 1);
        setp.eq.u32(skip, bit, 0);
    }

    fn norm_forward_sum"#,
    );
    for last_argument in ["head_count", "heads"] {
        let end = "\n    ) {\n        let (block, lane, part, at, col):";
        source = replace(
            &source,
            &format!("        {last_argument}: u32,{end}"),
            &format!("        {last_argument}: u32,\n        norm_parts: u32,{end}"),
        );
    }
    for identity in [
        "\n        if value {\n            mov.f32(s, 1.0);",
        "\n            if value {\n                mov.f32(tangent, g[j]);",
    ] {
        source = replace(
            &source,
            &format!("setp.eq.u32(value, part, 2);{identity}"),
            &format!("skip_head_norm(value, part, norm_parts);{identity}"),
        );
    }
    source
}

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
        (&rotary, "base_ops rotary stable_loss"),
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
    let attention = rotary.join("attention.rs");
    println!("cargo:rerun-if-changed={}", attention.display());
    let source = fs::read_to_string(attention).unwrap();
    let path = out.join("attention.rs");
    fs::write(&path, with_qk_norm_parts(&source)).unwrap();
    modules.push_str(&format!(
        "#[allow(dead_code, clippy::all)] #[path={path:?}] mod attention;\n"
    ));

    // Specialize the pinned causal kernel at its pre-softmax score store.
    // Its masking, precision, and value sum stay identical to the RoPE arm.
    for name in ["ordinary_forward.rs", "ordinary_attention.rs"] {
        println!("cargo:rerun-if-changed={}", rotary.join(name).display());
    }
    let source = fs::read_to_string(rotary.join("ordinary_forward.rs")).unwrap();
    let biased = replace(
        &source,
        "        head_count: u32,",
        "        head_count: u32,\n        relative: *const f32,\n        extent: u32,",
    );
    let biased = replace(
        &biased,
        "        mul.rn.f32(s, s, gain);",
        r#"        mul.rn.f32(s, s, gain);
        let lag: u32;
        sub.u32(lag, t, key);
        let in_range: pred;
        setp.lt.u32(in_range, lag, extent);
        if in_range {
            mad.lo.u32(at, id, extent, lag);
            load(z, relative, at);
            add.rn.f32(s, s, z);
        }"#,
    );
    let path = out.join("ordinary_relative_forward.rs");
    fs::write(&path, biased).unwrap();
    modules.push_str(&format!(
        "#[path={path:?}] mod ordinary_relative_forward;\n"
    ));

    // The masked scores keep the causal kernel's layout. Disallowed scores
    // receive zero probability and the SSMax gain uses the visible count.
    let with_counts = |source: &str, arguments: &str| {
        let source = replace(
            source,
            "pub mod kernels {",
            r#"pub mod kernels {
    fn load_count(value: u32, base: u64, index: u32) {
        let address: u64;
        mad.wide.u32(address, index, 4, base);
        ld.global.u32(value, [address]);
    }"#,
        );
        let source = replace(
            &source,
            "        head_count: u32,",
            &format!("        head_count: u32,\n{arguments}        visible_counts: *const u32,"),
        );
        replace(
            &source,
            "        add.u32(at, t, 1);",
            "        load_count(at, visible_counts, t);",
        )
    };
    let with_softmax = |source: &str, gain: &str| {
        let source = replace(
            source,
            "        head_count: u32,",
            "        head_count: u32,\n        plain_softmax: u32,",
        );
        let line = format!("        mul.rn.f32({gain}, {gain}, 0.6931471805599453 / (D as f32));");
        replace(
            &source,
            &line,
            &format!(
                "{line}\n        let plain: pred;\n        setp.ne.u32(plain, plain_softmax, 0);\n        selp.f32({gain}, 1.0 / (D as f32), {gain}, plain);"
            ),
        )
    };
    // Start the value sum from zero so a masked first row cannot enter
    // the result through the rounding of the ordinary centered sum.
    let uncentered_values = |kernel: &str| {
        replace(
            kernel,
            "                add.u32(at, anchor, col);\n                load(first[j], qkv, at);\n",
            "",
        )
    };
    let masked_forward =
        uncentered_values(&with_counts(&source, "        visibility: *const u32,\n"));
    let masked_forward = replace(
        &masked_forward,
        "        mul.rn.f32(s, s, gain);",
        r#"        mul.rn.f32(s, s, gain);
        let allowed: u32;
        mad.lo.u32(at, t, length, key);
        load_count(allowed, visibility, at);
        let hidden: pred;
        setp.eq.u32(hidden, allowed, 0);
        if hidden {
            mov.f32(s, f32::NEG_INFINITY);
        }"#,
    );
    let backward = fs::read_to_string(rotary.join("ordinary_attention.rs")).unwrap();
    let masked_backward = uncentered_values(&with_counts(&backward, ""));
    for (name, kernel) in [
        ("ordinary_forward", with_softmax(&source, "gain")),
        ("ordinary_attention", with_softmax(&backward, "gain32")),
        (
            "ordinary_masked_forward",
            with_softmax(&masked_forward, "gain"),
        ),
        (
            "ordinary_masked_backward",
            with_softmax(&masked_backward, "gain32"),
        ),
    ] {
        let path = out.join(format!("{name}.rs"));
        fs::write(&path, kernel).unwrap();
        modules.push_str(&format!(
            "#[allow(dead_code)] #[path={path:?}] mod {name};\n"
        ));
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
