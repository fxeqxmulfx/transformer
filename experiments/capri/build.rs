//! Compile the same pinned GPT primitives and scoring code as the real rotary model.
use std::{env, fs, path::PathBuf, process::Command};

#[path = "build_cases.rs"]
mod cases;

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
fn with_projection_norm_parts(source: &str) -> String {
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

fn score_norm_forward(source: &str) -> String {
    let source = replace(
        source,
        "        prob: *mut f32,",
        "        prob: *mut f32,\n        normalized_scores: *mut f32,\n        score_inverse: *mut f32,\n        score_order: u32,\n        scales: *const f32,\n        logit_gain: f32,",
    );
    let source = replace(
        &source,
        "        label(scores);",
        r#"        let (energy, inverse, scale, lowest): (f32, f32, f32, f32);
        let (pre, both): (pred, pred);
        setp.ne.u32(pre, score_order, 0);
        setp.eq.u32(both, score_order, 2);
        mov.f32(energy, 0.0);
        mov.f32(scale, 1.0);
        mov.f32(lowest, f32::INFINITY);
        if pre {
            load(scale, scales, h);
            mul.rn.f32(scale, scale, logit_gain);
            mul.rn.f32(scale, scale, gain);
            mul.rn.f32(scale, scale, D as f32);
            sqrt.rn.f32(gain, D as f32);
            div.rn.f32(gain, 1.0, gain);
        }
        label(scores);"#,
    );
    let source = replace(
        &source,
        "        max.f32(max, max, s);",
        r#"        max.f32(max, max, s);
        if pre {
            min.f32(lowest, lowest, s);
        }
        fma.rn.f32(energy, s, s, energy);"#,
    );
    let source = replace(
        &source,
        "        mov.f32(total, 0.0);",
        r#"        add.u32(at, t, 1);
        cvt.rn.f32.u32(v, at);
        div.rn.f32(energy, energy, v);
        add.rn.f32(energy, energy, 0.00001);
        rsqrt.approx.f32(inverse, energy);
        if pre {
            let negative: pred;
            setp.lt.f32(negative, scale, 0.0);
            selp.f32(max, lowest, max, negative);
        }
        mul.rn.f32(max, max, inverse);
        if pre {
            mul.rn.f32(max, max, scale);
        }
        if lead {
            store(score_inverse, id, inverse);
        }
        let post_inverse: f32;
        mov.f32(post_inverse, 1.0);
        let skip_post: pred;
        not.pred(skip_post, both);
        if skip_post {
            bra(post_done);
        }
        // RMSNorm again on the scaled, normalized visible scores.
        mov.f32(energy, 0.0);
        mov.u32(key, 0);
        label(post_energy);
        add.u32(at, scorebase, key);
        load(p, prob, at);
        mul.rn.f32(p, p, inverse);
        mul.rn.f32(p, p, scale);
        fma.rn.f32(energy, p, p, energy);
        add.u32(key, key, 1);
        setp.le.u32(more, key, t);
        if more {
            bra(post_energy);
        }
        div.rn.f32(energy, energy, v);
        add.rn.f32(energy, energy, 0.00001);
        rsqrt.approx.f32(post_inverse, energy);
        mul.rn.f32(max, max, post_inverse);
        if lead {
            add.u32(at, head_count, id);
            store(score_inverse, at, post_inverse);
        }
        label(post_done);
        mov.f32(total, 0.0);"#,
    );
    let source = replace(
        &source,
        "        label(normalizer);\n        add.u32(at, scorebase, key);\n        load(p, prob, at);",
        r#"        label(normalizer);
        add.u32(at, scorebase, key);
        load(p, prob, at);
        mul.rn.f32(p, p, inverse);
        if pre {
            mul.rn.f32(p, p, scale);
        }
        if both {
            mul.rn.f32(p, p, post_inverse);
        }"#,
    );
    replace(
        &source,
        "        label(mix);\n        add.u32(at, scorebase, key);\n        load(p, prob, at);",
        r#"        label(mix);
        add.u32(at, scorebase, key);
        load(p, prob, at);
        mul.rn.f32(p, p, inverse);
        if lead {
            store(normalized_scores, at, p);
        }
        if pre {
            mul.rn.f32(p, p, scale);
        }
        if both {
            mul.rn.f32(p, p, post_inverse);
        }"#,
    )
}

fn score_norm_backward(source: &str) -> String {
    let source = replace(
        source,
        "        ds: *mut f32,",
        "        ds: *mut f32,\n        normalized_scores: *const f32,\n        score_inverse: *const f32,\n        score_order: u32,\n        scales: *const f32,\n        scale_gradient: *mut f32,\n        logit_gain: f32,",
    );
    // After the softmax adjoint, RMSNorm's adjoint subtracts the mean
    // projection onto the normalized scores and multiplies by inverse RMS.
    let source = replace(
        &source,
        "        // Two passes avoid rounding the intermediate dP dot products to FP32.\n        for pass in 0..2 {",
        r#"        let (projection, norm_score, inverse, visible, scale_factor): (f32, f32, f32, f32, f32);
        let (pre, both): (pred, pred);
        setp.ne.u32(pre, score_order, 0);
        setp.eq.u32(both, score_order, 2);
        mov.f32(scale_factor, 0.0);
        if pre {
            mul.rn.f32(scale_factor, gain, D as f32);
            mul.rn.f32(scale_factor, scale_factor, logit_gain);
            let learned: f32;
            load(learned, scales, h);
            mul.rn.f32(gain, learned, scale_factor);
            sqrt.rn.f32(learned, D as f32);
            div.rn.f32(gain, gain, learned);
        }
        let (scaled_unit, post_inverse, radial): (f32, f32, f32);
        mov.f32(scaled_unit, 0.0);
        mov.f32(post_inverse, 1.0);
        mov.f32(radial, 1.0);
        if both {
            // If n is the first normalized row, the second norm outputs scaled_unit * n.
            // Its scale derivative along n is epsilon * post_inverse^3, including at scale zero.
            add.u32(at, head_count, id);
            load(post_inverse, score_inverse, at);
            load(scaled_unit, scales, h);
            mul.rn.f32(scaled_unit, scaled_unit, scale_factor);
            mul.rn.f32(scaled_unit, scaled_unit, post_inverse);
            mul.rn.f32(radial, 0.00001, post_inverse);
            mul.rn.f32(radial, radial, post_inverse);
            mul.rn.f32(radial, radial, post_inverse);
        }
        mov.f32(projection, 0.0);
        load(inverse, score_inverse, id);
        add.u32(at, t, 1);
        cvt.rn.f32.u32(visible, at);
        for pass in 0..3 {"#,
    );
    let source = replace(
        &source,
        "                mul.rn.f32(dsval, s, gain);",
        r#"                load(norm_score, normalized_scores, at);
                if pass == 1 {
                    fma.rn.f32(projection, s, norm_score, projection);
                } else {
                div.rn.f32(z, projection, visible);
                mul.rn.f32(z, z, norm_score);
                if both {
                    // Apply the outer RMS adjoint, then its projection along n for the inner adjoint.
                    let post_component: f32;
                    mul.rn.f32(post_component, z, scaled_unit);
                    mul.rn.f32(post_component, post_component, scaled_unit);
                    sub.rn.f32(s, s, post_component);
                    mul.rn.f32(s, s, post_inverse);
                    mul.rn.f32(z, z, radial);
                }
                sub.rn.f32(s, s, z);
                mul.rn.f32(s, s, inverse);
                mul.rn.f32(dsval, s, gain);"#,
    );
    let source = replace(
        &source,
        "            }\n            add.u32(key, key, 1);",
        "                }\n            }\n            add.u32(key, key, 1);",
    );
    replace(
        &source,
        "                store(dq, at, dquery[j]);\n            }\n        }",
        r#"                store(dq, at, dquery[j]);
            }
        }
        let lead: pred;
        setp.eq.u32(lead, lane, 0);
        and.pred(lead, lead, pre);
        mul.rn.f32(z, projection, scale_factor);
        if both {
            mul.rn.f32(z, z, radial);
        }
        if lead {
            store(scale_gradient, id, z);
        }"#,
    )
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
    let projection_norms = with_projection_norm_parts(&source);
    fs::write(&path, &projection_norms).unwrap();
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
    let forward_with_gain = with_softmax(&source, "gain");
    let backward_with_gain = with_softmax(&backward, "gain32");
    let masked_backward = uncentered_values(&with_counts(&backward, ""));
    for (name, kernel) in [
        (
            "ordinary_score_forward",
            score_norm_forward(&forward_with_gain),
        ),
        (
            "ordinary_score_backward",
            score_norm_backward(&backward_with_gain),
        ),
        ("ordinary_forward", forward_with_gain.clone()),
        ("ordinary_attention", backward_with_gain.clone()),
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
    let local = |name: &str| {
        let path = PathBuf::from("src/engine").join(name);
        println!("cargo:rerun-if-changed={}", path.display());
        fs::read_to_string(path).unwrap()
    };
    println!("cargo:rerun-if-changed=build_cases.rs");
    let pinned = |path: PathBuf| fs::read_to_string(path).unwrap();
    let batched = [
        ("gemm", pinned(suite.join("gemm.rs"))),
        ("base_ops", pinned(rotary.join("base_ops.rs"))),
        ("rotary", pinned(rotary.join("rotary.rs"))),
        ("stable_loss", pinned(rotary.join("stable_loss.rs"))),
        ("attention", projection_norms),
        ("ordinary_forward", forward_with_gain.clone()),
        ("ordinary_attention", backward_with_gain.clone()),
        (
            "ordinary_score_forward",
            score_norm_forward(&forward_with_gain),
        ),
        (
            "ordinary_score_backward",
            score_norm_backward(&backward_with_gain),
        ),
        ("kernels", local("kernels.rs")),
        ("ssmax", local("ssmax.rs")),
        ("weight_gemm", local("weight_gemm.rs")),
    ];
    modules.push_str("/// Case-batched copies of the kernels the division grid launches.\n#[allow(dead_code, clippy::all)] mod batched {\n");
    for (name, source) in batched {
        let path = out.join(format!("batched_{name}.rs"));
        fs::write(&path, cases::batched(&source, cases::specs(name))).unwrap();
        modules.push_str(&format!("    #[path={path:?}] pub mod {name};\n"));
    }
    modules.push_str("}\n");
    fs::write(out.join("upstream.rs"), modules).unwrap();
}
