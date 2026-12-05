//! Case-batched copies of kernel modules: the same kernels, each block of case `ctaid.y` working on
//! that case's memory, so that one launch does the work of many cases with the bits of each.
//!
//! A case's memory is an arena of `case_stride` bytes, and the arenas of the cases lie one after
//! another; each pointer a launch gives is case 0's, and a block of case `c` adds `c * case_stride`
//! to all of them. The word at `case_flags` (in the case's arena) says what the case needs: a block
//! returns at once unless the word has every bit of `case_need`. A pointer listed as a choice takes
//! two pointers and a bit, and a case reads the second where its word has the bit. A scalar listed
//! as the case's own is read from the case's arena. Nothing else of a kernel changes.

/// What a kernel of a module reads per case: its pointers chosen per case, and its own scalars.
pub struct Spec {
    pub kernel: &'static str,
    pub choices: &'static [&'static str],
    pub scalars: &'static [&'static str],
}

/// The `#[kernite_macros::kernels]` module of `source`, renamed `kernels`, with every kernel
/// batched as the module docs say.
pub fn batched(source: &str, specs: &[Spec]) -> String {
    let start = source
        .find("#[kernite_macros::kernels]")
        .expect("a kernels module");
    let open = start + source[start..].find('{').expect("the module's brace");
    let close = matching(source, open, '{', '}');
    let header = &source[start..open];
    let name = header.split_whitespace().last().expect("the module's name");
    let header = header.replacen(&format!("mod {name}"), "mod kernels", 1);
    let header = header.replacen("pub(super) mod", "pub mod", 1);
    let mut body = source[open..=close].to_string();
    let mut seen = Vec::new();
    let mut at = 0;
    while let Some(found) = body[at..].find("extern \"ptx-kernel\" fn ") {
        let name_at = at + found + "extern \"ptx-kernel\" fn ".len();
        let name_end = name_at
            + body[name_at..]
                .find(|c: char| !(c.is_alphanumeric() || c == '_'))
                .unwrap();
        let kernel = body[name_at..name_end].to_string();
        let open = name_at + body[name_at..].find('(').unwrap();
        let close = matching(&body, open, '(', ')');
        let brace = close + body[close..].find('{').unwrap();
        let spec = specs.iter().find(|spec| spec.kernel == kernel);
        let (params, prologue) = transform(&body[open + 1..close], spec, &kernel);
        let rebuilt = format!("({params}) {{{prologue}");
        body.replace_range(open..=brace, &rebuilt);
        at = open + rebuilt.len();
        seen.push(kernel);
    }
    for spec in specs {
        assert!(
            seen.iter().any(|kernel| kernel == spec.kernel),
            "no kernel {} to batch",
            spec.kernel
        );
    }
    format!("{header}{body}\n")
}

/// The index of the bracket that closes the one at `open`.
fn matching(source: &str, open: usize, left: char, right: char) -> usize {
    let mut depth = 0;
    for (i, c) in source[open..].char_indices() {
        if c == left {
            depth += 1;
        } else if c == right {
            depth -= 1;
            if depth == 0 {
                return open + i;
            }
        }
    }
    panic!("unbalanced {left}{right}");
}

/// The batched parameters of a kernel whose parameters are `params`, and its prologue.
fn transform(params: &str, spec: Option<&Spec>, kernel: &str) -> (String, String) {
    let choices = spec.map_or(&[][..], |spec| spec.choices);
    let scalars = spec.map_or(&[][..], |spec| spec.scalars);
    let mut out = String::new();
    let mut prologue = String::from(
        r#"
        let (case_id, case_word, case_bits): (u32, u32, u32);
        let case_address: u64;
        let case_off: pred;
        mov.u32(case_id, ctaid.y);
        mad.wide.u32(case_address, case_id, case_stride, case_flags);
        ld.global.u32(case_word, [case_address]);
        and.b32(case_bits, case_word, case_need);
        setp.ne.u32(case_off, case_bits, case_need);
        if case_off {
            ret();
        }"#,
    );
    let mut used = Vec::new();
    for param in params.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let (name, ty) = param.split_once(':').expect("a typed parameter");
        let (name, ty) = (name.trim(), ty.trim());
        if ty.starts_with('*') {
            if choices.contains(&name) {
                out.push_str(&format!(
                    "\n        {name}_first: {ty},\n        {name}_second: {ty},\n        {name}_bit: u32,"
                ));
                prologue.push_str(&format!(
                    r#"
        let {name}: u64;
        let {name}_pick: u32;
        let {name}_alternative: pred;
        and.b32({name}_pick, case_word, {name}_bit);
        setp.ne.u32({name}_alternative, {name}_pick, 0);
        selp.b64({name}, {name}_second, {name}_first, {name}_alternative);
        mad.wide.u32({name}, case_id, case_stride, {name});"#
                ));
                used.push(name);
            } else {
                out.push_str(&format!("\n        {name}_first: {ty},"));
                prologue.push_str(&format!(
                    "\n        let {name}: u64;\n        mad.wide.u32({name}, case_id, case_stride, {name}_first);"
                ));
            }
        } else if scalars.contains(&name) {
            out.push_str(&format!("\n        {name}_of_case: *const {ty},"));
            prologue.push_str(&format!(
                "\n        let {name}: {ty};\n        mad.wide.u32(case_address, case_id, case_stride, {name}_of_case);\n        ld.global.{ty}({name}, [case_address]);"
            ));
            used.push(name);
        } else {
            out.push_str(&format!("\n        {name}: {ty},"));
        }
    }
    for name in choices.iter().chain(scalars) {
        assert!(used.contains(name), "{kernel} has no parameter {name}");
    }
    out.push_str("\n        case_stride: u32,\n        case_flags: *const u32,\n        case_need: u32,\n    ");
    (out, prologue)
}

/// The choices and own scalars of the kernels of module `name` that the division grid needs.
pub fn specs(name: &str) -> &'static [Spec] {
    macro_rules! spec {
        ($kernel:literal, $choices:expr, $scalars:expr) => {
            Spec {
                kernel: $kernel,
                choices: $choices,
                scalars: $scalars,
            }
        };
    }
    match name {
        "gemm" => &[spec!("sgemm", &["c", "a"], &[])],
        "weight_gemm" => &[spec!("sgemm_tn", &["x", "b"], &[])],
        "base_ops" => &[spec!("add", &["b"], &[])],
        "kernels" => &[
            spec!("rms", &["out"], &[]),
            spec!("residual", &["out", "x"], &["gain"]),
            spec!("qkv_inputs", &[], &["parts"]),
        ],
        "attention" => &[
            spec!("norm", &[], &["norm_parts"]),
            spec!("norm_backward", &[], &["norm_parts"]),
            spec!("rotate", &["out", "x"], &[]),
            spec!("key_backward", &["qkv"], &[]),
        ],
        "ordinary_score_forward" => &[spec!("forward", &["qkv"], &["score_order"])],
        "ordinary_attention" => &[spec!("query_backward", &["dy"], &[])],
        "ordinary_score_backward" => &[spec!("query_backward", &["dy", "qkv"], &["score_order"])],
        _ => &[],
    }
}
