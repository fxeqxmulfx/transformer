//! Keep the measured stock octet layout byte-for-byte around the rank calculation.
//! Specialize full panels separately so they pay no padding-index arithmetic.
use super::*;

pub(super) fn load(cuda: &Cuda, base: &str) -> Result<Module> {
    let entry = base.split_once(".visible .entry cover_pack8(").unwrap().1;
    let (entry, _) = entry.split_once("\n}").unwrap();
    let (before, ranks) = entry
        .split_once("    call (h), coin_word, (oct, key);")
        .unwrap();
    let (_, after) = ranks.split_once("    call (code0), choose_word").unwrap();
    let mut ptx = base.to_owned();
    for (name, padded) in [("wide_full", false), ("wide_tail", true)] {
        ptx.push_str("\n.visible .entry ");
        ptx.push_str(name);
        ptx.push('(');
        if padded {
            ptx.push_str(&before.replace(
                ".param .u32 chunks_p)",
                ".param .u32 chunks_p, .param .u32 period_p, .param .u32 panels_p)",
            ));
            ptx.push_str(
                r#"
    .reg .u32 period, panels, pos, ordinal, offset;
    ld.param.u32 period, [period_p];
    ld.param.u32 panels, [panels_p];
    setp.eq.u32 p, panels, 1;
    @p bra tail_period;
    shr.u32 pos, oct, 4;
    rem.u32 ordinal, pos, panels;
    add.u32 ordinal, ordinal, 1;
    setp.ne.u32 p, ordinal, panels;
    @p mov.u32 period, 128;
tail_period:
    shr.u32 period, period, 3;
    neg.s32 offset, period;
    and.b32 offset, offset, oct;
    and.b32 offset, offset, 15;
    sub.u32 pos, oct, offset;
    call (h), coin_word, (pos, key);
    shl.b32 offset, offset, 28;
"#,
            );
        } else {
            ptx.push_str(before);
            ptx.push_str("    call (h), coin_word, (oct, key);\n");
        }
        for lane in 0..8 {
            ptx.push_str(&format!(
                "    shf.l.wrap.b32 w{lane}, h, h, {};\n",
                4 * lane
            ));
            if padded {
                ptx.push_str(&format!("    add.u32 w{lane}, w{lane}, offset;\n"));
            }
        }
        ptx.push_str("    call (code0), choose_word");
        ptx.push_str(after);
        ptx.push_str("\n}\n");
    }
    Ok(Module::load(cuda, &ptx, &["wide_full", "wide_tail"], &[])?)
}
