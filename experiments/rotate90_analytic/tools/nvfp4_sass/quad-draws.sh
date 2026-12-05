#!/usr/bin/env bash
# Four coordinates per thread: 32 threads per 128-wide row, one 16-byte load
# and one 2-byte store each. The device functions come from pow2.ptx; the
# hash call inside choose_code is replaced, so each word arrives in the key slot
# with its k-bit rank in the top bits (shift by 8, scale by 2^-24 gives r/2^k).
#   quad24   four hashes, counters i..i+3: the same draws as pow2
#   quad16   two hashes, one per packed byte: the same draws as pair16
#   quad8    one hash per thread, one byte per coordinate from the top
#   quad4    one hash per thread, one nibble per coordinate, 16 bits unused
#   quadfree no hash (timing floor, not stochastic rounding)
# Run assemble.sh and hash-floor.sh on the same directory first.
set -euo pipefail
out=${1:?supply the directory produced by assemble.sh and hash-floor.sh}
cuda=${CUDA_BIN:-/usr/local/cuda/bin}
compile() {
    "$cuda/ptxas" -arch=sm_120a -v "$out/$1.ptx" -o "$out/$1.cubin" 2> "$out/$1.resources"
    "$cuda/nvdisasm" -c "$out/$1.cubin" > "$out/$1.sass"
}
site='    call.uni (word), coin_word, (i, key);'
for base in reference pow2; do
    [[ $(grep -cxF "$site" "$out/$base.ptx") == 1 ]] || { echo "unexpected hash site in $base.ptx" >&2; exit 1; }
done
for oracle in check_pair16 check_free; do test -s "$out/$oracle.cubin"; done

functions=$(awk -v site="$site" '
    /^\.visible \.entry cover_pack/ { exit }
    $0 == site { print "    mov.u32 word, key;"; next }
    { print }
' "$out/pow2.ptx")

emit() {
    local arm=$1 draw=$2
    {
        printf '%s\n' "$functions"
        cat <<'EOF'
.visible .entry cover_pack(.param .u64 codes_p, .param .u64 scales_p,
    .param .u64 tensor_p, .param .u64 src_p, .param .u64 maximum_p,
    .param .u32 key_p, .param .u32 policy_p) {
    .reg .u64 base, address;
    .reg .b32 i, i1, i2, i3, quad, block, lane, idx, key, policy, exponent, h0, h1, w0, w1, w2, w3;
    .reg .f32 x0, x1, x2, x3, code0, code1, code2, code3, peak, other, tensor, factor, scale, z, unit, v;
    .reg .b8 pair0, pair1;
    .reg .b16 fp8_pair;
    .reg .pred p;
    mov.u32 block, %ctaid.x;
    mov.u32 lane, %tid.x;
    mad.lo.u32 quad, block, 32, lane;
    shl.b32 i, quad, 2;
    add.u32 i1, i, 1;
    add.u32 i2, i, 2;
    add.u32 i3, i, 3;
    ld.param.u64 base, [src_p];
    mad.wide.u32 address, quad, 16, base;
    ld.global.v4.f32 {x0,x1,x2,x3}, [address];
    abs.f32 peak, x0;
    abs.f32 other, x1;
    max.f32 peak, peak, other;
    abs.f32 other, x2;
    max.f32 peak, peak, other;
    abs.f32 other, x3;
    max.f32 peak, peak, other;
    // Sixteen coordinates per scale: four lanes.
    shfl.sync.bfly.b32 other, peak, 1, 31, 0xffffffff;
    max.f32 peak, peak, other;
    shfl.sync.bfly.b32 other, peak, 2, 31, 0xffffffff;
    max.f32 peak, peak, other;
    ld.param.u64 base, [maximum_p];
    ld.global.f32 tensor, [base];
    div.rp.f32 tensor, tensor, 0f45280000; // 2688
    ld.param.u64 base, [tensor_p];
    setp.eq.u32 p, quad, 0;
    @p st.global.f32 [base], tensor;
    mov.f32 factor, 0f00000000;
    mov.f32 code0, 0f00000000;
    mov.f32 code1, 0f00000000;
    mov.f32 code2, 0f00000000;
    mov.f32 code3, 0f00000000;
    setp.eq.f32 p, peak, 0f00000000;
    @p bra pack;
    div.rp.f32 z, peak, tensor;
    div.rp.f32 z, z, 0f40c00000;
    min.f32 z, z, 0f43e00000;
    mov.b32 exponent, z;
    shr.u32 exponent, exponent, 23;
    max.u32 exponent, exponent, 121;
    sub.u32 exponent, exponent, 3;
    shl.b32 exponent, exponent, 23;
    mov.b32 unit, exponent;
    sub.u32 exponent, 0x7f000000, exponent;
    mov.b32 v, exponent;
    mul.rn.f32 v, z, v;
    cvt.rpi.f32.f32 v, v;
    mul.rn.f32 factor, v, unit;
    mul.rp.f32 scale, factor, tensor;
    ld.param.u32 key, [key_p];
    ld.param.u32 policy, [policy_p];
EOF
        printf '%s\n' "$draw"
        cat <<'EOF'
    call (code0), choose_code, (x0, scale, i, w0, policy);
    call (code1), choose_code, (x1, scale, i1, w1, policy);
    call (code2), choose_code, (x2, scale, i2, w2, policy);
    call (code3), choose_code, (x3, scale, i3, w3, policy);
pack:
    cvt.rn.satfinite.e2m1x2.f32 pair0, code1, code0;
    cvt.rn.satfinite.e2m1x2.f32 pair1, code3, code2;
    ld.param.u64 base, [codes_p];
    mad.wide.u32 address, quad, 2, base;
    st.global.v2.b8 [address], {pair0, pair1};
    and.b32 idx, quad, 3;
    setp.eq.u32 p, idx, 0;
    @!p ret;
    cvt.rn.satfinite.e4m3x2.f32 fp8_pair, 0f00000000, factor;
    ld.param.u64 base, [scales_p];
    shr.u32 idx, quad, 2;
    mad.wide.u32 address, idx, 1, base;
    st.global.u8 [address], fp8_pair;
    ret;
}
EOF
    } > "$out/$arm.ptx"
}

emit quad24 '    call (w0), coin_word, (i, key);
    call (w1), coin_word, (i1, key);
    call (w2), coin_word, (i2, key);
    call (w3), coin_word, (i3, key);'
emit quad16 '    shl.b32 idx, quad, 1;
    call (h0), coin_word, (idx, key);
    add.u32 idx, idx, 1;
    call (h1), coin_word, (idx, key);
    and.b32 w0, h0, 0xffff0000;
    shl.b32 w1, h0, 16;
    and.b32 w2, h1, 0xffff0000;
    shl.b32 w3, h1, 16;'
emit quad8 '    call (h0), coin_word, (quad, key);
    and.b32 w0, h0, 0xff000000;
    shl.b32 w1, h0, 8;
    and.b32 w1, w1, 0xff000000;
    shl.b32 w2, h0, 16;
    and.b32 w2, w2, 0xff000000;
    shl.b32 w3, h0, 24;'
emit quad4 '    call (h0), coin_word, (quad, key);
    and.b32 w0, h0, 0xf0000000;
    shl.b32 w1, h0, 4;
    and.b32 w1, w1, 0xf0000000;
    shl.b32 w2, h0, 8;
    and.b32 w2, w2, 0xf0000000;
    shl.b32 w3, h0, 12;
    and.b32 w3, w3, 0xf0000000;'
emit quadfree '    mov.u32 w0, key;
    mov.u32 w1, key;
    mov.u32 w2, key;
    mov.u32 w3, key;'

# Oracles keep the two-coordinate layout and draw inside the per-coordinate
# function: hash the coordinate index divided by four and take its k bits.
for entry in 8:0xff000000 4:0xf0000000; do
    bits=${entry%:*}
    awk -v site="$site" -v bits="$bits" -v mask="${entry#*:}" '
        $0 == site {
            print "    shr.u32 idx, i, 2;"
            print "    call.uni (word), coin_word, (idx, key);"
            print "    and.b32 shift, i, 3;"
            print "    mul.lo.u32 shift, shift, " bits ";"
            print "    shl.b32 word, word, shift;"
            print "    and.b32 word, word, " mask ";"
            next
        }
        { print }
    ' "$out/reference.ptx" > "$out/check_quad$bits.ptx"
done
for arm in quad24 quad16 quad8 quad4 quadfree check_quad8 check_quad4; do
    compile "$arm"
    printf '%s static non-NOP instruction slots: ' "$arm"
    awk '/^[[:space:]]*\/\*[0-9a-f]+\*\// && !/ NOP ;/ {n++} END {print n}' "$out/$arm.sass"
done
