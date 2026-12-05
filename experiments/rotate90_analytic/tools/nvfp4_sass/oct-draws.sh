#!/usr/bin/env bash
# Eight coordinates per thread: 16 threads per 128-wide row, 32 threads (one
# warp, two rows) per block. Two 16-byte loads and one 4-byte store per thread.
# Device functions come from pow2.ptx, as in quad-draws.sh.
#   oct24   eight hashes, counters i..i+7: the same draws as pow2
#   oct16   four hashes, one per packed byte: the same draws as pair16
#   oct8    two hashes, one per four coordinates: the same draws as quad8
#   oct4    one hash per thread, one nibble per coordinate, all 32 bits used
#   octfree no hash (timing floor, not stochastic rounding)
#   production.cubin   the trainer's native_cover.ptx: cover_pack and cover_pack8
# Run assemble.sh, hash-floor.sh and quad-draws.sh on the same directory first.
set -euo pipefail
out=${1:?supply the directory produced by assemble.sh, hash-floor.sh and quad-draws.sh}
cuda=${CUDA_BIN:-/usr/local/cuda/bin}
compile() {
    "$cuda/ptxas" -arch=sm_120a -v "$out/$1.ptx" -o "$out/$1.cubin" 2> "$out/$1.resources"
    "$cuda/nvdisasm" -c "$out/$1.cubin" > "$out/$1.sass"
}
site='    call.uni (word), coin_word, (i, key);'
for base in reference pow2; do
    [[ $(grep -cxF "$site" "$out/$base.ptx") == 1 ]] || { echo "unexpected hash site in $base.ptx" >&2; exit 1; }
done
for oracle in check_pair16 check_quad8 check_free; do test -s "$out/$oracle.cubin"; done

functions=$(awk -v site="$site" '
    /^\.visible \.entry cover_pack/ { exit }
    $0 == site { print "    mov.u32 word, key;"; next }
    { print }
' "$out/pow2.ptx")
coordinate() { if (($1 == 0)); then echo i; else echo "i$1"; fi; }

emit() {
    local arm=$1 draw=$2 m
    {
        printf '%s\n' "$functions"
        cat <<'EOF'
.visible .entry cover_pack(.param .u64 codes_p, .param .u64 scales_p,
    .param .u64 tensor_p, .param .u64 src_p, .param .u64 maximum_p,
    .param .u32 key_p, .param .u32 policy_p) {
    .reg .u64 base, address;
    .reg .b32 i, i1, i2, i3, i4, i5, i6, i7, oct, block, lane, idx, key, policy, exponent;
    .reg .b32 h0, h1, h2, h3, w0, w1, w2, w3, w4, w5, w6, w7;
    .reg .f32 x0, x1, x2, x3, x4, x5, x6, x7, code0, code1, code2, code3, code4, code5, code6, code7;
    .reg .f32 peak, other, tensor, factor, scale, z, unit, v;
    .reg .b8 pair0, pair1, pair2, pair3;
    .reg .b16 fp8_pair;
    .reg .pred p;
    mov.u32 block, %ctaid.x;
    mov.u32 lane, %tid.x;
    mad.lo.u32 oct, block, 32, lane;
    shl.b32 i, oct, 3;
EOF
        for m in 1 2 3 4 5 6 7; do printf '    add.u32 i%d, i, %d;\n' "$m" "$m"; done
        cat <<'EOF'
    ld.param.u64 base, [src_p];
    mad.wide.u32 address, oct, 32, base;
    ld.global.v4.f32 {x0,x1,x2,x3}, [address];
    ld.global.v4.f32 {x4,x5,x6,x7}, [address+16];
    abs.f32 peak, x0;
EOF
        for m in 1 2 3 4 5 6 7; do printf '    abs.f32 other, x%d;\n    max.f32 peak, peak, other;\n' "$m"; done
        cat <<'EOF'
    // Sixteen coordinates per scale: two lanes.
    shfl.sync.bfly.b32 other, peak, 1, 31, 0xffffffff;
    max.f32 peak, peak, other;
    ld.param.u64 base, [maximum_p];
    ld.global.f32 tensor, [base];
    div.rp.f32 tensor, tensor, 0f45280000; // 2688
    ld.param.u64 base, [tensor_p];
    setp.eq.u32 p, oct, 0;
    @p st.global.f32 [base], tensor;
    mov.f32 factor, 0f00000000;
EOF
        for m in 0 1 2 3 4 5 6 7; do printf '    mov.f32 code%d, 0f00000000;\n' "$m"; done
        cat <<'EOF'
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
        for m in 0 1 2 3 4 5 6 7; do
            printf '    call (code%d), choose_code, (x%d, scale, %s, w%d, policy);\n' "$m" "$m" "$(coordinate "$m")" "$m"
        done
        cat <<'EOF'
pack:
    cvt.rn.satfinite.e2m1x2.f32 pair0, code1, code0;
    cvt.rn.satfinite.e2m1x2.f32 pair1, code3, code2;
    cvt.rn.satfinite.e2m1x2.f32 pair2, code5, code4;
    cvt.rn.satfinite.e2m1x2.f32 pair3, code7, code6;
    ld.param.u64 base, [codes_p];
    mad.wide.u32 address, oct, 4, base;
    st.global.v4.b8 [address], {pair0, pair1, pair2, pair3};
    and.b32 idx, oct, 1;
    setp.eq.u32 p, idx, 0;
    @!p ret;
    cvt.rn.satfinite.e4m3x2.f32 fp8_pair, 0f00000000, factor;
    ld.param.u64 base, [scales_p];
    shr.u32 idx, oct, 1;
    mad.wide.u32 address, idx, 1, base;
    st.global.u8 [address], fp8_pair;
    ret;
}
EOF
    } > "$out/$arm.ptx"
}

draw=''
for m in 0 1 2 3 4 5 6 7; do draw+="    call (w$m), coin_word, ($(coordinate "$m"), key);"$'\n'; done
emit oct24 "${draw%$'\n'}"
draw='    shl.b32 idx, oct, 2;'
for b in 0 1 2 3; do
    ((b == 0)) || draw+=$'\n    add.u32 idx, idx, 1;'
    draw+=$'\n'"    call (h$b), coin_word, (idx, key);"
    draw+=$'\n'"    and.b32 w$((2 * b)), h$b, 0xffff0000;"
    draw+=$'\n'"    shl.b32 w$((2 * b + 1)), h$b, 16;"
done
emit oct16 "$draw"
draw='    shl.b32 idx, oct, 1;'
for g in 0 1; do
    ((g == 0)) || draw+=$'\n    add.u32 idx, idx, 1;'
    draw+=$'\n'"    call (h$g), coin_word, (idx, key);"
    draw+=$'\n'"    and.b32 w$((4 * g)), h$g, 0xff000000;"
    for m in 1 2; do
        draw+=$'\n'"    shl.b32 w$((4 * g + m)), h$g, $((8 * m));"
        draw+=$'\n'"    and.b32 w$((4 * g + m)), w$((4 * g + m)), 0xff000000;"
    done
    draw+=$'\n'"    shl.b32 w$((4 * g + 3)), h$g, 24;"
done
emit oct8 "$draw"
draw=$'    call (h0), coin_word, (oct, key);\n    and.b32 w0, h0, 0xf0000000;'
for m in 1 2 3 4 5 6; do
    draw+=$'\n'"    shl.b32 w$m, h0, $((4 * m));"
    draw+=$'\n'"    and.b32 w$m, w$m, 0xf0000000;"
done
draw+=$'\n    shl.b32 w7, h0, 28;'
emit oct4 "$draw"
draw=''
for m in 0 1 2 3 4 5 6 7; do draw+="    mov.u32 w$m, key;"$'\n'; done
emit octfree "${draw%$'\n'}"

# Oracle in the two-coordinate layout: hash the coordinate index divided by
# eight and take that coordinate's nibble.
awk -v site="$site" '
    $0 == site {
        print "    shr.u32 idx, i, 3;"
        print "    call.uni (word), coin_word, (idx, key);"
        print "    and.b32 shift, i, 7;"
        print "    shl.b32 shift, shift, 2;"
        print "    shl.b32 word, word, shift;"
        print "    and.b32 word, word, 0xf0000000;"
        next
    }
    { print }
' "$out/reference.ptx" > "$out/check_oct4.ptx"
for arm in oct24 oct16 oct8 oct4 octfree check_oct4; do
    compile "$arm"
    printf '%s static non-NOP instruction slots: ' "$arm"
    awk '/^[[:space:]]*\/\*[0-9a-f]+\*\// && !/ NOP ;/ {n++} END {print n}' "$out/$arm.sass"
    grep -o 'Used [0-9]* registers' "$out/$arm.resources"
done

# The trainer's encoders, cover_pack and the 4x8 default cover_pack8, from one
# module for the `production` mode of the timing harness.
"$cuda/ptxas" -arch=sm_120a -v "$(dirname "$0")/../../src/engine/quartet/native_cover.ptx" \
    -o "$out/production.cubin" 2> "$out/production.resources"
"$cuda/nvdisasm" -c "$out/production.cubin" > "$out/production.sass"
awk '/^[[:space:]]*\.text\./ {entry = $1} /^[[:space:]]*\/\*[0-9a-f]+\*\// && !/ NOP ;/ {n[entry]++}
    END {for (e in n) printf "production %s static non-NOP instruction slots: %d\n", e, n[e]}' "$out/production.sass"
grep -o 'Used [0-9]* registers' "$out/production.resources"
