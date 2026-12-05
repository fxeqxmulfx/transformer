#!/usr/bin/env bash
# Directly change the rank shift and FP32 probability-grid spacing in the fixed-24 SASS.
set -euo pipefail
out=${1:?supply the directory produced by assemble.sh}
cuda=${CUDA_BIN:-/usr/local/cuda/bin}
section=$(readelf -WS "$out/pow2.cubin" 2>/dev/null | awk '$2==".text.cover_pack" && $3=="PROGBITS" {print $5, $6}')
read -r start size <<< "$section"
start=$((16#$start))
hash=$(dd if="$out/pow2.cubin" bs=1 skip="$start" count="$((16#$size))" status=none | sha256sum | cut -d' ' -f1)
[[ $hash == 1270029fe289dbd417af72588e91c9d7a4632084cecd23a4c2222f8751f4c1a8 ]] || { echo "Unsupported fixed24 layout $hash" >&2; exit 1; }
compile() {
    "$cuda/ptxas" -arch=sm_120a -v "$out/$1.ptx" -o "$out/$1.cubin" 2> "$out/$1.resources"
    "$cuda/nvdisasm" -c "$out/$1.cubin" > "$out/$1.sass"
}
for bits in 16 8 4 3 2 1; do
    output="$out/word$bits.cubin"
    cp "$out/pow2.cubin" "$output"
    shift_bits=$((32-bits))
    exponent=$((127-bits))
    # SHF immediate at byte four. FMUL immediate is IEEE binary32 at bytes 4..7.
    printf '%b' "$(printf '\\x%02x' "$shift_bits")" |
        dd of="$output" bs=1 seek="$((start+0x15a0+4))" conv=notrunc status=none
    printf '%b' "$(printf '\\x00\\x00\\x%02x\\x%02x' "$(((exponent&1)<<7))" "$((exponent>>1))")" |
        dd of="$output" bs=1 seek="$((start+0x15c0+4))" conv=notrunc status=none
    "$cuda/nvdisasm" -c "$output" > "$out/word$bits.sass"
    # Independent compiler reference uses the original scale division and policy dispatch.
    scale=$(printf '%08x' "$((exponent << 23))")
    sed -e "s/shr.u32 word, word, 8;/shr.u32 word, word, $shift_bits;/" \
        -e "s/0f33800000/0f$scale/" "$out/reference.ptx" > "$out/check$bits.ptx"
    compile "check$bits"
done
# Grouped ranks use a different counter mapping and may request a second hash.
for entry in eager4:1 three_one:2 shared3:3 two_two:4; do
    arm=${entry%:*}
    sed "s/mov.u32 policy, 0;/mov.u32 policy, ${entry#*:};/" "$out/pow2.ptx" > "$out/$arm.ptx"
    compile "$arm"
done

# Both coordinates in a packed byte belong to the same eight-coordinate
# prefix group and the same 32-coordinate suffix group. Calculate each hash
# once per pair and pass both words through the existing function slots.
for entry in pair4:eager4 pair3:shared3; do
    arm=${entry%:*}
    awk -v suffix="$arm" '
        /call.uni \(word\), coin_word, \(idx, key\)/ { print "    ld.param.u32 word, [key_arg];"; next }
        /call \(word\), coin_word, \(idx, key\)/ { print "    ld.param.u32 word, [policy_arg];"; next }
        /ld.param.u32 policy, \[policy_p\]/ {
            print "    shr.u32 idx, byte_idx, 2;"
            print "    shl.b32 idx, idx, 1;"
            print "    call.uni (prefix_word), coin_word, (idx, key);"
            if (suffix == "pair4") {
                print "    shr.u32 idx, byte_idx, 4;"
                print "    mad.lo.u32 idx, idx, 2, 1;"
                print "    call.uni (suffix_word), coin_word, (idx, key);"
            } else print "    mov.u32 suffix_word, 0;"
            next
        }
        /\.reg .b32 i, j, byte_idx/ { print "    .reg .b32 prefix_word, suffix_word;" }
        /call \(code[01]\), choose_code/ { sub(/key, policy\)/, "prefix_word, suffix_word)") }
        { print }
    ' "$out/${entry#*:}.ptx" > "$out/$arm.ptx"
    compile "$arm"
done
