#!/usr/bin/env bash
# Remove hash evaluations from the fixed-24 encoder instead of only narrowing the draw.
#   pair16: one 32-bit hash word per packed byte, 16 high bits for the even
#           coordinate and 16 low bits for the odd one.
#   free:   no hash at all. Every coordinate reuses the launch key, so this is
#           not stochastic rounding. It bounds what any draw width could save.
# Each kernel arm starts from pow2.ptx. Its oracle starts from reference.ptx,
# which keeps the original scale division and runtime policy dispatch.
set -euo pipefail
out=${1:?supply the directory produced by assemble.sh}
cuda=${CUDA_BIN:-/usr/local/cuda/bin}
compile() {
    "$cuda/ptxas" -arch=sm_120a -v "$out/$1.ptx" -o "$out/$1.cubin" 2> "$out/$1.resources"
    "$cuda/nvdisasm" -c "$out/$1.cubin" > "$out/$1.sass"
}
site='    call.uni (word), coin_word, (i, key);'
for base in reference pow2; do
    [[ $(grep -cxF "$site" "$out/$base.ptx") == 1 ]] || { echo "unexpected hash site in $base.ptx" >&2; exit 1; }
done

# Kernel: choose_code receives its prepared word in the key slot. Placing the
# 16 bits at the top of the word reuses the existing shift by 8 and 2^-24 scale.
awk -v site="$site" '
    $0 == site { print "    mov.u32 word, key;"; next }
    /\.reg \.b32 i, j, byte_idx/ { print; print "    .reg .b32 word, word0, word1;"; next }
    /call \(code0\), choose_code/ {
        print "    call (word), coin_word, (byte_idx, key);"
        print "    and.b32 word0, word, 0xffff0000;"
        print "    shl.b32 word1, word, 16;"
        sub(/i, key, policy\)/, "i, word0, policy)")
    }
    /call \(code1\), choose_code/ { sub(/j, key, policy\)/, "j, word1, policy)") }
    { print }
' "$out/pow2.ptx" > "$out/pair16.ptx"
# Oracle: each coordinate hashes its byte index and selects its own half.
awk -v site="$site" '
    $0 == site {
        print "    shr.u32 idx, i, 1;"
        print "    call.uni (word), coin_word, (idx, key);"
        print "    and.b32 shift, i, 1;"
        print "    shl.b32 shift, shift, 4;"
        print "    shl.b32 word, word, shift;"
        print "    and.b32 word, word, 0xffff0000;"
        next
    }
    { print }
' "$out/reference.ptx" > "$out/check_pair16.ptx"
for base in pow2:free reference:check_free; do
    awk -v site="$site" '$0 == site { print "    mov.u32 word, key;"; next } { print }' \
        "$out/${base%:*}.ptx" > "$out/${base#*:}.ptx"
done
for arm in pair16 check_pair16 free check_free; do
    compile "$arm"
    printf '%s static non-NOP instruction slots: ' "$arm"
    awk '/^[[:space:]]*\/\*[0-9a-f]+\*\// && !/ NOP ;/ {n++} END {print n}' "$out/$arm.sass"
done
