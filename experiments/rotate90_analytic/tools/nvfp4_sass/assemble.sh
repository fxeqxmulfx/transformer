#!/usr/bin/env bash
set -euo pipefail
out=${1:?supply a directory for generated cubins, PTX and SASS}
mkdir -p "$out"
here=$(cd "$(dirname "$0")" && pwd)
cuda=${CUDA_BIN:-/usr/local/cuda/bin}
# The direct edit targets exactly this encoder and machine-code layout.
git -C "$here" show 67507f59a:experiments/rotate90_analytic/src/engine/quartet/native_cover.ptx > "$out/reference.ptx"
sed 's/ld.param.u32 policy, \[policy_arg\];/mov.u32 policy, 0;/' "$out/reference.ptx" > "$out/fixed24.ptx"
# For a normal binary32 power of two, the reciprocal exponent field is 254 - E.
sed 's/div.rn.f32 v, z, unit;/sub.u32 exponent, 0x7f000000, exponent;\n    mov.b32 v, exponent;\n    mul.rn.f32 v, z, v;/' "$out/fixed24.ptx" > "$out/pow2.ptx"
for arm in reference fixed24 pow2; do
    "$cuda/ptxas" -arch=sm_120a -v "$out/$arm.ptx" -o "$out/$arm.cubin" 2> "$out/$arm.resources"
    "$cuda/nvdisasm" -c "$out/$arm.cubin" > "$out/$arm.sass"
done

# At policy zero the conditional branch to four_bits always falls through.
# Substitute one assembler-produced NOP in the copy. Check the entire text
# section, including instruction control words, before using either offset.
section=$(readelf -WS "$out/reference.cubin" 2>/dev/null | awk '$2==".text.cover_pack" && $3=="PROGBITS" {print $5, $6}')
read -r start size <<< "$section"
text_hash=$(dd if="$out/reference.cubin" bs=1 skip="$((16#$start))" count="$((16#$size))" status=none | sha256sum | cut -d' ' -f1)
if [[ $text_hash != b0c79074e51d08f25f5efbbe815db9fa222694aacce79fe56dc8aa8ee55b83a6 ]]; then
    echo "Unsupported CUDA machine-code layout: $text_hash" >&2
    exit 1
fi
cp "$out/reference.cubin" "$out/branch_nop.cubin"
dd if="$out/reference.cubin" of="$out/branch_nop.cubin" bs=1 count=16 \
    skip="$((16#$start + 0x190))" seek="$((16#$start + 0x1690))" conv=notrunc status=none
"$cuda/nvdisasm" -c "$out/branch_nop.cubin" > "$out/branch_nop.sass"
for arm in reference branch_nop fixed24 pow2; do
    printf '%s static non-NOP instruction slots: ' "$arm"
    awk '/^[[:space:]]*\/\*[0-9a-f]+\*\// && !/ NOP ;/ {n++} END {print n}' "$out/$arm.sass"
done
