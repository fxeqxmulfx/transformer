#!/usr/bin/env bash
# Assemble independent conversions and Capri's actual block-scaled MMA kernel.
set -euo pipefail
cd "$(dirname "$0")/.."
ptxas=${PTXAS:-ptxas}
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
target=${1:-sm_120a}
probe() {
    local name=$1 op=$2 stored=$3
    cat > "$dir/check.ptx" <<PTX
.version 9.5
.target $target
.address_size 64
.visible .entry check(.param .u64 address, .param .b32 seed) {
    .reg .u64 p;
    .reg .f32 a,b,c,d;
    .reg .b32 random,pair32;
    .reg .b16 out16;
    .reg .b8 out8;
    ld.param.u64 p,[address];
    ld.param.b32 random,[seed];
    ld.global.v4.f32 {a,b,c,d},[p];
    ld.global.b32 pair32,[p];
    ld.global.b8 out8,[p];
    $op
    $stored
    ret;
}
PTX
    if "$ptxas" -arch="$target" "$dir/check.ptx" -o "$dir/check.cubin" 2>"$dir/diagnostic"; then
        echo "accepted  $name"
    elif rg -q 'not supported on .target|requires .target' "$dir/diagnostic"; then
        echo "rejected  $name ($(head -1 "$dir/diagnostic" | sed 's/.*error *: //'))"
    else
        cat "$dir/diagnostic" >&2
        return 1
    fi
}
"$ptxas" --version | tail -2
echo "Target $target"
for rounding in rn rz; do
    probe "FP32 pair to E2M1x2 ($rounding)" "cvt.$rounding.satfinite.e2m1x2.f32 out8,b,a;" 'st.global.b8 [p],out8;'
done
for input in f16x2 bf16x2; do
    probe "$input to E2M1x2 (rn)" "cvt.rn.satfinite.e2m1x2.$input out8,pair32;" 'st.global.b8 [p],out8;'
done
for output in f16x2 bf16x2; do
    probe "E2M1x2 to $output" "cvt.rn.$output.e2m1x2 pair32,out8;" 'st.global.b32 [p],pair32;'
done
probe 'FP32 pair to E4M3x2 (rn)' 'cvt.rn.satfinite.e4m3x2.f32 out16,b,a;' 'st.global.b16 [p],out16;'
probe 'four FP32 to E2M1x4 (stochastic)' 'cvt.rs.satfinite.e2m1x4.f32 out16,{a,b,c,d},random;' 'st.global.b16 [p],out16;'
if [[ $target == sm_120a ]]; then
    "$ptxas" -arch="$target" src/engine/quartet/native_mma.ptx -o "$dir/mma.cubin"
    echo 'accepted  Capri m16n8k64 block-scaled E2M1 MMA, FP32 accumulation'
fi
