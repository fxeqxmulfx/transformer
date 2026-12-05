#!/usr/bin/env bash
# Replay the disassembled cubins in one otherwise identical native trainer.
set -euo pipefail
out=$(realpath "${1:?supply the directory produced by assemble.sh}")
here=$(cd "$(dirname "$0")" && pwd)
project=$(cd "$here/../.." && pwd)
seeds=8
first=65000
scopes=(mixed all)
case ${2:-full} in
    full) arms=(reference branch_nop fixed24 pow2); train_dir=train ;;
    short) arms=(pow2 word16 word8 word4 word3 word2 word1 eager4 three_one two_two shared3); train_dir=train-short ;;
    pairs) arms=(eager4 pair4 shared3 pair3); train_dir=train-pairs; seeds=4 ;;
    confirm) arms=(pow2 word8); train_dir=train-confirm; seeds=24; first=65008; scopes=(all) ;;
    *) echo 'select full, short, pairs or confirm' >&2; exit 2 ;;
esac
for arm in "${arms[@]}"; do test -s "$out/$arm.cubin"; done
stage="$out/build"
mkdir -p "$stage"
if [[ ! -f $stage/kernite-cuda/.capri-cubin-loader ]]; then
    src=$(cargo metadata --manifest-path "$project/Cargo.toml" --locked --offline --format-version 1 |
        jq -er '.packages[] | select(.name == "kernite-cuda" and .version == "0.8.1") | .manifest_path')
    mkdir -p "$stage/kernite-cuda"
    cp -r "$(dirname "$src")/." "$stage/kernite-cuda/"
    patch --forward -d "$stage/kernite-cuda" -p1 < "$here/load-cover-cubin.patch"
    touch "$stage/kernite-cuda/.capri-cubin-loader"
fi
# This checkout is an ignored build input. The installed crate and trainer stay untouched.
if [[ ! -f $stage/.trainer-67507f59a ]]; then
    git -C "$project/../.." archive 67507f59a:experiments/rotate90_analytic Cargo.toml Cargo.lock build.rs src |
        tar -x -C "$stage"
    touch "$stage/.trainer-67507f59a"
fi
cargo build --release --offline --manifest-path "$stage/Cargo.toml" \
    --config "patch.crates-io.kernite-cuda.path=\"$stage/kernite-cuda\""
exe="$stage/target/release/rotate90-analytic"
run() {
    local arm=$1 scope=$2 seed=$3 dest=$4
    local coins=24
    case $arm in eager4|pair4) coins=4 ;; three_one) coins=3+1 ;; two_two) coins=2+2 ;; shared3|pair3) coins=3 ;; esac
    # Per-coordinate short ranks share the 24-bit launch ABI. Their cubin and directory identify the width.
    local flags=(--recipe=capri-nvfp4 "--rounding-coins=$coins" --native-convert --narrow --full-table)
    if [[ $scope == all ]]; then flags+=(--four-bit-coverage=all-weights); fi
    CAPRI_SASS_COVER="$out/$arm.cubin" "$exe" capri-micro-v1-silu 32 4 64 "$dest" "$seed" \
        wsd:20:500,1000,0.035,0.03,0.03,0.9,0.98,1e-8 "${flags[@]}"
}
for arm in "${arms[@]}"; do run "$arm" mixed 64999 "$out/$train_dir-warmup/$arm"; done
count=${#arms[@]}
for ((i=0; i<seeds; i++)); do
    for scope in "${scopes[@]}"; do
        for ((j=0; j<count; j++)); do
            offset=$i
            if [[ $train_dir == train-short ]]; then offset=$((3*i)); fi
            arm=${arms[(offset+j)%count]}
            run "$arm" "$scope" "$((first+i))" "$out/$train_dir/$arm"
        done
    done
done
