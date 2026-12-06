#!/usr/bin/env bash
# Train one digit classifier: ./train-digits.sh LABEL [digit-train options...]
# Writes runs/LABEL/{args,train.log,model.pt}; skips a label that already finished.
# Run a queue of "LABEL options..." lines, J at a time:
#   grep -v '^#' QUEUE | xargs -P J -L 1 ./train-digits.sh
# Evaluate a finished run on HSF 4: ./train-digits.sh --test LABEL
set -euo pipefail
# Fewer fragmented blocks when several trainings share the GPU.
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
cd "$(dirname "$0")"
if [ "$1" = --test ]; then
    dir=runs/$2
    read -ra saved < "$dir/args"
    args=()
    for ((i=0; i<${#saved[@]}; i++)); do
        if [[ ${saved[i]} == --passes ]]; then
            [[ ${saved[i+1]:-} == 1 ]] || { echo "This run used historical additive replay" >&2; exit 2; }
            i=$((i+1))
        else
            args+=("${saved[i]}")
        fi
    done
    build/centi-recognize digit-eval --data data/nist-sd19 --checkpoint "$dir/model.pt" "${args[@]}" \
        | tee "$dir/test.log"
    exit
fi
label=$1
shift
dir=runs/$label
[ -f "$dir/done" ] && exit 0
mkdir -p "$dir"
rm -f "$dir/model.pt"
echo "$@" > "$dir/args"
build/centi-recognize digit-train --data data/nist-sd19 --checkpoint "$dir/model.pt" "$@" \
    > "$dir/train.log" 2>&1
touch "$dir/done"
