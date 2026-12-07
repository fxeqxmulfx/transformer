#!/usr/bin/env bash
# Train or resume one digit classifier: ./train-digits.sh LABEL [digit-train options...]
# Evaluate its checkpoint on HSF 4: ./train-digits.sh --test LABEL
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
cd "$(dirname "$0")"
testing=false
if [[ $1 == --test ]]; then testing=true; shift; fi
dir=runs/$1
shift
if ! "$testing"; then
    mkdir -p "$dir"
    exec 9>"$dir/train.lock"
    flock -x 9
    [[ -f $dir/done ]] && exit 0
fi

args=("$@")
if [[ -f $dir/args && ( $testing == true || $# == 0 ) ]]; then
    mapfile -t saved < "$dir/args"
    if [[ ${saved[0]:-} == '# argv' ]]; then
        args=("${saved[@]:1}")
    else
        # Earlier queues wrote one space-separated line.
        read -ra saved < "$dir/args"
        args=()
        for ((i=0; i<${#saved[@]}; i++)); do
            case ${saved[i]} in
                --passes)
                    [[ ${saved[i+1]:-} == 1 ]] || { echo "This run used historical additive replay" >&2; exit 2; }
                    i=$((i+1)) ;;
                --summary-norm)
                    i=$((i+1))
                    args+=(--tile-encoder "isolated-${saved[i]}") ;;
                *) args+=("${saved[i]}") ;;
            esac
        done
    fi
fi
if "$testing"; then
    build/centi-recognize digit-eval --data data/nist-sd19 --checkpoint "$dir/model.pt" "${args[@]}" | tee -a "$dir/test.log"
    exit
fi

save_args() {
    { echo '# argv'; for arg in "${args[@]}"; do printf '%s\n' "$arg"; done; } > "$dir/args.tmp"
    mv "$dir/args.tmp" "$dir/args"
}
if [[ ! -f $dir/model.pt || ! -f $dir/args ]]; then save_args; fi
resume=()
[[ -f $dir/model.pt ]] && resume=(--resume)
build/centi-recognize digit-train --data data/nist-sd19 --checkpoint "$dir/model.pt" "${args[@]}" "${resume[@]}" \
    >> "$dir/train.log" 2>&1
save_args
if [[ $(tail -n 1 "$dir/train.log") == training_complete=1 ]]; then
    touch "$dir/done"
fi
