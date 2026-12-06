#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
mode=${1:-plan}
trainer=build/centi-recognize
profile=(--data "${SD19_ROOT:-data/nist-sd19}" --panel-side 12 --seed 17
         --width 32 --heads 2 --depth 3 --ffn 64 --passes 1 --tile 4 --batch 4)
case "$mode" in
  plan) exec "$trainer" arithmetic-plan "${profile[@]}" ;;
  smoke)
    mkdir -p runs
    run=$(mktemp -d runs/sd19-arithmetic-smoke-XXXXXX)
    ;;
  full|resume|eval|predict) run=${RUN_DIR:-runs/sd19-arithmetic-full} ;;
  *) echo 'Usage: train-arithmetic.sh [plan|smoke|full|resume|eval|predict SOURCE NEW_PNG]' >&2; exit 2 ;;
esac
mkdir -p "$run"
echo "run=$run"
profile+=(--checkpoint "$run/model.pt")
train() { "$trainer" arithmetic-train "${profile[@]}" "$@" | tee -a "$run/train.log"; }
evaluate() { "$trainer" arithmetic-eval "${profile[@]}" --limit "$1" | tee -a "$run/eval.log"; }
case "$mode" in
  smoke) train --steps 1; train --resume --steps 1; evaluate 4 ;;
  full) train; evaluate 32 ;;
  resume) train --resume; evaluate 32 ;;
  eval) evaluate 32 ;;
  predict)
    [[ $# == 3 ]] || { echo 'predict requires SOURCE NEW_PNG' >&2; exit 2; }
    exec "$trainer" arithmetic-predict "${profile[@]}" --source "$2" --output "$3"
    ;;
esac
