#!/usr/bin/env bash
# Usage: train-arithmetic.sh [plan|smoke|full|resume|eval] [TRAINER OPTIONS...]
#        train-arithmetic.sh predict SOURCE NEW_PNG
# Trainer options after the mode override the profile below (the last occurrence wins).
set -euo pipefail
cd -- "$(dirname -- "$0")"
mode=${1:-plan}
[[ $# -gt 0 ]] && shift
trainer=build/centi-recognize
profile=(--panel-side "${PANEL_SIDE:-32}"
         --split-seed "${SPLIT_SEED:-11}" --render-seed "${RENDER_SEED:-17}" --seed 17
         --width 32 --heads 2 --depth 3 --ffn 64 --passes 1 --tile 4 --summary-norm rms
         --batch "${BATCH:-4}" --epochs "${EPOCHS:-1}")
if [[ $mode != predict ]]; then profile+=(--data "${SD19_ROOT:-data/nist-sd19}" "$@"); fi
case "$mode" in
  plan) exec "$trainer" arithmetic-plan "${profile[@]}" ;;
  smoke)
    mkdir -p runs
    run=$(mktemp -d runs/division97-image-text-smoke-XXXXXX)
    profile+=(--epochs 2)
    ;;
  full|resume|eval|predict) run=${RUN_DIR:-runs/division97-image-text} ;;
  *) echo 'Usage: train-arithmetic.sh [plan|smoke|full|resume|eval] [OPTIONS] | predict SOURCE NEW_PNG' >&2; exit 2 ;;
esac
mkdir -p "$run"
echo "run=$run"
profile+=(--checkpoint "$run/model.pt")
train() { "$trainer" arithmetic-train "${profile[@]}" "$@" | tee -a "$run/train.log"; }
evaluate() { "$trainer" arithmetic-eval "${profile[@]}" --sample-seed "${SAMPLE_SEED:-17}" --limit "$1" | tee -a "$run/eval.log"; }
case "$mode" in
  smoke) train --steps 1; train --resume --steps 1; evaluate 2 ;;
  full) train; evaluate "${EVAL_LIMIT:-32}" ;;
  resume) train --resume; evaluate "${EVAL_LIMIT:-32}" ;;
  eval) evaluate "${EVAL_LIMIT:-4656}" ;;
  predict)
    [[ $# == 2 ]] || { echo 'predict requires SOURCE NEW_PNG' >&2; exit 2; }
    exec "$trainer" arithmetic-predict "${profile[@]}" --sample-seed "${SAMPLE_SEED:-17}" --source "$1" --output "$2"
    ;;
esac
