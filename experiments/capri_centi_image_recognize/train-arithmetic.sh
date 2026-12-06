#!/usr/bin/env bash
# Usage: train-arithmetic.sh [plan|smoke|full|resume|eval] [TRAINER OPTIONS...]
#        train-arithmetic.sh predict SOURCE NEW_PNG [OPTIONS]
# Trainer options after the mode override the profile below (the last occurrence wins).
set -euo pipefail
cd -- "$(dirname -- "$0")"
mode=${1:-plan}
[[ $# -gt 0 ]] && shift
trainer=build/centi-recognize
profile=(--panel-side "${PANEL_SIDE:-32}"
         --split-seed "${SPLIT_SEED:-11}" --render-seed "${RENDER_SEED:-17}" --seed 17
         --width 32 --heads 2 --depth 3 --ffn 64 --passes 1 --tile 4
         --batch "${BATCH:-4}" --epochs "${EPOCHS:-1}")
if [[ $mode == predict ]]; then
  [[ $# -ge 2 ]] || { echo 'predict requires SOURCE NEW_PNG [OPTIONS]' >&2; exit 2; }
  source_png=$1
  output_png=$2
  shift 2
else
  profile+=(--data "${SD19_ROOT:-data/nist-sd19}")
fi
profile+=("$@")
case "$mode" in
  plan) exec "$trainer" arithmetic-plan "${profile[@]}" ;;
  smoke)
    mkdir -p runs
    run=$(mktemp -d runs/division97-typed-smoke-XXXXXX)
    profile+=(--epochs 2)
    ;;
  full|resume|eval|predict) run=${RUN_DIR:-runs/division97-typed-search/prefix} ;;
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
    exec "$trainer" arithmetic-predict "${profile[@]}" --sample-seed "${SAMPLE_SEED:-17}" --source "$source_png" --output "$output_png"
    ;;
esac
