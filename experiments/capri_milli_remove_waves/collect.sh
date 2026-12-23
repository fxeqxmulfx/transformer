#!/usr/bin/env bash
# Runs one file of weights: `collect.sh untouched|NAME-OF-A-FOLDER RUN UPDATE [options of the program]`, into
# runs/FOLDER/RUN-UPDATE.txt. RUN is s4 or s3 (capri_milli_mixed, 500 hidden pairs), v3 (capri_milli_v3, seed 0, 500
# hidden pairs) or path0 or path1 (capri_milli_v3, seeds 0 and 1, none hidden).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
program=${PROGRAM:-$here/target/release/capri-milli-remove-waves}
weights=${WEIGHTS:-$here/..}
folder=$1 run=$2 update=$3
shift 3
case $run in
  s[34]) set -- --program capri_milli_mixed --seed "${run#s}" --hide-pairs 500 "$@" \
    "$weights/capri_milli_mixed/runs/transition/$run/weights-$update.f32" ;;
  v3) set -- --program capri_milli_v3 --seed 0 --hide-pairs 500 "$@" \
    "$weights/capri_milli_v3/runs/division-hidden-long/seed0-$update.f32" ;;
  path[01]) set -- --program capri_milli_v3 --seed "${run#path}" "$@" \
    "$weights/capri_milli_v3/runs/division-path/seed${run#path}-$update.f32" ;;
  *) echo "no run $run" >&2; exit 1 ;;
esac
mkdir -p "$here/runs/$folder"
nice -n 15 "$program" --threads 3 "$@" > "$here/runs/$folder/$run-$update.txt.part"
mv "$here/runs/$folder/$run-$update.txt.part" "$here/runs/$folder/$run-$update.txt"
