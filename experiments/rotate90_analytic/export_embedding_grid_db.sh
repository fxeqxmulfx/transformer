#!/usr/bin/env bash
set -euo pipefail

experiment=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
runs="$experiment/runs"
trainer="$experiment/target/release/rotate90-analytic"
if (( $# > 1 )); then
    printf 'Usage: %s [OUTPUT.sqlite3]\n' "$0" >&2
    exit 1
fi
output=${1:-"$runs/capri-projected-embedding-grid-x1.sqlite3"}
if [[ -e $output || -L $output ]]; then
    printf 'Output already exists: %s\n' "$output" >&2
    exit 1
fi

output_dir=$(dirname -- "$output")
mkdir -p -- "$output_dir"
scratch=$(mktemp -d -- "$output_dir/.embedding-grid-db.XXXXXXXX")
trap 'rm -rf -- "$scratch"' EXIT
mkdir -- "$scratch/replay"
read -r binary_sha _ < <(sha256sum -- "$trainer")
printf '%s\n' "$binary_sha" > "$scratch/binary.csv"

sweep_id=0
for seed in 11 17 23; do
    name="capri-projected-embedding-grid-x1-s$seed-cap1000"
    source="$runs/$name"
    replay="$scratch/replay/s$seed"
    for depth in 32 64 128; do
        summary="$source/d$depth-relu-h32/summary.csv"
        if [[ $(wc -l < "$summary") -ne 4097 ]]; then
            printf 'Expected 4096 completed masks in %s\n' "$summary" >&2
            exit 1
        fi
    done
    if ! CUDA_VISIBLE_DEVICES= "$trainer" capri-projected-norms-grid "$seed" "$replay" 1000 \
        --depths 32,64,128 --activations relu --ffn-width 32 --reuse "$source" \
        > "$scratch/replay-s$seed.log" 2>&1; then
        cat -- "$scratch/replay-s$seed.log" >&2
        exit 1
    fi
    for depth in 32 64 128; do
        cell="d$depth-relu-h32"
        verified="$replay/$cell"
        cmp -- "$source/$cell/protocol.txt" "$verified/protocol.txt"
        cmp -- "$source/$cell/summary.csv" "$verified/summary.csv"
        ((++sweep_id))
        score_every=$(awk -F= '$1 == "score_every" { print $2 }' "$verified/protocol.txt")
        {
            printf '%d,%d,%d,relu,32,1000,%d,%s/%s,"' "$sweep_id" "$seed" "$depth" "$score_every" "$name" "$cell"
            sed 's/"/""/g' "$verified/protocol.txt"
            printf '"\n'
        } >> "$scratch/sweeps.csv"
        awk -v id="$sweep_id" 'NR > 1 { print id "," $0 }' "$verified/summary.csv" >> "$scratch/masks.csv"
        awk -v id="$sweep_id" '
            FNR == 1 {
                mask = FILENAME
                sub(/^.*\/case-/, "", mask)
                sub(/\/curve\.csv$/, "", mask)
                next
            }
            { print id "," (mask + 0) "," $0 }
        ' "$verified"/case-*/curve.csv >> "$scratch/evaluations.csv"
    done
done
printf '%s  %s\n' "$binary_sha" "$trainer" | sha256sum --check --status

(
    cd -- "$scratch"
    sqlite3 -bail embedding-grid.sqlite3 <<'SQL'
PRAGMA foreign_keys = ON;
PRAGMA user_version = 1;
BEGIN;
CREATE TABLE build_info (binary_sha256 TEXT PRIMARY KEY) STRICT;
.import --csv binary.csv build_info

CREATE TABLE sweeps (
    id INTEGER PRIMARY KEY,
    seed INTEGER NOT NULL,
    depth INTEGER NOT NULL,
    activation TEXT NOT NULL,
    ffn_width INTEGER NOT NULL,
    cap INTEGER NOT NULL,
    score_every INTEGER NOT NULL,
    run_path TEXT NOT NULL UNIQUE,
    protocol TEXT NOT NULL,
    UNIQUE (seed, depth)
) STRICT;
.import --csv sweeps.csv sweeps

CREATE TABLE masks (
    sweep_id INTEGER NOT NULL REFERENCES sweeps(id),
    mask INTEGER NOT NULL,
    numerator INTEGER NOT NULL,
    denominator INTEGER NOT NULL,
    ffn_input INTEGER NOT NULL,
    skip INTEGER NOT NULL,
    pre_relu INTEGER NOT NULL,
    branch INTEGER NOT NULL,
    hidden INTEGER NOT NULL,
    class INTEGER NOT NULL,
    logits INTEGER NOT NULL,
    stop_step INTEGER NOT NULL,
    stop_correct INTEGER NOT NULL,
    best_step INTEGER NOT NULL,
    best_correct INTEGER NOT NULL,
    first99 INTEGER,
    first100 INTEGER,
    nonfinite_at INTEGER,
    down_output INTEGER NOT NULL,
    post_add INTEGER NOT NULL,
    operand_sum INTEGER NOT NULL,
    silu INTEGER NOT NULL,
    after_gain INTEGER NOT NULL,
    no_gain INTEGER NOT NULL,
    PRIMARY KEY (sweep_id, mask),
    CHECK (numerator = denominator AND denominator = class)
) STRICT, WITHOUT ROWID;
CREATE TEMP TABLE imported_masks AS SELECT * FROM masks WHERE 0;
.import --csv masks.csv imported_masks
INSERT INTO masks
SELECT sweep_id, mask, numerator, denominator, ffn_input, skip, pre_relu, branch, hidden,
       class, logits, stop_step, stop_correct, best_step, best_correct, NULLIF(first99, ''),
       NULLIF(first100, ''), NULLIF(nonfinite_at, ''), down_output, post_add, operand_sum,
       silu, after_gain, no_gain
FROM imported_masks;

CREATE TABLE evaluations (
    sweep_id INTEGER NOT NULL,
    mask INTEGER NOT NULL,
    step INTEGER NOT NULL,
    heldout_correct INTEGER NOT NULL,
    heldout_total INTEGER NOT NULL,
    heldout_loss REAL NOT NULL,
    elapsed_seconds REAL NOT NULL,
    PRIMARY KEY (sweep_id, mask, step),
    FOREIGN KEY (sweep_id, mask) REFERENCES masks(sweep_id, mask)
) STRICT, WITHOUT ROWID;
.import --csv evaluations.csv evaluations

CREATE TEMP TABLE verified (passed INTEGER NOT NULL CHECK (passed = 1));
INSERT INTO verified
SELECT (SELECT COUNT(*) FROM sweeps) = 9
   AND (SELECT COUNT(*) FROM masks) = 36864
   AND NOT EXISTS (
       SELECT 1 FROM sweeps
       WHERE (SELECT COUNT(*) FROM masks WHERE sweep_id = sweeps.id) <> 4096
   )
   AND (SELECT COUNT(*) FROM evaluations) = (
       SELECT SUM(CASE WHEN masks.nonfinite_at = 0 THEN 0
                       ELSE masks.stop_step / sweeps.score_every + 1 END)
       FROM masks JOIN sweeps ON sweeps.id = masks.sweep_id
   );
COMMIT;
SQL
)

ln -T -- "$scratch/embedding-grid.sqlite3" "$output"
printf '%s\n' "$output"
