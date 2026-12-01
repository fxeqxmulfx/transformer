#!/usr/bin/env bash
set -euo pipefail

blog=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
database=${1:-"$blog/../runs/capri-projected-embedding-grid-x1.sqlite3"}
snapshot="$blog/src/embedding-grid.csv"
staging=$(mktemp -- "$blog/src/.embedding-grid.XXXXXXXX")
trap 'rm -f -- "$staging"' EXIT

sqlite3 -batch -bail -readonly -header -csv "$database" <<'SQL' | tr -d '\r' > "$staging"
    SELECT seed, depth, mask, best_correct, first99, first100, nonfinite_at
    FROM sweeps JOIN masks ON masks.sweep_id = sweeps.id
    WHERE seed IN (11, 17, 23) AND depth IN (32, 64, 128)
        AND activation = 'relu' AND ffn_width = 32 AND cap = 1000
        AND (mask & 36864) = 0 AND (mask & 131) IN (0, 131)
    ORDER BY seed, depth, mask;
SQL

if [[ $(wc -l < "$staging") -ne 36865 ]]; then
    printf 'Expected all 36,864 masks from the embedding grid.\n' >&2
    exit 1
fi

chmod 644 -- "$staging"
mv -- "$staging" "$snapshot"
