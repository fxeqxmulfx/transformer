#!/usr/bin/env bash
# Joins the outputs of this program and of ../capri_milli_remove_waves_check, change by change, where both have the same
# change at the same place with the same number of components. Columns: run, place by this program's name, triples,
# change, count, basis, then for seen, held-out and hidden triples, loss and lead: this program, the check.
# `./compare.sh [LIMIT]` prints the lines on which a share right differs by more than LIMIT points (default 0: all).
set -euo pipefail
cd "$(dirname "$0")/runs"
check=../../capri_milli_remove_waves_check/runs
declare -A update=([s4]=441047 [s3]=441047 [v3]=${V3_UPDATE:-441000} [path0]=100000 [path1]=100000)
declare -A folder=([c8]=last [c6]=third [b6]=denominator [b4]=early) other=([c8]=c4 [c6]=c3 [b6]=b3 [b4]=b2)
for run in s4 s3 v3 path0 path1; do
  for place in c8 c6 b6 b4; do
    awk -v run=$run -v place=$place -v limit="${1:-0}" '
      function rival(basis) { return basis == "waves" ? "characters" : "waves" }
      function apart(left, right) { return left == "NaN" || right == "-" ? 0 : left > right ? left - right : right - left }
      # The check: a label of 40 characters, then the numbers.
      FNR == NR {
        if (/^all 903264 triples/) triples = "all"
        if (/^sample of/) triples = "sample"
        if (/^random controls/) triples = ""
        if (triples == "" || length($0) < 60) next
        label = substr($0, 1, 40); sub(/ +$/, "", label)
        split(substr($0, 41), number, " ")
        found[triples, label] = number[2] "\t" number[3] "\t" number[4] "\t" number[6] "\t" number[7]
        next
      }
      BEGIN { OFS = "\t" }
      $2 == place && $7 !~ /\[/ && $6 != "clock\47s forecast" {
        split($1, name, ","); basis = $1 ~ /other basis/ ? rival($3) : $3
        kind = $1 ~ /^remove/ ? "remove" : $1 ~ /^keep/ ? "keep" : ""
        if (kind == "" || $1 ~ /random/ || $1 ~ /block 4/) next
        label = kind " " $4 " " basis
        if ($1 ~ /restored/) label = label ", rescaled"
        if ($1 ~ /every later write/) label = $6 == "all" ? label ", again" : kind " again " $4 " " basis
        if (!(($6, label) in found) || ($6, label) in done) next
        done[$6, label] = 1
        split(found[$6, label], check, "\t")
        most = apart($7, check[1]); if (apart($8, check[2]) > most) most = apart($8, check[2])
        if (apart($9, check[3]) > most) most = apart($9, check[3])
        if (most >= limit)
          print run, place, $6, label, $7, check[1], $8, check[2], $9, check[3], $10, check[4], $11, check[5], sprintf("%.2f", most)
      }' "$check/change-$run-${other[$place]}.txt" FS='\t' "${folder[$place]}/$run-${update[$run]}.txt"
  done
done
