#!/usr/bin/env bash
# Trains the part of the plans the time on the GPU allowed, in pieces of about 22 networks: queue.sh BINARY OUTDIR GPU_SLOT
set -euo pipefail
binary=$1 out=$2 slot=$3
plans=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
first() { grep "^$2 " "$plans/$1.plan" | head -n "$3"; }
{ first chosen chosen-2.00 8; first chosen chosen-1.50 6; first chosen drawn-2.00 8; } >"$out/piece-1.plan"
{ for gain in 1.10 1.20; do first dose "gain-$gain" 8; done; first dose gain-0.90 6; } >"$out/piece-2.plan"
{ for gain in 1.05 1.15; do first dose "gain-$gain" 8; done; first dose sham 8; } >"$out/piece-3.plan"
{ first remove cut 8; first remove flip 8; first remove cut-blind 4; first remove cut-loser 4; } >"$out/piece-4.plan"
{ for arm in rows units data profile; do first swap "$arm" 6; done; } >"$out/piece-5.plan"
{ first chosen even-2.00 6; first chosen threes-2.00 6; first chosen chosen-1.25 4; first chosen chosen-3.00 4; } >"$out/piece-6.plan"
first long chosen-2.00 3 >"$out/piece-7.plan"
piece() {
    "$slot" bash -c "start=\$(date +%s); '$binary' planting 128 1 128 '$out/piece-$1.csv' '$out/piece-$1.plan' $2 $3 1 0.001:0.01:1e-8 --bound 6; echo piece $1 at \$(date +%T): \$((\$(date +%s) - start)) seconds"
}
for number in 1 2 3 4 5 6; do piece "$number" 300 0,100,300 & sleep 0.2; done
piece 7 1500 0,300,600,1000,1500 &
wait
