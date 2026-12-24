#!/usr/bin/env bash
# Writes the plans of `planting.md` beside this file. WAVES.csv is `waves` on the shared seeds 1001..1012 at epoch 300:
# plans.sh WAVES.csv
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
winners=$(awk -F, '$2 == 300 && $10 == 1 { split($1, run, "-s"); split(run[2], seed, "-"); print seed[1], $3 }' "$1")
stream() { openssl enc -aes-256-ctr -pbkdf2 -nosalt -pass "pass:$1" </dev/zero 2>/dev/null; }
draw() { shuf -i "$1" -n "$2" --random-source=<(stream "$3") | sort -n | paste -sd+; }
{
    echo "# One dose for four frequencies drawn from 1..47, the same four in every arm of a network."
    for gain in 0.90 1.05 1.10 1.15 1.20 1.30; do
        for seed in $(seq 1101 1112); do echo "gain-$gain $seed $seed/$seed/$seed/$seed gain:$gain:$(draw 1-47 4 "dose$seed")"; done
    done
    echo "# The sham: the norm of the change of gain-1.20, 0.2 sqrt(4 * 2 / 96), spread over all frequencies; the list is only read."
    for seed in $(seq 1101 1112); do
        echo "sham $seed $seed/$seed/$seed/$seed noise:0.058:$seed gain:1.0:$(draw 1-47 4 "dose$seed")"
    done
} >dose.plan
{
    echo "# A winner of the untouched network at epoch 300 (cut, cut-blind, flip) and a loser (cut-loser), both drawn from 1..47."
    for seed in $(seq 1001 1012); do
        won=$(awk -v seed="$seed" '$1 == seed && $2 < 48 { print $2 }' <<<"$winners" | shuf -n1 --random-source=<(stream "won$seed"))
        lost=$(comm -23 <(seq 1 47 | sort) <(awk -v seed="$seed" '$1 == seed { print $2 }' <<<"$winners" | sort) |
            shuf -n1 --random-source=<(stream "lost$seed"))
        start="$seed $seed/$seed/$seed/$seed"
        echo "cut $start gain:0:$won"
        echo "cut-blind $start blind:$won gain:0:$won"
        echo "cut-loser $start gain:0:$lost"
        echo "flip $start gain:-1:$won"
    done | sort -s -k1,1
} >remove.plan
{
    echo "# A is 1001..1008 and B is A + 8. From B: the rows, the units (Up and Down), the data (split and batches), or the power of each frequency."
    for own in $(seq 1001 1008); do
        other=$((own + 8))
        echo "rows $own-$other $other/$own/$own/$own"
        echo "units $own-$other $own/$other/$own/$own"
        echo "data $own-$other $own/$own/$other/$other"
        echo "profile $own-$other $own/$own/$own/$own profile:$other"
    done | sort -s -k1,1
} >swap.plan
{
    echo "# Seven frequencies chosen before any run, seven drawn for each network, and two sets that cannot divide."
    for gain in 1.25 1.50 2.00 3.00; do
        for seed in $(seq 1021 1028); do echo "chosen-$gain $seed $seed/$seed/$seed/$seed gain:$gain:3+5+9+14+15+26+35"; done
    done
    for seed in $(seq 1029 1036); do echo "drawn-2.00 $seed $seed/$seed/$seed/$seed gain:2.00:$(draw 1-47 7 "drawn$seed")"; done
    for seed in $(seq 1021 1028); do echo "even-2.00 $seed $seed/$seed/$seed/$seed gain:2.00:2+10+14+22+26+34+38"; done
    for seed in $(seq 1021 1028); do echo "threes-2.00 $seed $seed/$seed/$seed/$seed gain:2.00:3+9+15+21+27+33+39"; done
} >chosen.plan
{
    echo "# The chosen seven again, to 1500 epochs."
    for seed in 1021 1022 1023 1024; do echo "chosen-2.00 $seed $seed/$seed/$seed/$seed gain:2.00:3+5+9+14+15+26+35"; done
} >long.plan
{
    echo "# After the review: the rows, or what the units read of them? Four frequencies raised in the rows (gain), in what Up and Down"
    echo "# read of them (read), and in the rows with Up and Down reading 1/1.2 of them, so that u, v, w start as untouched (table-only)."
    echo "# 1101..1108 are the networks of dose.plan; the reviewer trained the last three arms on them. 1109..1116 are new."
    for seed in $(seq 1101 1116); do
        list=$(draw 1-47 4 "dose$seed")
        start="$seed $seed/$seed/$seed/$seed"
        echo "gain-1.20 $start gain:1.20:$list"
        echo "read-1.20 $start read:1.20:$list"
        echo "table-only $start gain:1.20:$list read:0.8333:$list"
        echo "read-1.50 $start read:1.50:$list"
    done | sort -s -k1,1
} >causes.plan
{
    echo "# After the review: noise of the size of the cut (0.15), of the flip (0.289) and of the chosen seven (0.292); gain:1.0 only names"
    echo "# the frequencies that are read. The winners are those of remove.plan."
    for seed in $(seq 1001 1012); do
        won=$(awk -v seed="$seed" '$1 == seed && $2 < 48 { print $2 }' <<<"$winners" | shuf -n1 --random-source=<(stream "won$seed"))
        start="$seed $seed/$seed/$seed/$seed"
        echo "sham-cut $start noise:0.150:$seed gain:1.0:$won"
        echo "sham-flip $start noise:0.289:$seed gain:1.0:$won"
        echo "flip $start gain:-1:$won"
    done | sort -s -k1,1
    for seed in $(seq 1021 1028); do
        echo "sham-chosen $seed $seed/$seed/$seed/$seed noise:0.292:$seed gain:1.0:3+5+9+14+15+26+35"
    done
} >shams.plan
{
    echo "# After the review: the two sets of its twelve that cannot divide and had no wave of the missing kind at epoch 300, trained on."
    echo "even-2.00 1159 1159/1159/1159/1159 gain:2.00:2+12+20+24+28+30+38"
    echo "even-2.00 1162 1162/1162/1162/1162 gain:2.00:2+4+8+14+28+32+34"
} >late.plan
