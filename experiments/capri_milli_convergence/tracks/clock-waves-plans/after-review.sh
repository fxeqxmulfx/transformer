#!/usr/bin/env bash
# after-review.sh PROGRAM: the runs made after the review, in one turn on the card, from experiments/capri_milli_mixed; 300,000 updates at most.
# 1. The check: `hold none` for 2,500 updates against the review's run by `recipe --from`, bit for bit.
# 2. The arms `few` and `many`, whose waves are held changed up to the switch, 4 seeds each side by side; a run stops 8,000 updates after the control's 10% of the
#    hidden pairs at the latest.
# 3. The seeds 100, 101 ... with every denominator called by its inverse, from their own first weights to 25,000: 7, or as many as the updates left allow.
set -euo pipefail
program=$1
base=runs/why/clock-waves/runs
limit=300000
train() { # NAME CHANGE AGAIN SEED UPDATE CAP
  local out=$base/$1
  mkdir -p "$out"
  local command="why clock-waves hold $2 $3 $4 runs/why/cohort/s$4:$5 $6 2500 $out"
  echo "$program $command" > "$out/command.txt"
  git rev-parse HEAD > "$out/commit.txt"
  "$program" $command > "$out/train.log"
}
used() { # the updates of all these runs
  local sum=0 log first last
  for log in "$base"/{held,inverse}-*/train.log; do
    [[ -s $log ]] || continue
    first=$(head -1 "$log" | sed 's/^[^ ]*:\([0-9]*\) .*/\1/'); last=$(tail -1 "$log" | awk '{print $1}')
    sum=$((sum + last - first))
  done
  echo $sum
}
train held-none-s100 none 1 100 50000 52500
cmp "$base/held-none-s100/weights-52500.f32" runs/why/clock-waves/review/runs/none-s100/weights-52500.f32
echo "the program without a change repeats recipe --from bit for bit"
for arm in few many; do
  for line in "100 50000 70500" "106 80000 97500" "107 120000 143750" "108 60000 81250"; do
    read -r seed update cap <<< "$line"
    train held-$arm-s$seed $arm:1.5 1.07 "$seed" "$update" "$cap" &
  done
  wait
  echo "$arm done, $(used) updates in all"
done
count=$(((limit - $(used)) / 25000)); ((count <= 7)) || count=7
for ((seed = 100; seed < 100 + count; seed++)); do train inverse-s$seed inverse 1 $seed 0 25000 & done
wait
echo "$count runs by inverses done, $(used) updates in all"
