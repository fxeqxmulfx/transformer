#!/usr/bin/env bash
# The runs made when the two programs were compared: both rows changed in the same characters, as the first program
# does; the files around the switch and 16 components after the last block; and the places after block 1 at b and after
# block 2 at c. Arguments as for accuracies.sh. About 25 minutes on 3 threads.
set -euo pipefail
cd "$(dirname "$0")"
mixed=${1:-../capri_milli_mixed/runs}/transition
third=${2:-../capri_milli_v3/runs}
mkdir -p runs
program() { nice -n 15 target/release/capri-milli-remove-waves-check "$@"; }
declare -A options=([s4]="--program v2 --seed 4 --hide-pairs 500" [s3]="--program v2 --seed 3 --hide-pairs 500"
  [v3]="--program v3 --seed 0 --hide-pairs 500" [path0]="--program v3 --seed 0" [path1]="--program v3 --seed 1")
file() {
  case $1 in
    s[34]) echo "$mixed/$1/weights-$2.f32" ;;
    v3) echo "$third/division-hidden-long/seed0-$2.f32" ;;
    path[01]) echo "$third/division-path/seed${1#path}-$2.f32" ;;
  esac
}
declare -A last=([s4]=441047 [s3]=441047 [v3]=441000 [path0]=100000 [path1]=100000)
for run in s4 s3 v3 path0 path1; do
  program reads --shared ${options[$run]} "$(file $run ${last[$run]})" > runs/shared-$run.txt
  for place in b1 c2; do
    program change --place $place ${options[$run]} "$(file $run ${last[$run]})" > runs/change-$run-$place.txt
  done
done
for one in s4:120000:9 s4:124000:9 s4:127250:9 s3:300000:11 s3:304000:11 s3:307000:11 v3:172000:13 v3:181000:13 v3:207000:13; do
  IFS=: read -r run update count <<< "$one"
  program change --place c4 --only main --count $count --basis waves ${options[$run]} "$(file $run $update)" \
    > runs/switch-$run-$update.txt
done
for run in path0 path1; do
  for basis in waves characters; do
    program change --place c4 --count 16 --basis $basis ${options[$run]} "$(file $run 100000)" \
      > runs/sixteen-$run-$basis.txt
  done
done
