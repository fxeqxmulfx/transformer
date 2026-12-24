#!/usr/bin/env bash
# Prints the tables of the README from the files in runs/.
set -euo pipefail
cd "$(dirname "$0")/runs"

# What the awk programs share: numbers in percent, and "median [least, most]" as "median (least–most)".
shared='
  function number(value) { value += 0; return value >= 99.95 ? "100" : sprintf("%.1f", value) }
  function whole(value) { value += 0; return value >= 99.5 && value < 99.95 ? sprintf("%.1f", value) : sprintf("%.0f", value) }
  function least(cell) { sub(/.*\[/, "", cell); return cell + 0 }
  function spread(cell,   part, ends) {
    split(cell, part, " \\["); sub(/\]/, "", part[2]); split(part[2], ends, ", ")
    return number(part[1]) " (" whole(ends[1]) "–" whole(ends[2]) ")"
  }
  $2 == place && $3 == basis && $6 != "clock\47s forecast" {
    seen[$1, $6] = $7; held[$1, $6] = $8; hidden[$1, $6] = $9; count[$1] = $4; share[$1] = $5
    moved[$1, $6] = $13; moved_seen[$1, $6] = $12; moved_hidden[$1, $6] = $14
  }'

# row NAME FILE PLACE BASIS : a line of the main table
row() {
  awk -F'\t' -v name="$1" -v place="$3" -v basis="$4" "$shared"'
    # R: the removal leaves 10 points fewer right than the worst draw of as many random directions, and fewer than the
    # other basis; r: so it does, but not fewer than every draw of the same number and variance. T: a turn puts more
    # than half on the shifted answer, and neither the other basis nor a random rotation does. The removals are compared
    # on the sample, where the random directions were run; the turn of the chosen counts on all triples.
    function verdict(   own, letters) {
      own = held["remove", "sample"] + 0
      if (own < least(held["remove random, same number", "sample"]) - 10 && own < held["remove other basis", "sample"] + 0)
        letters = own < least(held["remove random, same number and variance", "sample"]) ? "R" : "r"
      if (moved["turn", "all"] + 0 > 50 && moved["turn other basis", "sample"] + 0 < 50 &&
          moved["turn by a random rotation", "sample"] + 0 < 50)
        letters = letters "T"
      return letters == "" ? "–" : letters
    }
    END {
      split(share["remove"], own, " / "); split(share["remove random, same number and variance"], near, " / ")
      last = hidden["remove", "all"] == "NaN" ? "–" : number(hidden["remove", "all"])
      printf "| %s | `%s`, %d %s, %.0f%% | %s / %s / %s | %s | %s | %s, %.2f | %s | %s | %s | %s | %s | %s |\n", name, place,
        count["remove"], basis, own[1], number(seen["remove", "all"]), number(held["remove", "all"]), last,
        number(held["remove other basis", "all"]), spread(held["remove random, same number", "sample"]),
        spread(held["remove random, same number and variance", "sample"]), near[2],
        number(held["keep", "all"]), spread(held["keep random, same number", "sample"]), spread(moved["turn", "all"]),
        spread(moved["turn other basis", "sample"]), spread(moved["turn by a random rotation", "sample"]), verdict()
    }' "$2"
}

# reach FILE PLACE BASIS : a cell of the table of the places at b: count, removed (random, same number), turned
reach() {
  awk -F'\t' -v place="$2" -v basis="$3" "$shared"'
    $1 == "remove, sweep" && $2 == place && $4 == 48 && $6 == "sample" { all = $8 }
    END {
      split(share["remove"], own, " / ")
      printf " %d: %s (%s), %s, %s |", count["remove"], number(held["remove", "all"]),
        number(held["remove random, same number", "sample"]), number(all), number(moved["turn", "all"])
    }' "$1"
}

# sweep NAME FILE PLACE : what is right of all held-out triples with the 4, 8 and 16 largest kept, and with as many
# removed
sweep() {
  awk -F'\t' -v name="$1" -v place="$3" "$shared"'
    function cell(change, basis) {
      return whole(right[change, basis, 4]) " / " whole(right[change, basis, 8]) " / " whole(right[change, basis, 16])
    }
    $2 == place && $1 ~ /, sweep$/ && $6 == "all" { right[$1, $3, $4 + 0] = $8 }
    END {
      printf "| %s | `%s` | %s | %s | %s | %s |\n", name, place, cell("keep, sweep", "waves"),
        cell("keep, sweep", "characters"), cell("remove, sweep", "waves"), cell("remove, sweep", "characters")
    }' "$2"
}

# switch NAME FILE : a line of the table around the switch
switch() {
  awk -F'\t' -v name="$1" -v place=c8 -v basis=waves "$shared"'
    $1 == "untouched" && $6 == "all" { before = number($7) " / " number($9) }
    END {
      printf "| %s | %s | %s / %s | %s / %s | %s / %s |\n", name, before, number(seen["remove", "all"]),
        number(hidden["remove", "all"]), number(seen["keep", "all"]), number(hidden["keep", "all"]),
        number(moved_seen["turn", "all"]), number(moved_hidden["turn", "all"])
    }' "$2"
}

# subsets NAME RUN-UPDATE CHANGE forecast|measured : a line of the table of all subsets of the chosen waves of the last
# row: for sets of 1, 2, ... waves the least, median and largest share right, as the clock foretells it for all triples
# or as measured on the held-out ones of the sample
subsets() {
  local size
  printf "| %s |" "$1"
  for size in 1 2 3 4 5 6 7 8 9; do
    local folder=sets-$size
    [ "$4" = forecast ] && folder=foretold-sets-$size
    [ -e "$folder/$2.txt" ] || { printf " |"; continue; }
    awk -F'\t' -v change="$3" -v kind="$4" '
      $1 == change && (kind == "forecast" ? $6 == "clock\47s forecast" : $6 == "sample") {
        words = split($7, word, " "); print kind == "forecast" ? word[words] : $8
      }' "$folder/$2.txt" | sort -g | awk "$shared"'
        { right[NR] = $1 }
        END {
          printf " %s / %s / %s |", whole(right[1]), whole((right[int((NR + 1) / 2)] + right[int((NR + 2) / 2)]) / 2), whole(right[NR])
        }'
  done
  echo
}

declare -A update=([s4]=441047 [s3]=441047 [v3]=441000 [path0]=100000 [path1]=100000)
declare -A folder=([b2]=first [b4]=early [b6]=denominator [c4]=second [c6]=third [c7]=third [c8]=last [s6]=third [d6]=both)
file() { echo "${2:-${folder[$place]}}/$1-${update[$1]}.txt"; }
main() { place=$2; row "\`$1\`" "$(file "$1" "${4:-}")" "$2" "$3"; }

echo "Main table"
for run in s4 s3 v3; do main $run c8 waves; done
for run in s4 s3 v3; do main $run c7 waves; done
main v3 c6 waves
for run in s4 s3; do main $run c6 characters; done
for run in s4 s3; do main $run d6 characters; done
main v3 d6 characters
main s4 b4 characters
main s3 b4 characters
main v3 b2 characters
for run in s4 s3 v3; do main $run s6 waves; done
for run in path0 path1; do
  main $run c8 waves sixteen
  main $run c8 characters sixteen
  for place in c7 d6 c6 c4; do main $run $place characters; done
  main $run s6 waves
done

echo "Where x is read"
for run in s4 s3 v3 path0 path1; do
  printf "| \`%s\` |" $run
  for place in b2 b4 b6 c4 c6; do reach "$(file $run)" $place characters; done
  echo
done

echo "Sweeps"
for run in s4 s3 v3 path0 path1; do
  for place in c6 d6 c7 c8; do
    exact=exact; [ $place = d6 ] && exact=exact-both
    sweep "\`$run\`" "$(file $run $exact)" $place
  done
done

echo "Around the switch"
for one in s4-120000 s4-124000 s4-127250 s3-300000 s3-304000 s3-307000 v3-172000 v3-181000 v3-207000; do
  switch "\`${one%-*}\`, ${one#*-}" switch/$one.txt
done

echo "How many waves are enough"
for one in s4-441047 s3-441047 v3-441000; do
  subsets "\`${one%-*}\`, kept alone" $one "keep a set" measured
  subsets "\`${one%-*}\`, removed" $one "remove a set" measured
done

echo "The clock's forecast of the same"
for change in keep remove; do
  for one in s4-441047 s3-441047 v3-441000; do
    name="kept alone"; [ $change = remove ] && name=removed
    subsets "\`${one%-*}\`, $name" $one "$change a set" forecast
  done
done

echo "A long run at the length of the short ones"
for place in c6 d6 c7 c8; do
  folder=exact; [ $place = d6 ] && folder=exact-both
  sweep "\`v3\`, 100,000" $folder/v3-100000.txt $place
done
for one in path0-90000 path1-90000 v3-396000; do
  for place in c6 c8; do sweep "\`${one%-*}\`, ${one#*-}" exact/$one.txt $place; done
done | sed "s/000 |/,000 |/"
