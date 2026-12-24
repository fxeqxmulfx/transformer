#!/usr/bin/env bash
# Joins the outputs of this program and of ../capri_milli_remove_waves_check wherever both made the same change at the
# same place in the same components, and prints for each pair of files how many lines they share and the largest
# difference in the percent right, seen, held-out or hidden:
#
# - on all 903,264 triples, where nothing is drawn by lot: all lines but those that keep characters, which the two
#   programs define differently (this one leaves the contrast at 0 standing), and those apart;
# - on samples: this program's 8 or 4 whole summands (folders of the runs of the README) or all triples (`exact`, `same`)
#   against 4,096 triples of each part, in points and in standard errors of the latter, again without the characters
#   kept.
#
# `./compare.sh lines` prints every joined line instead: files, triples, change, then in pairs, this program and the
# check, the percent right among seen, held-out and hidden triples, the loss and the lead.
set -euo pipefail
cd "$(dirname "$0")/runs"
check=../../capri_milli_remove_waves_check/runs
mode=${1:-summary}

# join FOLDER/RUN-UPDATE PLACE FILE-OF-THE-CHECK [SHARE]; the share of 90 or 99 that the chosen characters of `shared` hold
join() {
  [[ -e $1.txt && -e $check/$3.txt ]] || return 0
  awk -v files="$1 $2 | $3" -v place="$2" -v mode="$mode" -v share="${4:-}" -v whole="$([[ $1 =~ ^(exact|same|both|both99)/ ]] && echo 1 || echo 0)" '
    function rival(basis) { return basis == "waves" ? "characters" : "waves" }
    function apart(left, right) { return left == "NaN" || right == "-" ? 0 : left > right ? left - right : right - left }
    # The check: a label of 40 characters, then the numbers.
    FNR == NR {
      if (/^all 903264 triples/) triples = "all"
      if (/^sample of/) triples = "sample"
      if (/^random controls/) triples = ""
      # Both rows at once: the number of the characters stands above, and two shares of them follow one another.
      if (/ characters at b and /) number_chosen = $1
      if (/^chosen: /) triples = index($0, "hold " share ".") ? "sample" : ""
      if (triples == "" || length($0) < 60) next
      label = substr($0, 1, 40); sub(/ +$/, "", label); sub(/ chosen /, " " number_chosen " ", label)
      split(substr($0, 41), number, " ")
      found[triples, label] = number[2] "\t" number[3] "\t" number[4] "\t" number[6] "\t" number[7]
      next
    }
    $2 == place && $7 !~ /\[/ && $6 != "clock\47s forecast" {
      split($4, count, " "); basis = $1 ~ /other basis/ ? rival($3) : $3
      kind = $1 ~ /^remove/ ? "remove" : $1 ~ /^keep/ ? "keep" : ""
      if (kind == "" || $1 ~ /random/ || $1 ~ /block 4/) next
      label = kind " " count[1] " " basis
      if ($1 ~ /restored/) label = label ", rescaled"
      # What this program found on all triples can stand against either set of the check.
      for (set = 1; set <= 2; set++) {
        triples = set == 1 ? "all" : "sample"
        if (triples == "all" && $6 != "all") continue
        if (triples == "sample" && (whole ? $6 != "all" : $6 != "sample")) continue
        name = $1 !~ /every later write/ ? label : triples == "all" ? label ", again" : kind " again " count[1] " " basis
        if (!((triples, name) in found) || (triples, name) in done) continue
        done[triples, name] = 1
        split(found[triples, name], other, "\t")
        if (mode == "lines")
          print files "\t" triples "\t" name "\t" $7 "\t" other[1] "\t" $8 "\t" other[2] "\t" $9 "\t" other[3] "\t" $10 "\t" other[4] "\t" $11 "\t" other[5]
        if (triples == "sample" && name ~ /^keep .* characters/) continue
        group = triples == "sample" ? "sample" : name ~ /^keep .* characters/ ? "keep" : "all"
        lines[group]++
        for (part = 1; part <= 3; part++) {
          difference = apart($(6 + part), other[part])
          if (difference > most[group, part]) most[group, part] = difference
          # The larger of the errors that the two shares give, and at the least that of one triple.
          error = 100 / 4096
          for (side = 1; side <= 2; side++) {
            right = (side == 1 ? $(6 + part) : other[part]) / 100
            if (100 * sqrt(right * (1 - right) / 4096) > error) error = 100 * sqrt(right * (1 - right) / 4096)
          }
          if (group == "sample" && difference / error > errors[part]) errors[part] = difference / error
        }
      }
    }
    END {
      if (mode == "lines") exit
      printf "%-44s", files
      for (name = 1; name <= 2; name++) {
        group = name == 1 ? "all" : "keep"
        printf " | %s %2d: %5.2f %5.2f %5.2f", group == "all" ? "all" : "keep characters", lines[group], most[group, 1], most[group, 2], most[group, 3]
      }
      printf " | sample %2d: %5.2f %5.2f %5.2f, errors %4.1f %4.1f %4.1f\n", lines["sample"], most["sample", 1], most["sample", 2], most["sample", 3], errors[1], errors[2], errors[3]
    }' "$check/$3.txt" FS='\t' "$1.txt"
}

for file in s4-441047 s3-441047 v3-441000 path0-100000 path1-100000; do
  run=${file%-*}
  join last/$file c8 change-$run-c4
  join third/$file c6 change-$run-c3
  join second/$file c4 change-$run-c2
  join denominator/$file b6 change-$run-b3
  join early/$file b4 change-$run-b2
  join first/$file b2 change-$run-b1
  join both/$file d6 shared-$run 90
  join both99/$file d6 shared-$run 99
  join sixteen/$file c8 sixteen-$run-waves
  for place in c8:c4 c6:c3 b6:b3 b4:b2; do join same/$file ${place%:*} change-$run-${place#*:}; done
  for place in c8:c4 c6:c3; do join exact/$file ${place%:*} change-$run-${place#*:}; done
done
for file in s4-120000 s4-124000 s4-127250 s3-300000 s3-304000 s3-307000 v3-172000 v3-181000 v3-207000; do
  join switch/$file c8 switch-$file
done
