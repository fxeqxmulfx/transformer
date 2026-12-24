#!/usr/bin/env bash
# Every run of the README, one file and a few places a command, into runs/; table.sh prints the tables and compare.sh
# the comparison with the check, which has its own scripts. The runs were
# made in parts, not by this one command: up to 9 minutes each, three and a half hours on 3 threads of a busy machine.
set -euo pipefail
cd "$(dirname "$0")"
ends="s4:441047 v3:441000 path0:100000 s3:441047 path1:100000"
go() { local folder=$1 one=$2; shift 2; ./collect.sh "$folder" "${one%:*}" "${one#*:}" "$@"; echo "$folder $one"; }

for one in $ends s4:120000 s4:124000 s4:127250 s3:300000 s3:304000 s3:307000 v3:172000 v3:181000 v3:207000 s4:0; do
  go untouched $one
done
# The planned runs.
for one in $ends; do go last $one --places c8; done
for one in s4:120000 s4:124000 s4:127250; do go switch $one --places c8 --count 9; done
for one in s3:300000 s3:304000 s3:307000; do go switch $one --places c8 --count 11; done
for one in v3:172000 v3:181000 v3:207000; do go switch $one --places c8 --count 13; done
for one in $ends; do go third $one --places c6,c7,s6w; done
for one in $ends; do go denominator $one --places b6c; done
for one in $ends; do go early $one --places b4c --sample 4; done
for one in $ends; do go first $one --places b2c --sample 4; done
go untrained s4:0 --places b6c,c6,c8,s6w
# The runs of the later predictions.
for one in path0:100000 path1:100000; do go sixteen $one --places c8 --count 16; done
for one in $ends; do go both $one --places d6; done
for one in $ends; do go second $one --places c4c; done
go factors v3:441000 --places b2c --sample 4 --factors 8,27,79
# Looked at afterwards, without a prediction.
for factor in 5 23 60; do
  go factor$factor v3:441000 --places b2c --sample 2 --draws 0 --factors $factor,$factor,$factor
done
for one in path0:100000 path1:100000 s4:441047; do go factors $one --places b2c --sample 4 --factors 8,27,79; done
for one in path1:100000 s3:441047; do go factors-early $one --places b4c --sample 4 --factors 8,27,79; done
# Made when this program was compared with the check: the sweeps on all triples; what the check calls keeping and its
# shifts, 5^37 = 56 and 37; predictions 17 and 18, the latter with the number of characters that hold 99% of both rows.
for one in $ends; do go exact $one --places c8,c7,c6 --sweeps-alone; go exact-both $one --places d6 --sweeps-alone; done
for one in s4:441047:41 s3:441047:26 v3:441000:46 path0:100000:36 path1:100000:37; do
  go both99 ${one%:*} --places d6c --count ${one##*:} --draws 0
done
# Every place where the random directions kept beside characters left the range of the check, by its definition.
go contrast path0:100000 --places c8c,c6c,c4c --contrast-goes
go contrast path1:100000 --places c8c,c6c --contrast-goes
go contrast s3:441047 --places c6c,c4c --contrast-goes
go contrast-sixteen path0:100000 --places c8c --count 16 --contrast-goes
go contrast-early s3:441047 --places b4c --sample 4 --contrast-goes
for one in s4:441047 path0:100000; do go contrast-early $one --places b2c --sample 4 --contrast-goes; done
go contrast-early path1:100000 --places b2c,b4c --sample 4 --contrast-goes
for one in $ends; do
  go same $one --places c8,c6,b6c,b4c --contrast-goes --factors 56,56,56 --steps 37,37,37 --draws 0
done
go parity v3:441000 --places b2c --draws 0 --factors 25,43,53
go parity-more v3:441000 --places b2c --draws 0 --factors 25,43,53 --count 7
go parity-odd v3:441000 --places b2c --draws 0 --factors 5,23,60 --count 7
# Made after a review, predictions 19 to 22: named halves of the chosen waves, all their subsets with what the clock
# foretells of each, and the run with hidden pairs at the length of the runs without.
for one in s4:441047/39+42+44+48,36+38+27+18+29 s3:441047/48+8+43+23+42,3+36+27+17+34+4 \
  v3:441000/22+9+37+2+13+39,8+48+42+32+21+18+17; do
  go halves ${one%/*} --places c8w --sets ${one#*/}
done
for one in s4:441047:9 s3:441047:11 v3:441000:13; do
  for size in $(seq 1 $((${one##*:} - 1))); do
    go foretold-sets-$size ${one%:*} --places c8w --sets-of $size --foretell
    go sets-$size ${one%:*} --places c8w --sets-of $size
  done
done
# The best and the worst sets of some sizes on all triples, looked at afterwards.
go sets-named s4:441047 --places c8w --sets 36+39+38+27,36+42+27,39+38+48+29,36+39+42+44+18+29,39+38+18+48+29
go sets-named s3:441047 --places c8w --sets 3+48+36+8,3+48+36,17+34+42+4,36+8+27+17+23+34+42+4,8+27+43+23+34+42+4
go sets-named v3:441000 --places c8w \
  --sets 8+22+42+37,8+22+48,21+18+39+17,8+42+37+32+21+13+18+39+17,22+48+9+21+13+18+39+17
go untouched v3:100000
go sixteen v3:100000 --places c8 --count 16
go exact v3:100000 --places c8,c7,c6 --sweeps-alone
go exact-both v3:100000 --places d6 --sweeps-alone
go both v3:100000 --places d6c --count 15
go both99 v3:100000 --places d6c --count 36 --draws 0
# The same runs before the learning rate goes down in their last tenth, without a prediction.
for one in path0:90000 path1:90000 v3:396000; do go exact $one --places c8,c6 --sweeps-alone; done
