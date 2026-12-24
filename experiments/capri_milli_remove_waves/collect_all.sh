#!/usr/bin/env bash
# Every run of the README, one file and a few places a command, into runs/; table.sh prints the tables. The runs were
# made in parts, not by this one command: 1 to 9 minutes each, about two hours on 3 threads of a busy machine.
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
for one in s4:441047 s3:441047; do go both $one --places d6; done
for one in $ends; do go second $one --places c4c; done
go factors v3:441000 --places b2c --sample 4 --factors 8,27,79
# Looked at afterwards, without a prediction.
for factor in 5 23 60; do
  go factor$factor v3:441000 --places b2c --sample 2 --draws 0 --factors $factor,$factor,$factor
done
for one in path0:100000 path1:100000 s4:441047; do go factors $one --places b2c --sample 4 --factors 8,27,79; done
for one in path1:100000 s3:441047; do go factors-early $one --places b4c --sample 4 --factors 8,27,79; done
