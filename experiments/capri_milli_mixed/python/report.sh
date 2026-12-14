#!/bin/sh
# Runs report.ipynb on a run (TWO_BASES_RUN, by default seed 0 of the hardest setting, trained
# first if its history is missing: about 9 minutes) and writes beside its history the executed
# notebook, report.ipynb, and its print version, report.pdf, under the name and email of REPORT_AUTHOR
# and REPORT_EMAIL (by default those of git config).
set -e
cd "$(dirname "$0")"
unset VIRTUAL_ENV
export TWO_BASES_RUN="${TWO_BASES_RUN:-../runs/python/s0-lr0.01-wd0.01-hide500-e2000}"
export REPORT_AUTHOR="${REPORT_AUTHOR-$(git config user.name)}" REPORT_EMAIL="${REPORT_EMAIL-$(git config user.email)}"
mkdir -p "$TWO_BASES_RUN"
uv run jupyter nbconvert report.ipynb --execute --to notebook --output-dir "$TWO_BASES_RUN" --log-level WARN
uv run python -c 'import json, os, sys
nb = json.load(open(sys.argv[1]))
nb["metadata"]["authors"] = [{"name": os.environ["REPORT_AUTHOR"], "email": os.environ["REPORT_EMAIL"]}] if os.environ["REPORT_AUTHOR"] else []
json.dump(nb, open(sys.argv[1], "w"), indent=1)' "$TWO_BASES_RUN/report.ipynb"
uv run jupyter nbconvert "$TWO_BASES_RUN/report.ipynb" --to pdf --no-input --no-prompt --template-file print.tex.j2 --log-level WARN
