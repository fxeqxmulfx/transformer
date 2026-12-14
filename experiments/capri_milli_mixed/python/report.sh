#!/bin/sh
# Runs report.ipynb on a run (TWO_BASES_RUN, by default seed 0 of the hardest setting, trained
# first if its history is missing: about 9 minutes) and writes beside its history the executed
# notebook, report.ipynb, and its print version without code, report.pdf.
set -e
cd "$(dirname "$0")"
unset VIRTUAL_ENV
export TWO_BASES_RUN="${TWO_BASES_RUN:-../runs/python/s0-lr0.01-wd0.01-hide500-e2000}"
mkdir -p "$TWO_BASES_RUN"
uv run jupyter nbconvert report.ipynb --execute --to notebook --output-dir "$TWO_BASES_RUN" --log-level WARN
uv run jupyter nbconvert "$TWO_BASES_RUN/report.ipynb" --to pdf --no-input --no-prompt --template-file print.tex.j2 --log-level WARN
