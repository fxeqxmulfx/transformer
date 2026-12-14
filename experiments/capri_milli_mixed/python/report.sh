#!/bin/sh
# Runs report.{en,ru,fr}.ipynb on a run (TWO_BASES_RUN, by default seed 0 of the hardest setting,
# trained first if its history is missing: about 9 minutes) and writes beside its history each
# executed notebook and its print version, report.{en,ru,fr}.pdf, under the name, nickname and
# email of REPORT_AUTHOR, REPORT_NICK and REPORT_EMAIL (by default those of git config, and fxeqxmulfx).
set -e
cd "$(dirname "$0")"
unset VIRTUAL_ENV
export TWO_BASES_RUN="${TWO_BASES_RUN:-../runs/python/seed0-rate0.01-decay0.01-hidden500-epochs2000}"
export REPORT_AUTHOR="${REPORT_AUTHOR-$(git config user.name)}" REPORT_EMAIL="${REPORT_EMAIL-$(git config user.email)}"
export REPORT_NICK="${REPORT_NICK-fxeqxmulfx}"
mkdir -p "$TWO_BASES_RUN"
uv run jupyter nbconvert report.en.ipynb report.ru.ipynb report.fr.ipynb --execute --to notebook \
  --output-dir "$TWO_BASES_RUN" --log-level WARN
set -- "$TWO_BASES_RUN/report.en.ipynb" "$TWO_BASES_RUN/report.ru.ipynb" "$TWO_BASES_RUN/report.fr.ipynb"
uv run python -c 'import json, os, sys
who = {k: os.environ["REPORT_" + k.upper()] for k in ["author", "nick", "email"]}
for path in sys.argv[1:]:
    nb = json.load(open(path))
    nb["metadata"]["authors"] = [{"name": who["author"], "nickname": who["nick"], "email": who["email"]}] if who["author"] else []
    json.dump(nb, open(path, "w"), indent=1)' "$@"
uv run jupyter nbconvert "$@" --to pdf --no-input --no-prompt --template-file print.tex.j2 --log-level WARN
