#!/bin/sh
# Builds article.ru.md and article.en.md into ../runs/python/article.ru.pdf and article.en.pdf: pandoc
# and XeLaTeX, A4 with 2 cm margins, CMU Serif for the text and DejaVu Sans Mono for the code,
# two_bases.py read in at build time, and the figures drawn first by article_figures.py, in each
# language, from the history of the default run.
set -e
cd "$(dirname "$0")"
unset VIRTUAL_ENV
mkdir -p ../runs/python
uv run python article_figures.py > /dev/null
for language in ru en; do
  pandoc article.$language.md -o ../runs/python/article.$language.pdf --pdf-engine=xelatex --lua-filter article.include.lua \
    -V lang=$language -V geometry:a4paper,margin=2cm -V fontsize=11pt -V mainfont=cmunrm.otf \
    -V mainfontoptions="BoldFont=cmunbx.otf, ItalicFont=cmunti.otf, BoldItalicFont=cmunbi.otf" \
    -V monofont="DejaVu Sans Mono" -V monofontoptions="Scale=MatchLowercase" -V colorlinks=true \
    -H article.header.tex
done
