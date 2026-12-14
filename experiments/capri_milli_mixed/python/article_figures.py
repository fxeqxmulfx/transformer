"""The figures of article.ru.md in its words and notation: accuracy, frequencies and where of a run,
as PDF in ../runs/python/article/. `uv run article_figures.py [RUN]`; RUN is by default the run of
the default configuration, seed 0 of the hardest setting, which `uv run two_bases.py` trains."""
import json
import sys
from pathlib import Path

from matplotlib import pyplot

import two_bases

WORDS = {  # the article calls the triples tasks and the answer q, and writes the quotient a/b
    "sets": ["обучение $D_{\\mathrm{train}}$", "отложенные $D_{\\mathrm{held}}$", "скрытые $D_{\\mathrm{hidden}}$"],
    "accuracy": "Точность", "accuracy axis": "точность (16 384 задачи)", "clock": "часы $F(n - q)$",
    "waves": "4 крупнейшие волны $a/b$", "characters": "6 крупнейших характеров $a/b$", "update": "обновление (тысячи)",
    "scores share": "доля оценок", "depend": "Как оценки зависят от $a/b$", "share": "доля", "frequency": "частота $k$",
    "mirror": "частота $k$", "spectra": ["Оценки: волны $a/b$", "Оценки: характеры $a/b$"],
    "end": ["Влияние $a/b$ на вектор на $b$: характеры", "Влияние $a/b$ на вектор на $c$: волны", "Влияние $q$ на вектор на $c$: волны"],
    "over": ["Влияние $a/b$ на вектор на $b$: характеры", "Влияние $a/b$ на вектор на $c$: волны", "Влияние $q$ на вектор на $c$: волны"],
}

if __name__ == "__main__":
    run = Path(sys.argv[1]) if len(sys.argv) > 1 else two_bases.run_directory(two_bases.Configuration())
    history = json.loads((run / "history.json").read_text())
    output = two_bases.HERE.parent / "runs" / "python" / "article"
    output.mkdir(parents=True, exist_ok=True)
    for draw in (two_bases.accuracy, two_bases.frequencies, two_bases.where):
        draw(history, WORDS).savefig(output / f"{draw.__name__}.pdf")
    pyplot.close("all")
    print(f"wrote {output}")
