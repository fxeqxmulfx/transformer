"""The figures of article.ru.md in its words and notation: accuracy, frequencies and where of a run,
as PDF in ../runs/python/article/; where has a row more than that of two_bases.py, the characters of
a/b at c. `uv run article_figures.py [RUN]`; RUN is by default the run of the default configuration,
seed 0 of the hardest setting, which `uv run two_bases.py` trains."""
import json
import sys
from pathlib import Path

from matplotlib import pyplot

import two_bases

WORDS = {  # the article calls the triples tasks and the answer q, and writes the quotient a/b
    "sets": ["обучение $D_{\\mathrm{train}}$", "отложенные $D_{\\mathrm{held}}$", "скрытые $D_{\\mathrm{hidden}}$"],
    "accuracy": "Точность", "accuracy axis": "точность (16 384 задачи)", "clock": "часы $F(n - q)$",
    "waves": "4 крупнейшие волны $a/b$", "characters": "6 крупнейших характеров $a/b$", "update": "обновление (тысячи)",
    "scores share": "доля оценок $z_n$", "depend": "Как оценки $z_n = \\langle h_c, e(n) \\rangle$ кандидатов $n$ зависят от $a/b$", "share": "доля", "frequency": "частота $k$",
    "mirror": "частота $k$", "spectra": ["Влияние $a/b$ на оценки $z_n$: волны", "Влияние $a/b$ на оценки $z_n$: характеры"],
    "scores": "Оценки $z_n = \\langle h_c, e(n) \\rangle$ кандидатов $n$",  # the title over the spectra
}
VIEWS = [  # a row of where: the key of read, the basis, how many of its largest frequencies, the title
    ("quotient_at_b", "characters", 6, "Влияние $a/b$ на вектор на $b$: характеры"),
    ("quotient_at_c", "characters", 6, "Влияние $a/b$ на вектор на $c$: характеры"),
    ("quotient_at_c", "waves", 8, "Влияние $a/b$ на вектор на $c$: волны"),
    ("answer_at_c", "waves", 8, "Влияние $q$ на вектор на $c$: волны"),
]


def where(history):
    """A row a view: left, the spectrum of the influence after each step at the end; right, over
    training, the share of the whole vector in the view's largest frequencies after each step."""
    readings = history["readings"]
    thousands = [reading["update"] / 1000 for reading in readings]
    figure, axes = pyplot.subplots(len(VIEWS), 2, figsize=(two_bases.FIGURE_WIDTH, 8.6), sharex="col", layout="constrained")
    for (left, right), (key, basis, count, title) in zip(axes, VIEWS):
        two_bases.heat(left, readings[-1][key][basis], [-0.5, 8.5, 0.5, 48.5], WORDS["share"])
        left.set(title=title, ylabel=WORDS["frequency"])
        in_largest = [[explained * two_bases.top(shares, count) for explained, shares in zip(reading[key]["explained"], reading[key][basis])]
                      for reading in readings]  # [readings, 9]
        two_bases.heat(right, in_largest, [thousands[0], thousands[-1], -0.5, 8.5], WORDS["share"])
        right.set(title=title)
        right.set_yticks(range(9), two_bases.OUTPUT_NAMES)
    axes[-1, 0].set_xticks(range(9), two_bases.OUTPUT_NAMES, rotation=90)
    axes[-1, 1].set_xlabel(WORDS["update"])
    return figure


if __name__ == "__main__":
    run = Path(sys.argv[1]) if len(sys.argv) > 1 else two_bases.run_directory(two_bases.Configuration())
    history = json.loads((run / "history.json").read_text())
    output = two_bases.HERE.parent / "runs" / "python" / "article"
    output.mkdir(parents=True, exist_ok=True)
    two_bases.accuracy(history, WORDS).savefig(output / "accuracy.pdf")
    frequencies = two_bases.frequencies(history, WORDS)
    frequencies.suptitle(WORDS["scores"])
    frequencies.savefig(output / "frequencies.pdf")
    where(history).savefig(output / "where.pdf")
    pyplot.close("all")
    print(f"wrote {output}")
