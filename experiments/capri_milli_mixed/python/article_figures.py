"""The figures of the article in its words and notation, in Russian for article.ru.md and in English
for article.en.md: accuracy, frequencies and where of a run, as PDF in ../runs/python/article/<language>/;
where has a row more than that of two_bases.py, the characters of a/b at c. `uv run article_figures.py
[RUN]`; RUN is by default the run of the default configuration, seed 0 of the hardest setting, which
`uv run two_bases.py` trains."""
import json
import sys
from pathlib import Path

from matplotlib import pyplot

import two_bases

WORDS = {  # the article calls the triples tasks and the answer q, and writes the quotient a/b and the scores z_n
    "ru": {
        "sets": ["обучение $D_{\\mathrm{train}}$", "отложенные $D_{\\mathrm{held}}$", "скрытые $D_{\\mathrm{hidden}}$"],
        "accuracy": "Точность", "accuracy axis": "точность (16 384 задачи)", "clock": "часы $F(n - q)$",
        "waves": "4 крупнейшие волны $a/b$", "characters": "6 крупнейших характеров $a/b$", "update": "обновление (тысячи)",
        "scores share": "доля оценок $z_n$", "depend": "Как оценки $z_n = \\langle h_c, e(n) \\rangle$ кандидатов $n$ зависят от $a/b$",
        "share": "доля", "frequency": "частота $k$", "mirror": "частота $k$",
        "spectra": ["Влияние $a/b$ на оценки $z_n$: волны", "Влияние $a/b$ на оценки $z_n$: характеры"],
        "scores": "Оценки $z_n = \\langle h_c, e(n) \\rangle$ кандидатов $n$",  # the title over the spectra
        "views": ["Влияние $a/b$ на вектор на $b$: характеры", "Влияние $a/b$ на вектор на $c$: характеры",
                  "Влияние $a/b$ на вектор на $c$: волны", "Влияние $q$ на вектор на $c$: волны"],
    },
    "en": {
        "sets": ["training $D_{\\mathrm{train}}$", "held out $D_{\\mathrm{held}}$", "hidden $D_{\\mathrm{hidden}}$"],
        "accuracy": "Accuracy", "accuracy axis": "accuracy (16,384 tasks)", "clock": "clock $F(n - q)$",
        "waves": "4 largest waves of $a/b$", "characters": "6 largest characters of $a/b$", "update": "update (thousands)",
        "scores share": "share of the scores $z_n$", "depend": "How the scores $z_n = \\langle h_c, e(n) \\rangle$ of the candidates $n$ depend on $a/b$",
        "share": "share", "frequency": "frequency $k$", "mirror": "frequency $k$",
        "spectra": ["Influence of $a/b$ on the scores $z_n$: waves", "Influence of $a/b$ on the scores $z_n$: characters"],
        "scores": "Scores $z_n = \\langle h_c, e(n) \\rangle$ of the candidates $n$",
        "views": ["Influence of $a/b$ at $b$: characters", "Influence of $a/b$ at $c$: characters",
                  "Influence of $a/b$ at $c$: waves", "Influence of $q$ at $c$: waves"],
    },
}
VIEWS = [  # a row of where: the key of read, the basis and how many of its largest frequencies; its title is in WORDS
    ("quotient_at_b", "characters", 6),
    ("quotient_at_c", "characters", 6),
    ("quotient_at_c", "waves", 8),
    ("answer_at_c", "waves", 8),
]


def where(history, words):
    """A row a view: left, the spectrum of the influence after each step at the end; right, over
    training, the share of the whole vector in the view's largest frequencies after each step."""
    readings = history["readings"]
    thousands = [reading["update"] / 1000 for reading in readings]
    figure, axes = pyplot.subplots(len(VIEWS), 2, figsize=(two_bases.FIGURE_WIDTH, 8.6), sharex="col", layout="constrained")
    for (left, right), (key, basis, count), title in zip(axes, VIEWS, words["views"]):
        two_bases.heat(left, readings[-1][key][basis], [-0.5, 8.5, 0.5, 48.5], words["share"])
        left.set(title=title, ylabel=words["frequency"])
        in_largest = [[explained * two_bases.top(shares, count) for explained, shares in zip(reading[key]["explained"], reading[key][basis])]
                      for reading in readings]  # [readings, 9]
        two_bases.heat(right, in_largest, [thousands[0], thousands[-1], -0.5, 8.5], words["share"])
        right.set(title=title)
        right.set_yticks(range(9), two_bases.OUTPUT_NAMES)
    axes[-1, 0].set_xticks(range(9), two_bases.OUTPUT_NAMES, rotation=90)
    axes[-1, 1].set_xlabel(words["update"])
    return figure


if __name__ == "__main__":
    run = Path(sys.argv[1]) if len(sys.argv) > 1 else two_bases.run_directory(two_bases.Configuration())
    history = json.loads((run / "history.json").read_text())
    article = two_bases.HERE.parent / "runs" / "python" / "article"
    for language, words in WORDS.items():
        output = article / language
        output.mkdir(parents=True, exist_ok=True)
        two_bases.accuracy(history, words).savefig(output / "accuracy.pdf")
        frequencies = two_bases.frequencies(history, words)
        frequencies.suptitle(words["scores"])
        frequencies.savefig(output / "frequencies.pdf")
        where(history, words).savefig(output / "where.pdf")
        pyplot.close("all")
    print(f"wrote {article}")
