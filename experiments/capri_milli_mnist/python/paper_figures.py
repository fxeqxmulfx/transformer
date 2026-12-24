"""The figures and tables of the paper (`../paper`) that the runs give, written to `../paper/figures`: the training
curves of the smallest model of 99% and of its PyTorch replica, the replica's validation accuracy, test digits as the
smallest model reads them, its learned frequencies and gains, and the Rust program's drawing sheets.

    uv run paper_figures.py
"""

import math
import shutil
from pathlib import Path

import torch

import capri_milli_mnist as program

HERE = Path(__file__).parent
RUNS = HERE.parent / "runs"
SMALLEST = RUNS / "w128-d3-f128-u30000-wd0.1-lr0.003"
REPLICA = RUNS / "python-depth3-feedforward128-updates30000"
FIGURES = HERE.parent / "paper" / "figures"
SHOWN = 24


def fields(line: str) -> dict[str, str]:
    return dict(part.split("=", 1) for part in line.split() if "=" in part)


def write_table(path: Path, header: str, rows: list[tuple]) -> None:
    path.write_text(header + "\n" + "".join(" ".join(f"{value:.6g}" for value in row) + "\n" for row in rows))


def curves() -> None:
    """Per update: the digit's cross-entropy after the image, the image's nats after nothing and after its digit,
    and the digit's cross-entropy before the image, which can do no better than ln 10."""
    header = "update digit image given prior"
    rows = []
    targets = program.ROWS - 1
    for line in (SMALLEST / "train.log").read_text().splitlines():
        if line.startswith("step="):
            values = fields(line)
            rows.append((
                int(values["step"]), float(values["digit_ce"]), float(values["image_ce"]) * targets,
                float(values["given_image_ce"]) * targets, float(values["prior_digit_ce"]),
            ))  # fmt: skip
    write_table(FIGURES / "curve-rust.dat", header, rows)
    rows, accuracy = [], []
    for line in (REPLICA / "train.log").read_text().splitlines():
        values = fields(line)
        if line.startswith("update "):
            rows.append((
                int(values["update"]), float(values["digit_cross_entropy"]), float(values["image_nats"]),
                float(values["given_image_nats"]), float(values["prior_digit_cross_entropy"]),
            ))  # fmt: skip
        elif line.startswith("validation ") and "update" in values:
            accuracy.append((int(values["update"]), 100 * float(values["accuracy"])))
    write_table(FIGURES / "curve-python.dat", header, rows)
    write_table(FIGURES / "accuracy-python.dat", "update accuracy", accuracy)


def cells(name: str, images: torch.Tensor, labels: list[int], reads: list[int], probabilities: list[float]) -> str:
    """Table cells of digits: each image's PNG, its label, the digit read and that digit's probability."""
    lines = []
    for index, image in enumerate(images):
        path = FIGURES / f"{name}-{index:02d}.png"
        program.write_png(path, (image.view(program.SIDE, program.SIDE) * 255).cpu())
        lines.append(rf"\digitcell{{figures/{path.name}}}{{{labels[index]}}}{{{reads[index]}}}{{{probabilities[index]:.1f}}}")
    rows = [" & ".join(lines[start : start + 12]) + r" \\" for start in range(0, len(lines), 12)]
    return "\n".join(rows) + "\n"


def reading(model: program.CapriMilli, device: torch.device) -> None:
    """The first test digits and the first the model misreads, with what it reads."""
    test = program.splits(HERE.parent / "data", device)["test"]
    probabilities = program.recognize(model, test.pixels).exp()
    reads = probabilities.argmax(1)
    shown = torch.arange(SHOWN, device=device)
    wrong = (reads != test.labels).nonzero().view(-1)
    for name, chosen in (("reading", shown), ("misread", wrong[:SHOWN])):
        images = program.row_by_row(test.pixels[chosen])
        best = probabilities[chosen].max(1).values
        text = cells(name, images, test.labels[chosen].tolist(), reads[chosen].tolist(), (100 * best).tolist())
        (FIGURES / f"{name}.tex").write_text(text)
    summary = rf"\newcommand{{\misreadcount}}{{{wrong.numel()}}}" + "\n"
    (FIGURES / "misread-count.tex").write_text(summary)


def frequencies(models: dict[str, program.CapriMilli]) -> None:
    """Of each band: its axis, its first frequency exp(base_j), and the learned exp(δ_j + base_j) of each model, in
    radians a pixel; and the gains κ of each block's heads. The numbers go through siunitx's num command, so that
    each language's paper sets them in its own convention."""
    rows = []
    first = next(iter(models.values()))
    for band in range(program.BANDS):
        axis = "y" if band % 2 == 0 else "x"
        start = math.exp(first.base[band].item())
        learned = [math.exp(model.delta[band].item() + model.base[band].item()) for model in models.values()]
        rows.append(rf"{band} & ${axis}$ & \num{{{start:.4f}}} & " + " & ".join(rf"\num{{{value:.4f}}}" for value in learned) + r" \\")
    (FIGURES / "frequencies.tex").write_text("\n".join(rows) + "\n")
    rows = []
    for name, model in models.items():
        for block in range(model.depth):
            gains = model.gain[block].detach().float().cpu()
            values = " & ".join(rf"\num{{{value:.2f}}}" for value in gains.tolist())
            rows.append(f"{name} & {block + 1} & {values} \\\\")
    (FIGURES / "gains.tex").write_text("\n".join(rows) + "\n")


def replica() -> None:
    """The replica's results as macros of plain numbers, from its logs: the end of its training (train.log), the Rust
    program's evaluation of its checkpoint (rust-eval.log) and its guided drawings, read also by the Rust-trained model
    (draw-guided.log)."""
    end, last = {}, {}
    for line in (REPLICA / "train.log").read_text().splitlines():
        values = fields(line)
        if line.startswith(("validation ", "test ")) and "update" not in values:
            end[line.split()[0]] = values
        elif line.startswith("update "):
            last = values
    rust = {}
    for line in (REPLICA / "rust-eval.log").read_text().splitlines():
        values = fields(line)
        if "split" in values:
            rust[values["split"]] = values
    drawn = next(
        fields(line) for line in (REPLICA / "draw-guided.log").read_text().splitlines() if line.startswith("drawings ")
    )

    def percent(value: str) -> str:
        return f"{100 * float(value):.2f}"

    macros = {
        "ReplicaValidation": percent(end["validation"]["accuracy"]),
        "ReplicaTest": percent(end["test"]["accuracy"]),
        "ReplicaTestDigit": f"{float(end['test']['digit_cross_entropy']):.4f}",
        "ReplicaTestImage": f"{float(end['test']['image_nats']):.1f}",
        "ReplicaTestGiven": f"{float(end['test']['given_image_nats']):.1f}",
        "ReplicaMinutes": f"{float(last['seconds']) / 60:.1f}",
        "ReplicaRate": f"{float(last['images_per_second']):.0f}",
        "ReplicaUpdateSeconds": f"{float(last['seconds']) / float(last['update']):.4f}",
        "ReplicaRustValidation": percent(rust["validation"]["accuracy"]),
        "ReplicaRustTest": percent(rust["test"]["accuracy"]),
        "ReplicaDrawSelf": drawn["read_as_asked"],
        "ReplicaDrawJudge": drawn["judge_read_as_asked"],
        "ReplicaDrawLog": f"{float(drawn['mean_log_probability']):.2f}",
    }
    (FIGURES / "replica.tex").write_text("".join(rf"\newcommand{{\{name}}}{{{value}}}" + "\n" for name, value in macros.items()))


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    device = program.device_of()
    curves()
    replica()
    smallest_model = program.load_model(SMALLEST / "model.bin", device)
    replica_model = program.load_model(REPLICA / "model.bin", device)
    reading(smallest_model, device)
    frequencies({"Rust": smallest_model, "PyTorch": replica_model})
    for name in ("drawings-seed17.png", "drawings-seed17-t1-g2.png", "misread-seed17.png", "misread-seed17-t1-g2.png"):
        shutil.copy(SMALLEST / name, FIGURES / f"smallest-{name}")
    for path in REPLICA.glob("drawings-python-*.png"):
        shutil.copy(path, FIGURES / f"replica-{path.name}")
    print(f"figures={FIGURES}")


if __name__ == "__main__":
    main()
