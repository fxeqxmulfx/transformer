# %% [markdown]
# # Capri-Milli learns (a / b + c) mod 97 with weight decay, on pairs it never saw
#
# One seed of the hardest setting of the Field Notes note "With weight decay, Capri-Milli computes
# a / b + c on an additive clock": every triple of 500 random pairs (x = a / b, c) is held out, and
# the network has to answer them too. The model and the recipe are those of `recipe` in `../src`
# (Kernite), with BF16 products and FP32 masters; one update is one CUDA graph. The readings are in FP32.
#
# `uv run two_bases.py [--seed SEED] [--epochs EPOCHS] …` trains and writes `../runs/python/<label>/`:
# `history.json` and three figures: accuracy, frequencies, where. The `# %%` cells also open as a notebook.

# %%
import argparse
import functools
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from matplotlib import pyplot
from matplotlib.colors import PowerNorm
import torch
import torch.nn.functional as functional
from torch import nn

MODULUS, NONZERO = 97, 96  # the modulus, and the order of its multiplicative group
HALF = MODULUS * NONZERO * MODULUS // 2  # triples in each half: 451,632 of the 903,264 with b ≠ 0
POWERS_OF_5 = torch.tensor([pow(5, exponent, MODULUS) for exponent in range(NONZERO)])  # 5ⁿ mod 97: the nonzero x in the order of their exponent n = log x
OUTPUT_NAMES = ["table"] + [f"{sublayer}{layer}" for layer in range(1, 5) for sublayer in ("attention", "feed_forward")]  # the stream after the table and each write
HERE = Path(__file__).parent if "__file__" in globals() else Path.cwd()  # this directory, in a notebook too


@dataclass
class Configuration:
    seed: int = 0
    width: int = 128  # the residual stream
    heads: int = 4  # attention heads of 32
    feed_forward: int = 128  # SiLU units of each block
    layers: int = 4  # blocks
    batch: int = 2048  # triples an update, drawn from the training half with replacement
    epochs: int = 2000  # passes over the training half: 441,047 updates
    rate: float = 1e-2  # the peak learning rate of the WSD schedule
    decay: float = 1e-2  # AdamW decay of the table and matrices: a shrink of rate · decay = 10⁻⁴ an update at the peak
    hidden_pairs: int = 500  # pairs (x, c) whose 96 triples are all held out
    report_every: int = 1000  # updates between scores of 16,384 triples of each set
    read_every: int = 5000  # updates between readings of the bases on the whole table

    @property
    def updates(self) -> int:
        return math.ceil(self.epochs * HALF / self.batch)


# %% [markdown]
# ## The table and the split

# %%
@functools.cache
def table(device: str = "cpu"):
    """All 903,264 rows (a, b, c, q), q = a / b + c mod 97, ordered by a, b from 1, then c; and the
    pair x · 97 + c of each."""
    a, b, c = torch.meshgrid(torch.arange(MODULUS), torch.arange(1, MODULUS), torch.arange(MODULUS), indexing="ij")
    inverse = torch.tensor([pow(int(number), -1, MODULUS) if number else 0 for number in range(MODULUS)])
    quotient = a * inverse[b] % MODULUS  # the quotient a / b
    return torch.stack([a, b, c, (quotient + c) % MODULUS], -1).view(-1, 4).to(device), (quotient * MODULUS + c).view(-1).to(device)


def split(seed: int, hidden_pairs: int, device: str = "cpu"):
    """The training half, the other held-out triples and the hidden ones: every triple of
    `hidden_pairs` random pairs (x, c) is held out, and the rest are cut at random so that both
    halves keep 451,632."""
    rows, pair = table()
    generator = torch.Generator().manual_seed(seed)
    chosen = torch.zeros(MODULUS * MODULUS, dtype=torch.bool)  # the hidden pairs
    chosen[torch.randperm(MODULUS * MODULUS, generator=generator)[:hidden_pairs]] = True
    hidden = chosen[pair]  # the triples of the hidden pairs
    rest = rows[~hidden][torch.randperm(int((~hidden).sum()), generator=generator)]
    hidden = rows[hidden][torch.randperm(int(hidden.sum()), generator=generator)]  # shuffled, so that any prefix is a fair sample
    return rest[:HALF].to(device), rest[HALF:].to(device), hidden.to(device)


# %% [markdown]
# ## The model: Capri-Milli v2 (`../src/model.rs`)
#
# `x ← x + γ · RMSNorm(Out · attention(x))`, then `x ← x + γ · RMSNorm(Down · SiLU(Up · x))`,
# `γ = 1/√(2 · layers)`. Each head of Q and K gets RMSNorm (ε = 2⁻²³) and split-half LeRoPE with a
# learned log-frequency offset per band; SSMax scales query t by s · ln(t + e)/√head. The normalized
# table reads the tokens and scores the candidates; there is no final norm.

# %%
def root_mean_square_normalize(vectors, epsilon):
    return vectors * torch.rsqrt(vectors.square().mean(-1, keepdim=True) + epsilon)


def turn(vectors, cosine, sine):
    """Split-half rotary positions: band j of the first half turns with band j of the second."""
    first_half, second_half = vectors.chunk(2, -1)
    return torch.cat([first_half * cosine - second_half * sine, second_half * cosine + first_half * sine], -1)


class Milli(nn.Module):
    def __init__(self, configuration: Configuration):
        super().__init__()
        width, feed_forward, layers, heads = configuration.width, configuration.feed_forward, configuration.layers, configuration.heads
        head_width = width // heads
        normal = lambda *shape: nn.Parameter(torch.randn(*shape) / math.sqrt(shape[-1]))  # N(0, 1/fan-in)
        self.table = normal(MODULUS, width)  # a row per number: lookup and readout
        self.query_key_value = normal(layers, 3 * width, width)  # Q, K and V of each block, output by input
        self.output = normal(layers, width, width)  # attention's output
        self.up = normal(layers, feed_forward, width)
        self.down = normal(layers, width, feed_forward)  # N(0, 1/feed_forward)
        self.gain = nn.Parameter(torch.ones(layers, heads))  # SSMax's s of each block and head
        self.offset = nn.Parameter(torch.zeros(head_width // 2))  # LeRoPE's log-frequency offset of each band, shared
        self.register_buffer("base", 10000.0 ** (-2 * torch.arange(head_width // 2) / head_width))  # rotary frequency of each band
        self.register_buffer("scalable_softmax", torch.log(torch.arange(3) + math.e) / math.sqrt(head_width))  # ln(t + e)/√head

    def forward(self, tokens, keep=False):
        """The stream after the last block, [batch, positions, width]; with `keep`, after the table and
        every write, [2 · layers + 1, batch, positions, width]."""
        (batch, positions), (layers, heads) = tokens.shape, self.gain.shape
        gamma = (2 * layers) ** -0.5
        angle = torch.arange(positions, device=tokens.device)[:, None, None] * self.base * self.offset.exp()  # [positions, 1, bands]
        cosine, sine = angle.cos(), angle.sin()
        scale = self.scalable_softmax[:positions, None, None] * self.gain[:, None, :, None]  # SSMax of each block, position and head
        causal = torch.ones(positions, positions, dtype=torch.bool, device=tokens.device).tril()
        stream = root_mean_square_normalize(self.table, 1e-5)[tokens]
        states = [stream]
        for layer in range(layers):
            query, key, value = (stream @ self.query_key_value[layer].T).view(batch, positions, 3, heads, -1).unbind(2)  # [batch, positions, heads, head width] each
            query = turn(root_mean_square_normalize(query, 2**-23), cosine, sine) * scale[layer]
            key = turn(root_mean_square_normalize(key, 2**-23), cosine, sine)
            # Three positions: products and sums, which the compiler fuses, rather than tiny batched GEMMs.
            attention = (query[:, :, None] * key[:, None]).sum(-1).masked_fill(~causal[..., None], -torch.inf).softmax(2)  # [batch, query position, key position, heads]
            mix = (attention[..., None] * value[:, None]).sum(2)  # [batch, positions, heads, head width]
            stream = stream + gamma * root_mean_square_normalize(mix.reshape(batch, positions, -1) @ self.output[layer].T, 1e-5)
            states.append(stream)
            stream = stream + gamma * root_mean_square_normalize(functional.silu(stream @ self.up[layer].T) @ self.down[layer].T, 1e-5)
            states.append(stream)
        return torch.stack(states) if keep else stream

    def logits(self, rows):
        """The scores of the 97 candidates at the position of c, of rows (a, b, c, …)."""
        return self(rows[:, :3])[:, -1] @ root_mean_square_normalize(self.table, 1e-5).T


def load(path, configuration: Configuration) -> Milli:
    """A model with the FP32 weights that `recipe --save` of ../src writes: the table, then Q, K, V,
    Out, Up and Down of each block, the SSMax gains and the LeRoPE offsets."""
    model = Milli(configuration)
    width, feed_forward, layers, heads = configuration.width, configuration.feed_forward, configuration.layers, configuration.heads
    weights = torch.frombuffer(bytearray(Path(path).read_bytes()), dtype=torch.float32)
    sizes = [MODULUS * width] + [3 * width * width, width * width, feed_forward * width, width * feed_forward] * layers + [layers * heads, width // heads // 2]
    parts = iter(weights.split(sizes))
    with torch.no_grad():
        model.table.copy_(next(parts).view(MODULUS, width))
        for layer in range(layers):
            for matrix in (model.query_key_value, model.output, model.up, model.down):
                matrix[layer].copy_(next(parts).view_as(matrix[layer]))
        model.gain.copy_(next(parts).view(layers, heads))
        model.offset.copy_(next(parts))
    return model


# %% [markdown]
# ## The recipe: AdamW of `capri_milli_v2` on the WSD schedule

# %%
def optimizer(model: Milli, configuration: Configuration, learning_rate):
    """β = (0.9, 0.98), ε = 10⁻⁸; decay of the table and matrices alone; `learning_rate` a tensor the schedule sets."""
    decayed = [model.table, model.query_key_value, model.output, model.up, model.down]
    parameter_groups = [{"params": decayed, "weight_decay": configuration.decay}, {"params": [model.gain, model.offset], "weight_decay": 0.0}]
    return torch.optim.AdamW(parameter_groups, lr=learning_rate, betas=(0.9, 0.98), eps=1e-8, fused=True, capturable=True)


def warmup_stable_decay(step, updates: int):
    """The rate of update `step` (from 1) as a share of the peak: linear warmup over the first 1%,
    then 1, then a cosine to 0 over the last 10%, the last update included."""
    warmup_end, cooldown_start = max(int(0.01 * updates + 0.5), 1), updates - int(0.1 * updates + 0.5)
    cooldown = 0.5 * (1 + torch.cos(math.pi * (step - cooldown_start) / (updates - cooldown_start)))
    return torch.where(step > cooldown_start, cooldown, (step / warmup_end).clamp(max=1))


@torch.no_grad()
def score(model: Milli, rows, chunk_size=1 << 16):
    """The share of `rows` answered right and their mean loss."""
    right = loss = 0.0
    for chunk in rows.split(chunk_size):
        scores = model.logits(chunk)
        right += (scores.argmax(-1) == chunk[:, 3]).sum().item()
        loss += functional.cross_entropy(scores, chunk[:, 3], reduction="sum").item()
    return right / max(len(rows), 1), loss / max(len(rows), 1)


# %% [markdown]
# ## Reading the bases
#
# Waves ψₘ(x) = e^{2πi·m·x/97} are the coordinates of addition, characters χₖ(x) = e^{2πi·k·log x/96}
# those of multiplication. A function of x is read in both by FFT: over x for waves, over the exponent
# n = log x (x = 5ⁿ) for characters. Each frequency is folded with its mirror, 1 to 48.

# %%
def fold(share, period: int):
    """Shares of the frequencies 0 … period − 1 folded into 1 to 48: each frequency with period − frequency."""
    frequency = torch.arange(1, 49, device=share.device)
    mirror = (period - frequency) % period
    return share[..., frequency] + torch.where(mirror != frequency, share[..., mirror], 0)


def spectrum(values, period: int):
    """The shares of the centered energy of values [..., numbers, width], the numbers along dim −2, at the frequencies 1 to 48."""
    energy = torch.fft.fft(values - values.mean(-2, keepdim=True), dim=-2).abs().square().sum(-1)
    return fold(energy / energy.sum(-1, keepdim=True), period)


def through(scores):
    """How the scores [903,264, 97], rows in the order of `table`, depend on x = a / b: the shares
    of their centered mean square carried by each wave and character of x, and by the additive
    clock F(q − x − c), as `analyze` of `../src/analysis.rs` reads them."""
    scores = scores - scores.mean(-1, keepdim=True)
    total_energy = scores.square().sum()
    quotient = table(str(scores.device))[0][::MODULUS, 3]  # the quotient of each (a, b): its row with c = 0 has q = quotient
    mean_score = torch.zeros(MODULUS, MODULUS, MODULUS, device=scores.device).index_add_(0, quotient, scores.view(-1, MODULUS, MODULUS)) / NONZERO  # mean_score[quotient, c, candidate], the mean over (a, b)
    waves = fold(torch.fft.fft(mean_score, dim=0).abs().square().sum((1, 2)) * NONZERO / MODULUS / total_energy, MODULUS)
    characters = fold(torch.fft.fft(mean_score[POWERS_OF_5.to(scores.device)], dim=0).abs().square().sum((1, 2)) / total_energy, NONZERO)
    numbers = torch.arange(MODULUS, device=scores.device)
    candidate_at_distance = (numbers[:, None, None] + numbers[None, :, None] + numbers) % MODULUS  # the candidate quotient + c + distance of each quotient, c and distance
    score_at_distance = mean_score.gather(2, candidate_at_distance).mean((0, 1))  # F(distance): the mean centered score at that distance from the answer
    return {"waves": waves.tolist(), "characters": characters.tolist(), "clock": (len(scores) * score_at_distance.square().sum() / total_energy).item()}


@torch.no_grad()
def read(model: Milli):
    """Where the bases form: after the table and each write, the share of the stream that is a
    function of quotient = a / b at the position of b, and of quotient and of answer = quotient + c
    at the position of c, with the spectra of those functions; and how the scores depend on
    quotient. One pass over the whole table."""
    rows, device = table(str(model.table.device))[0], model.table.device
    tasks, outputs, width = len(rows), 2 * model.gain.shape[0] + 1, model.table.shape[1]
    sums = torch.zeros(3, outputs, MODULUS, width, dtype=torch.float64, device=device)  # summed by quotient at b, by quotient at c, by answer at c
    vector_sum = torch.zeros(2, outputs, width, dtype=torch.float64, device=device)  # summed at b and at c
    square_sum = torch.zeros(2, outputs, dtype=torch.float64, device=device)  # its squares summed at b and at c
    scores = []
    for chunk in rows.split(1 << 16):
        states = model(chunk[:, :3], keep=True)  # [outputs, task, 3, width]: a chunk sums in FP32, the totals in FP64
        quotient = (chunk[:, 3] - chunk[:, 2]) % MODULUS
        for group, (position, subgroup_of_task) in enumerate([(1, quotient), (2, quotient), (2, chunk[:, 3])]):
            sums[group] += torch.zeros(outputs, MODULUS, width, device=device).index_add_(1, subgroup_of_task, states[:, :, position]).double()
        vector_sum += states[:, :, 1:].sum(1).transpose(0, 1).double()
        square_sum += states[:, :, 1:].square().sum((1, 3)).T.double()
        scores.append(states[-1, :, -1] @ root_mean_square_normalize(model.table, 1e-5).T)
    means, position_of_group = sums / (tasks / MODULUS), [0, 1, 1]  # each subgroup has tasks / 97 tasks
    centered = means - (vector_sum / tasks)[position_of_group, :, None]
    explained = (tasks / MODULUS) * centered.square().sum((-2, -1)) / (square_sum - vector_sum.square().sum(-1) / tasks)[position_of_group]
    result = {key: {"explained": explained[group].tolist(), "waves": spectrum(means[group], MODULUS).tolist(),
                    "characters": spectrum(means[group][:, POWERS_OF_5.to(device)], NONZERO).tolist()}
              for group, key in enumerate(["quotient_at_b", "quotient_at_c", "answer_at_c"])}
    return result | through(torch.cat(scores))


# %% [markdown]
# ## Training: the whole update is one CUDA graph

# %%
def train(configuration: Configuration, log=print):
    """Trains one seed on the GPU; returns its scores every `report_every` updates, its readings every
    `read_every`, and the end."""
    device = "cuda"
    torch.manual_seed(configuration.seed)
    torch.set_float32_matmul_precision("high")
    seen, held, hidden = split(configuration.seed, configuration.hidden_pairs, device)
    sets = {"train": seen, "held": held, "hidden": hidden}
    model = Milli(configuration).to(device)
    learning_rate, step, loss_sum = (torch.zeros((), device=device) for _ in range(3))  # rate, update number, summed loss
    adamw = optimizer(model, configuration, learning_rate)

    def loss_of(rows):
        with torch.autocast("cuda", torch.bfloat16):  # BF16 products and activations, FP32 masters: the Kernite recipe
            scores = model.logits(rows)
        return functional.cross_entropy(scores.float(), rows[:, 3])

    loss_of = torch.compile(loss_of, fullgraph=True)

    def update():
        step.add_(1)
        learning_rate.copy_(configuration.rate * warmup_stable_decay(step, configuration.updates))
        rows = seen[torch.randint(0, HALF, (configuration.batch,), device=device)]
        loss = loss_of(rows)
        loss.backward()
        model.offset.grad.div_(model.offset.grad.norm().clamp(min=1))  # the offsets' gradient capped at norm 1
        adamw.step()
        adamw.zero_grad(set_to_none=False)
        loss_sum.add_(loss.detach())

    side_stream = torch.cuda.Stream()  # updates 1 to 3 run eagerly, on a side stream as capture requires
    side_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side_stream):
        for _ in range(3):
            update()
    torch.cuda.current_stream().wait_stream(side_stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        update()

    history = {"configuration": asdict(configuration), "scores": [], "readings": []}  # scores: update, then accuracy and loss of each set
    start = time.time()
    for update_number in range(4, configuration.updates + 1):
        graph.replay()
        if update_number % configuration.report_every == 0 or update_number == configuration.updates:
            measures = [value for rows in sets.values() for value in score(model, rows[:16384])]
            history["scores"].append([update_number, *measures])
            log(f"{update_number:7d} rate {learning_rate.item():.2e} loss {loss_sum.item() / configuration.report_every:.4f}"
                f" train {measures[0]:.4f} held {measures[2]:.4f} hidden {measures[4]:.4f} ({measures[5]:.2f}) {time.time() - start:.0f}s")
            loss_sum.zero_()
        if update_number % configuration.read_every == 0 or update_number == configuration.updates:
            history["readings"].append({"update": update_number, **read(model)})
    history["seconds"] = time.time() - start
    history["end"] = {name: score(model, rows) for name, rows in sets.items()}
    log(f"end {history['end']} clock {history['readings'][-1]['clock']:.3f} in {history['seconds']:.0f}s")
    return history


# %% [markdown]
# ## Figures

# %%
pyplot.rcParams.update({"font.size": 8, "axes.titlesize": 9, "legend.fontsize": 7, "pdf.fonttype": 42, "image.interpolation": "none",
                        "axes.prop_cycle": pyplot.cycler(color=["0", "0.5", "0.2"], linestyle=["-", "--", ":"]), "lines.linewidth": 1.3})  # for black-and-white print
FIGURE_WIDTH = 6.7  # inches: the text of an A4 page with 2 cm margins
top = lambda shares, count: sum(sorted(shares)[-count:])  # the share of the `count` largest frequencies
LABELS = {  # the words of the figures; a report in another language passes its own
    "sets": ["training half", "other held-out triples", "hidden pairs"], "accuracy": "Accuracy",
    "accuracy axis": "accuracy (16,384 triples)", "clock": "additive clock $F(q - x - c)$", "waves": "4 largest waves of $x$",
    "characters": "6 largest characters of $x$", "update": "update (thousands)", "scores share": "share of the scores",
    "depend": "How the scores depend on $x$", "share": "share", "frequency": "frequency", "mirror": "frequency (with its mirror)",
    "spectra": ["The scores: waves of $x$", "The scores: characters of $x$"],
    "end": ["End, at $b$: characters of $x$", "End, at $c$: waves of $x$", "End, at $c$: waves of $s = x + c$"],
    "over": ["Over training: 6 largest characters of $x$", "Over training: 8 largest waves of $x$",
             "Over training: 8 largest waves of $s = x + c$"],
}


def heat(axis, data, extent, label, colormap="Greys", **options):
    """A heatmap of data [columns, rows] with its colour bar: white for 0, black for the largest."""
    axis.figure.colorbar(axis.imshow(torch.tensor(data).T, aspect="auto", origin="lower", extent=extent, cmap=colormap, **options), ax=axis, label=label)


def accuracy(history, words=LABELS):
    """The accuracy of the three sets, and the shares of the scores that the clock, waves and characters carry."""
    scores, readings = torch.tensor(history["scores"]), history["readings"]
    thousands = [reading["update"] / 1000 for reading in readings]  # thousands of updates
    figure, (upper, lower) = pyplot.subplots(2, 1, figsize=(FIGURE_WIDTH, 5), sharex=True, layout="constrained")
    for index, name in enumerate(words["sets"]):
        upper.plot(scores[:, 0] / 1000, scores[:, 1 + 2 * index], label=name)
    upper.set(ylabel=words["accuracy axis"], title=words["accuracy"])
    upper.legend()
    lower.plot(thousands, [reading["clock"] for reading in readings], label=words["clock"])
    lower.plot(thousands, [top(reading["waves"], 4) for reading in readings], label=words["waves"])
    lower.plot(thousands, [top(reading["characters"], 6) for reading in readings], label=words["characters"])
    lower.set(xlabel=words["update"], ylabel=words["scores share"], title=words["depend"])
    lower.legend()
    return figure


def frequencies(history, words=LABELS):
    """Every wave and every character of x in the scores, over training."""
    readings = history["readings"]
    thousands = [reading["update"] / 1000 for reading in readings]
    figure, axes = pyplot.subplots(1, 2, figsize=(FIGURE_WIDTH, 2.6), sharey=True, layout="constrained")
    for axis, key, title in zip(axes, ["waves", "characters"], words["spectra"]):
        heat(axis, [reading[key] for reading in readings], [thousands[0], thousands[-1], 0.5, 48.5], words["share"], norm=PowerNorm(0.5))  # a square-root scale shows the small shares
        axis.set(xlabel=words["update"], title=title)
    axes[0].set_ylabel(words["mirror"])
    return figure


def where(history, words=LABELS):
    """Where the bases form: a row a view (characters of x at b, waves of x at c, waves of s = x + c at c);
    left, the spectrum after each write at the end; right, over training, the share of the stream in its largest terms."""
    readings = history["readings"]
    thousands = [reading["update"] / 1000 for reading in readings]
    views = [("quotient_at_b", "characters", 6), ("quotient_at_c", "waves", 8), ("answer_at_c", "waves", 8)]
    figure, axes = pyplot.subplots(3, 2, figsize=(FIGURE_WIDTH, 7.5), layout="constrained")
    for (left, right), (key, basis, count), end, over in zip(axes, views, words["end"], words["over"]):
        heat(left, readings[-1][key][basis], [-0.5, 8.5, 0.5, 48.5], words["share"])
        left.set(title=end, ylabel=words["frequency"])
        left.set_xticks(range(9), OUTPUT_NAMES, rotation=90)
        in_largest = [[explained * top(shares, count) for explained, shares in zip(reading[key]["explained"], reading[key][basis])]
                      for reading in readings]  # [readings, 9]
        heat(right, in_largest, [thousands[0], thousands[-1], -0.5, 8.5], words["share"])
        right.set(title=over, xlabel=words["update"])
        right.set_yticks(range(9), OUTPUT_NAMES)
    return figure


def plot(history, directory: Path):
    """accuracy.png, frequencies.png and where.png of a run."""
    for draw in (accuracy, frequencies, where):
        draw(history).savefig(directory / f"{draw.__name__}.png", dpi=200)
    pyplot.close("all")


def run_directory(configuration: Configuration) -> Path:
    """Where a run of `configuration` keeps its history, figures and report."""
    label = (f"seed{configuration.seed}-rate{configuration.rate:g}-decay{configuration.decay:g}"
             f"-hidden{configuration.hidden_pairs}-epochs{configuration.epochs}")
    return HERE.parent / "runs" / "python" / label

# %%
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Trains one seed and writes its history and figures.")
    for name, value in asdict(Configuration()).items():
        parser.add_argument(f"--{name}", type=type(value), default=value)
    configuration = Configuration(**vars(parser.parse_known_args()[0]))
    directory = run_directory(configuration)
    directory.mkdir(parents=True, exist_ok=True)
    history = train(configuration)
    (directory / "history.json").write_text(json.dumps(history))
    plot(history, directory)
    print(f"wrote {directory}")
