# %% [markdown]
# # Capri-Milli learns (a / b + c) mod 97 with weight decay, on pairs it never saw
#
# One seed of the hardest setting of the Field Notes note "With weight decay, Capri-Milli computes
# a / b + c on an additive clock": every triple of 500 random pairs (x = a / b, c) is held out, and
# the network has to answer them too. The model and the recipe are those of `recipe` in `../src`
# (Kernite), with BF16 products and FP32 masters; one update is one CUDA graph. The readings are in FP32.
#
# `uv run two_bases.py [--seed S] [--epochs E] …` trains and writes `../runs/python/<label>/`:
# `history.json` and three figures: accuracy, frequencies, where. The `# %%` cells also open as a notebook.

# %%
import argparse
import functools
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import torch
import torch.nn.functional as F
from torch import nn

P, N = 97, 96  # the modulus, and the order of its multiplicative group
HALF = P * N * P // 2  # triples in each half: 451,632 of the 903,264 with b ≠ 0
POWER = torch.tensor([pow(5, n, P) for n in range(N)])  # 5ⁿ mod 97: the nonzero x in the order of their notch n = log x
STATES = ["table"] + [f"{w}{l}" for l in range(1, 5) for w in ("attn", "ffn")]  # the stream after the table and each write
HERE = Path(__file__).parent if "__file__" in globals() else Path.cwd()  # this directory, in a notebook too


@dataclass
class Config:
    seed: int = 0
    width: int = 128  # the residual stream
    heads: int = 4  # attention heads of 32
    ffn: int = 128  # SiLU units of each block
    layers: int = 4  # blocks
    batch: int = 2048  # triples an update, drawn from the training half with replacement
    epochs: int = 2000  # passes over the training half: 441,047 updates
    rate: float = 1e-2  # the peak learning rate of the WSD schedule
    decay: float = 1e-2  # AdamW decay of the table and matrices: a shrink of rate · decay = 10⁻⁴ an update at the peak
    hide: int = 500  # pairs (x, c) whose 96 triples are all held out
    report: int = 1000  # updates between scores of 16,384 triples of each set
    read: int = 5000  # updates between readings of the bases on the whole table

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
    a, b, c = torch.meshgrid(torch.arange(P), torch.arange(1, P), torch.arange(P), indexing="ij")
    x = a * torch.tensor([pow(int(v), -1, P) if v else 0 for v in range(P)])[b] % P  # the quotient a / b
    return torch.stack([a, b, c, (x + c) % P], -1).view(-1, 4).to(device), (x * P + c).view(-1).to(device)


def split(seed: int, hide: int, device: str = "cpu"):
    """The training half, the other held-out triples and the hidden ones: every triple of `hide`
    random pairs (x, c) is held out, and the rest are cut at random so that both halves keep 451,632."""
    rows, pair = table()
    g = torch.Generator().manual_seed(seed)
    chosen = torch.zeros(P * P, dtype=torch.bool)  # the hidden pairs
    chosen[torch.randperm(P * P, generator=g)[:hide]] = True
    hidden = chosen[pair]  # the triples of the hidden pairs
    rest = rows[~hidden][torch.randperm(int((~hidden).sum()), generator=g)]
    hidden = rows[hidden][torch.randperm(int(hidden.sum()), generator=g)]  # shuffled, so that any prefix is a fair sample
    return rest[:HALF].to(device), rest[HALF:].to(device), hidden.to(device)


# %% [markdown]
# ## The model: Capri-Milli v2 (`../src/model.rs`)
#
# `x ← x + γ · RMSNorm(Out · attention(x))`, then `x ← x + γ · RMSNorm(Down · SiLU(Up · x))`,
# `γ = 1/√(2 · layers)`. Each head of Q and K gets RMSNorm (ε = 2⁻²³) and split-half LeRoPE with a
# learned log-frequency offset per band; SSMax scales query t by s · ln(t + e)/√head. The normalized
# table reads the tokens and scores the candidates; there is no final norm.

# %%
def rms(x, eps):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


def turn(x, cos, sin):
    """Split-half rotary positions: band j of the first half turns with band j of the second."""
    u, v = x.chunk(2, -1)
    return torch.cat([u * cos - v * sin, v * cos + u * sin], -1)


class Milli(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        d, f, L, H = cfg.width, cfg.ffn, cfg.layers, cfg.heads
        hd = d // H  # the width of a head
        normal = lambda *shape: nn.Parameter(torch.randn(*shape) / math.sqrt(shape[-1]))  # N(0, 1/fan-in)
        self.table = normal(P, d)  # a row per number: lookup and readout
        self.qkv = normal(L, 3 * d, d)  # Q, K and V of each block, output by input
        self.out = normal(L, d, d)  # attention's output
        self.up = normal(L, f, d)
        self.down = normal(L, d, f)  # N(0, 1/ffn)
        self.gain = nn.Parameter(torch.ones(L, H))  # SSMax's s of each block and head
        self.offset = nn.Parameter(torch.zeros(hd // 2))  # LeRoPE's log-frequency offset of each band, shared
        self.register_buffer("base", 10000.0 ** (-2 * torch.arange(hd // 2) / hd))  # rotary frequency of each band
        self.register_buffer("ssmax", torch.log(torch.arange(3) + math.e) / math.sqrt(hd))  # ln(t + e)/√head

    def forward(self, tokens, keep=False):
        """The stream after the last block, [B, T, d]; with `keep`, after the table and every write, [2L + 1, B, T, d]."""
        (B, T), (L, H) = tokens.shape, self.gain.shape
        gamma = (2 * L) ** -0.5
        angle = torch.arange(T, device=tokens.device)[:, None, None] * self.base * self.offset.exp()  # [T, 1, bands]
        cos, sin = angle.cos(), angle.sin()
        scale = self.ssmax[:T, None, None] * self.gain[:, None, :, None]  # SSMax of each block, position and head
        causal = torch.ones(T, T, dtype=torch.bool, device=tokens.device).tril()
        x = rms(self.table, 1e-5)[tokens]
        states = [x]
        for l in range(L):
            q, k, v = (x @ self.qkv[l].T).view(B, T, 3, H, -1).unbind(2)  # [B, T, H, head] each
            q = turn(rms(q, 2**-23), cos, sin) * scale[l]
            k = turn(rms(k, 2**-23), cos, sin)
            # Three positions: products and sums, which the compiler fuses, rather than tiny batched GEMMs.
            p = (q[:, :, None] * k[:, None]).sum(-1).masked_fill(~causal[..., None], -torch.inf).softmax(2)  # [B, t, u, H]
            mix = (p[..., None] * v[:, None]).sum(2)  # [B, T, H, head]
            x = x + gamma * rms(mix.reshape(B, T, -1) @ self.out[l].T, 1e-5)
            states.append(x)
            x = x + gamma * rms(F.silu(x @ self.up[l].T) @ self.down[l].T, 1e-5)
            states.append(x)
        return torch.stack(states) if keep else x

    def logits(self, rows):
        """The scores of the 97 candidates at the position of c, of rows (a, b, c, …)."""
        return self(rows[:, :3])[:, -1] @ rms(self.table, 1e-5).T


def load(path, cfg: Config) -> Milli:
    """A model with the FP32 weights that `recipe --save` of ../src writes: the table, then Q, K, V,
    Out, Up and Down of each block, the SSMax gains and the LeRoPE offsets."""
    model, (d, f, L, H) = Milli(cfg), (cfg.width, cfg.ffn, cfg.layers, cfg.heads)
    w = torch.frombuffer(bytearray(Path(path).read_bytes()), dtype=torch.float32)
    parts = iter(w.split([P * d] + [3 * d * d, d * d, f * d, d * f] * L + [L * H, d // H // 2]))
    with torch.no_grad():
        model.table.copy_(next(parts).view(P, d))
        for l in range(L):
            for m in (model.qkv, model.out, model.up, model.down):
                m[l].copy_(next(parts).view_as(m[l]))
        model.gain.copy_(next(parts).view(L, H))
        model.offset.copy_(next(parts))
    return model


# %% [markdown]
# ## The recipe: AdamW of `capri_milli_v2` on the WSD schedule

# %%
def optimizer(model: Milli, cfg: Config, lr):
    """β = (0.9, 0.98), ε = 10⁻⁸; decay of the table and matrices alone; `lr` a tensor the schedule sets."""
    decayed = [model.table, model.qkv, model.out, model.up, model.down]
    groups = [{"params": decayed, "weight_decay": cfg.decay}, {"params": [model.gain, model.offset], "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.98), eps=1e-8, fused=True, capturable=True)


def wsd(step, updates: int):
    """The rate of update `step` (from 1) as a share of the peak: linear warmup over the first 1%,
    then 1, then a cosine to 0 over the last 10%, the last update included."""
    warm, cool = max(int(0.01 * updates + 0.5), 1), updates - int(0.1 * updates + 0.5)
    down = 0.5 * (1 + torch.cos(math.pi * (step - cool) / (updates - cool)))
    return torch.where(step > cool, down, (step / warm).clamp(max=1))


@torch.no_grad()
def score(model: Milli, rows, chunk=1 << 16):
    """The share of `rows` answered right and their mean loss."""
    right = loss = 0.0
    for r in rows.split(chunk):
        z = model.logits(r)
        right += (z.argmax(-1) == r[:, 3]).sum().item()
        loss += F.cross_entropy(z, r[:, 3], reduction="sum").item()
    return right / max(len(rows), 1), loss / max(len(rows), 1)


# %% [markdown]
# ## Reading the bases
#
# Waves ψₘ(x) = e^{2πi·m·x/97} are the coordinates of addition, characters χₖ(x) = e^{2πi·k·log x/96}
# those of multiplication. A function of x is read in both by FFT: over x for waves, over the notch
# n = log x (x = 5ⁿ) for characters. Each frequency is folded with its mirror, 1 to 48.

# %%
def fold(share, period: int):
    """Shares of the frequencies 0 … period − 1 folded into 1 to 48: k with period − k."""
    k = torch.arange(1, 49, device=share.device)
    mirror = (period - k) % period
    return share[..., k] + torch.where(mirror != k, share[..., mirror], 0)


def spectrum(g, period: int):
    """The shares of the centered power of g [..., v, d], v along dim −2, at the frequencies 1 to 48."""
    power = torch.fft.fft(g - g.mean(-2, keepdim=True), dim=-2).abs().square().sum(-1)
    return fold(power / power.sum(-1, keepdim=True), period)


def through(z):
    """How the scores z [903,264, 97], rows in the order of `table`, depend on x = a / b: the shares
    of their centered mean square carried by each wave and character of x, and by the additive
    clock F(q − x − c), as `analyze` of `../src/analysis.rs` reads them."""
    z = z - z.mean(-1, keepdim=True)
    total = z.square().sum()
    x = table(str(z.device))[0][::P, 3]  # the quotient of each pair (a, b)
    G = torch.zeros(P, P, P, device=z.device).index_add_(0, x, z.view(-1, P, P)) / N  # G[x, c, q], the mean over (a, b)
    waves = fold(torch.fft.fft(G, dim=0).abs().square().sum((1, 2)) * N / P / total, P)
    characters = fold(torch.fft.fft(G[POWER.to(z.device)], dim=0).abs().square().sum((1, 2)) / total, N)
    s = torch.arange(P, device=z.device)
    t = (s[:, None, None] + s[None, :, None] + s) % P  # candidate x + c + t of each x, c and t
    clock = G.gather(2, t).mean((0, 1))  # F(t): the mean centered score at distance t from the answer
    return {"waves": waves.tolist(), "characters": characters.tolist(), "clock": (len(z) * clock.square().sum() / total).item()}


@torch.no_grad()
def read(model: Milli):
    """Where the bases form: after the table and each write, the share of the stream that is a
    function of x = a / b at the position of b, and of x and of s = x + c at the position of c, with
    the spectra of those functions; and how the scores depend on x. One pass over the whole table."""
    rows, dev = table(str(model.table.device))[0], model.table.device
    n, S, d = len(rows), 2 * model.gain.shape[0] + 1, model.table.shape[1]  # triples, states, width
    sums = torch.zeros(3, S, P, d, dtype=torch.float64, device=dev)  # the stream summed by x at b, by x at c, by s at c
    first = torch.zeros(2, S, d, dtype=torch.float64, device=dev)  # summed at b and at c
    second = torch.zeros(2, S, dtype=torch.float64, device=dev)  # its squares summed at b and at c
    z = []
    for r in rows.split(1 << 16):
        h = model(r[:, :3], keep=True)  # [S, B, 3, d]: a chunk sums in FP32, the totals in FP64
        x = (r[:, 3] - r[:, 2]) % P
        for i, (t, v) in enumerate([(1, x), (2, x), (2, r[:, 3])]):
            sums[i] += torch.zeros(S, P, d, device=dev).index_add_(1, v, h[:, :, t]).double()
        first += h[:, :, 1:].sum(1).transpose(0, 1).double()
        second += h[:, :, 1:].square().sum((1, 3)).T.double()
        z.append(h[-1, :, -1] @ rms(model.table, 1e-5).T)
    means, at = sums / (n / P), [0, 1, 1]  # each value of x and of s has n / 97 triples; at: the position of each
    centered = means - (first / n)[at, :, None]
    explained = (n / P) * centered.square().sum((-2, -1)) / (second - first.square().sum(-1) / n)[at]
    states = {key: {"explained": explained[i].tolist(), "waves": spectrum(means[i], P).tolist(),
                  "characters": spectrum(means[i][:, POWER.to(dev)], N).tolist()} for i, key in enumerate(["bx", "cx", "cs"])}
    return states | through(torch.cat(z))


# %% [markdown]
# ## Training: the whole update is one CUDA graph

# %%
def train(cfg: Config, log=print):
    """Trains one seed on the GPU; returns its scores every `report` updates, its readings every `read`, and the end."""
    dev = "cuda"
    torch.manual_seed(cfg.seed)
    torch.set_float32_matmul_precision("high")
    seen, held, hidden = split(cfg.seed, cfg.hide, dev)
    sets = {"train": seen, "held": held, "hidden": hidden}
    model = Milli(cfg).to(dev)
    lr, step, total = (torch.zeros((), device=dev) for _ in range(3))  # rate, update number, summed loss
    opt = optimizer(model, cfg, lr)

    def loss_of(rows):
        with torch.autocast("cuda", torch.bfloat16):  # BF16 products and activations, FP32 masters: the Kernite recipe
            z = model.logits(rows)
        return F.cross_entropy(z.float(), rows[:, 3])

    loss_of = torch.compile(loss_of, fullgraph=True)

    def update():
        step.add_(1)
        lr.copy_(cfg.rate * wsd(step, cfg.updates))
        rows = seen[torch.randint(0, HALF, (cfg.batch,), device=dev)]
        loss = loss_of(rows)
        loss.backward()
        model.offset.grad.div_(model.offset.grad.norm().clamp(min=1))  # the offsets' gradient capped at norm 1
        opt.step()
        opt.zero_grad(set_to_none=False)
        total.add_(loss.detach())

    side = torch.cuda.Stream()  # updates 1 to 3 run eagerly, on a side stream as capture requires
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            update()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        update()

    history = {"config": asdict(cfg), "scores": [], "readings": []}  # scores: update, then accuracy and loss of each set
    start = time.time()
    for u in range(4, cfg.updates + 1):
        graph.replay()
        if u % cfg.report == 0 or u == cfg.updates:
            s = [v for rows in sets.values() for v in score(model, rows[:16384])]
            history["scores"].append([u, *s])
            log(f"{u:7d} rate {lr.item():.2e} loss {total.item() / cfg.report:.4f} train {s[0]:.4f} held {s[2]:.4f}"
                f" hidden {s[4]:.4f} ({s[5]:.2f}) {time.time() - start:.0f}s")
            total.zero_()
        if u % cfg.read == 0 or u == cfg.updates:
            history["readings"].append({"update": u, **read(model)})
    history["seconds"] = time.time() - start
    history["end"] = {k: score(model, rows) for k, rows in sets.items()}
    log(f"end {history['end']} clock {history['readings'][-1]['clock']:.3f} in {history['seconds']:.0f}s")
    return history


# %% [markdown]
# ## Figures

# %%
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "legend.fontsize": 7, "pdf.fonttype": 42, "image.interpolation": "none",
                     "axes.prop_cycle": plt.cycler(color=["0", "0.5", "0.2"], linestyle=["-", "--", ":"]), "lines.linewidth": 1.3})  # for black-and-white print
WIDTH = 6.7  # inches: the text of an A4 page with 2 cm margins
top = lambda shares, k: sum(sorted(shares)[-k:])  # the share of the k largest frequencies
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


def heat(ax, data, extent, label, cmap="Greys", **kw):
    """A heatmap of data [columns, rows] with its colour bar: white for 0, black for the largest."""
    ax.figure.colorbar(ax.imshow(torch.tensor(data).T, aspect="auto", origin="lower", extent=extent, cmap=cmap, **kw), ax=ax, label=label)


def accuracy(history, words=LABELS):
    """The accuracy of the three sets, and the shares of the scores that the clock, waves and characters carry."""
    s, r, w = torch.tensor(history["scores"]), history["readings"], words
    u = [x["update"] / 1000 for x in r]  # thousands of updates
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(WIDTH, 5), sharex=True, layout="constrained")
    for i, name in enumerate(w["sets"]):
        a1.plot(s[:, 0] / 1000, s[:, 1 + 2 * i], label=name)
    a1.set(ylabel=w["accuracy axis"], title=w["accuracy"])
    a1.legend()
    a2.plot(u, [x["clock"] for x in r], label=w["clock"])
    a2.plot(u, [top(x["waves"], 4) for x in r], label=w["waves"])
    a2.plot(u, [top(x["characters"], 6) for x in r], label=w["characters"])
    a2.set(xlabel=w["update"], ylabel=w["scores share"], title=w["depend"])
    a2.legend()
    return fig


def frequencies(history, words=LABELS):
    """Every wave and every character of x in the scores, over training."""
    r, w = history["readings"], words
    u = [x["update"] / 1000 for x in r]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.6), sharey=True, layout="constrained")
    for ax, key, title in zip(axes, ["waves", "characters"], w["spectra"]):
        heat(ax, [x[key] for x in r], [u[0], u[-1], 0.5, 48.5], w["share"], norm=PowerNorm(0.5))  # a square-root scale shows the small shares
        ax.set(xlabel=w["update"], title=title)
    axes[0].set_ylabel(w["mirror"])
    return fig


def where(history, words=LABELS):
    """Where the bases form: a row a view (characters of x at b, waves of x at c, waves of s = x + c at c);
    left, the spectrum after each write at the end; right, over training, the share of the stream in its k largest terms."""
    r, w = history["readings"], words
    u = [x["update"] / 1000 for x in r]
    views = [("bx", "characters", 6), ("cx", "waves", 8), ("cs", "waves", 8)]
    fig, axes = plt.subplots(3, 2, figsize=(WIDTH, 7.5), layout="constrained")
    for (left, right), (key, basis, k), end, over in zip(axes, views, w["end"], w["over"]):
        heat(left, r[-1][key][basis], [-0.5, 8.5, 0.5, 48.5], w["share"])
        left.set(title=end, ylabel=w["frequency"])
        left.set_xticks(range(9), STATES, rotation=45)
        held = [[e * top(f, k) for e, f in zip(x[key]["explained"], x[key][basis])] for x in r]  # [readings, 9]
        heat(right, held, [u[0], u[-1], -0.5, 8.5], w["share"])
        right.set(title=over, xlabel=w["update"])
        right.set_yticks(range(9), STATES)
    return fig


def plot(history, out: Path):
    """accuracy.png, frequencies.png and where.png of a run."""
    for f in (accuracy, frequencies, where):
        f(history).savefig(out / f"{f.__name__}.png", dpi=200)
    plt.close("all")


def run_dir(cfg: Config) -> Path:
    """Where a run of `cfg` keeps its history, figures and report."""
    return HERE.parent / "runs" / "python" / f"s{cfg.seed}-lr{cfg.rate:g}-wd{cfg.decay:g}-hide{cfg.hide}-e{cfg.epochs}"

# %%
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Trains one seed and writes its history and figures.")
    for name, value in asdict(Config()).items():
        parser.add_argument(f"--{name}", type=type(value), default=value)
    cfg = Config(**vars(parser.parse_known_args()[0]))
    out = run_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    history = train(cfg)
    (out / "history.json").write_text(json.dumps(history))
    plot(history, out)
    print(f"wrote {out}")
