"""Compare the CUDA program capri_milli_v2.cu with the Python program capri_milli_v2.py.

`uv run compare.py` writes one set of weights and training windows, runs the CUDA program on
them in FP32 and in BF16 and the PyTorch model in BF16, and measures each against the PyTorch
model in float64: the logits, the loss, every gradient and the first AdamW update. --width,
--heads, --ffn, --context, --layers and --loops set the shape of this comparison.
`uv run compare.py --train ROUNDS` then trains, in the default shape, with each program at seeds 0, …, ROUNDS − 1,
alternating, and compares their scores and times. Build the CUDA program first (see its header).
"""

import argparse
import copy
import dataclasses
import re
import statistics
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

import capri_milli_v2 as cm

HERE = Path(__file__).parent
BINARY = HERE / "build" / "capri_milli_v2"


def names(model: cm.CapriMilliV2) -> list[str]:
    """The parameters in the order of the CUDA program's flat buffers."""
    blocks = range(len(model.blocks))
    matrices = [f"blocks.{b}.{m}" for b in blocks for m in ("qkv", "out", "up", "down")]
    return ["table", *matrices, "offset", *[f"blocks.{b}.gain" for b in blocks]]


def flat(model: cm.CapriMilliV2, tensors: Mapping[str, Tensor]) -> Tensor:
    return torch.cat([tensors[n].detach().double().flatten().cpu() for n in names(model)])


def unflat(model: cm.CapriMilliV2, values: Tensor) -> dict[str, Tensor]:
    params, out, at = dict(model.named_parameters()), {}, 0
    for n in names(model):
        out[n] = values[at : at + params[n].numel()].view(params[n].shape)
        at += params[n].numel()
    return out


def run(model: cm.CapriMilliV2, x: Tensor, opt: torch.optim.Optimizer) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
    """Logits, loss and gradients of `model` on windows `x`, then one capped AdamW step."""
    logits = model(x[:, :-1])
    loss = F.cross_entropy(logits.flatten(0, 1), x[:, 1:].flatten())
    loss.backward()
    grads = {n: p.grad.detach().double().clone() for n, p in model.named_parameters() if p.grad is not None}
    g = model.offset.grad
    assert g is not None
    g.div_(g.norm().clamp_min(1.0))
    opt.step()
    return logits.detach().double(), loss.detach().double(), grads


def float64(model: cm.CapriMilliV2, x: Tensor) -> tuple[Tensor, Tensor, dict[str, Tensor], dict[str, Tensor]]:
    """The reference: the model in float64, with AdamW as MasterAdamW sets it up."""
    m = copy.deepcopy(model).double()
    free_names = [n for n in names(m) if n == "offset" or n.endswith("gain")]
    decayed = [p for n, p in m.named_parameters() if n not in free_names]
    free = [p for n, p in m.named_parameters() if n in free_names]
    groups = [{"params": decayed}, {"params": free, "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=cm.RATE * cm.wsd(1), betas=(0.9, 0.98), eps=1e-8, weight_decay=1e-4)
    logits, loss, grads = run(m, x, opt)
    return logits, loss, grads, {n: p.detach().double() for n, p in m.named_parameters()}


def pytorch_bf16(model: cm.CapriMilliV2, x: Tensor) -> tuple[Tensor, Tensor, dict[str, Tensor], dict[str, Tensor]]:
    """The Python program's own model and optimizer at its first update."""
    m = copy.deepcopy(model)
    opt, _ = cm.optimizer(m)
    logits, loss, grads = run(m, x, opt)
    masters = {id(low): master for low, master in zip(opt.low, opt.masters)}
    after = {n: masters.get(id(p), p).detach().double() for n, p in m.named_parameters()}
    return logits, loss, grads, after


def cuda(folder: Path, model: cm.CapriMilliV2, fp32: bool) -> tuple[Tensor, Tensor, dict[str, Tensor], dict[str, Tensor]]:
    subprocess.run([BINARY, "check", folder, *(["--fp32"] if fp32 else [])], check=True)
    prefix = folder / ("fp32." if fp32 else "bf16.")

    def read(name: str) -> Tensor:
        return torch.frombuffer(bytearray((prefix.parent / (prefix.name + name)).read_bytes()), dtype=torch.float32).double()

    return read("logits.f32"), read("loss.f32")[0], unflat(model, read("grads.f32")), unflat(model, read("params.f32"))


def steps_of(folder: Path, precision: str) -> Tensor:
    """The CUDA program's KV-cache logits over the first window."""
    return torch.frombuffer(bytearray((folder / f"{precision}.step.f32").read_bytes()), dtype=torch.float32).double()


def rel(a: Tensor, b: Tensor) -> float:
    a, b = a.double().cpu(), b.double().cpu()
    return ((a.reshape(b.shape) - b).norm() / b.norm()).item()


def numbers(shape: cm.Config, windows: int) -> None:
    torch.manual_seed(0)
    chars, train, _, _ = cm.load(HERE / "tinyshakespeare.txt")
    c = dataclasses.replace(shape, vocab=len(chars))
    model = cm.CapriMilliV2(c).cuda()
    with torch.no_grad():  # move the offsets and gains off their starting values, so their gradients mean something
        for n, p in model.named_parameters():
            if n == "offset":
                p.normal_(0, 0.3)
            elif n.endswith("gain"):
                p.uniform_(0.5, 2.0)
    starts = torch.randint(len(train) - c.context, (windows,), device="cuda")
    x = train[starts[:, None] + torch.arange(c.context + 1, device="cuda")]
    params = dict(model.named_parameters())
    before = {n: p.detach().double().cpu() for n, p in params.items()}
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "config.txt").write_text(" ".join(map(str, dataclasses.astuple(c))))
        (folder / "params.f32").write_bytes(flat(model, params).float().numpy().tobytes())
        (folder / "tokens.i32").write_bytes(x.int().cpu().numpy().tobytes())
        ref = float64(model, x)
        runs = {"CUDA FP32": cuda(folder, model, True), "CUDA BF16": cuda(folder, model, False), "PyTorch BF16": pytorch_bf16(model, x)}
        steps = {name: steps_of(folder, name.split()[1].lower()) for name in ("CUDA FP32", "CUDA BF16")}
    print(
        f"width {c.width}, {c.heads} heads, feed-forward {c.ffn}, {c.layers} blocks, loops = {c.loops},"
        f" {windows} windows of {c.context}: errors against the float64 model"
    )
    print(f"{'':14} {'logits':>9} {'loss':>9} {'grad median':>12} {'grad worst':>24} {'update median':>14} {'update worst':>24}")
    for name, (logits, loss, grads, after) in runs.items():
        g = {n: rel(grads[n], ref[2][n]) for n in names(model)}
        u = {n: rel(after[n].cpu() - before[n], ref[3][n].cpu() - before[n]) for n in names(model)}
        gw, uw = max(g, key=g.__getitem__), max(u, key=u.__getitem__)
        print(
            f"{name:14} {rel(logits, ref[0]):9.1e} {rel(loss, ref[1]):9.1e} {statistics.median(g.values()):12.1e}"
            f" {g[gw]:9.1e} {gw:>14} {statistics.median(u.values()):14.1e} {u[uw]:9.1e} {uw:>14}"
        )
    first = ref[0].flatten(0, 1)[: c.context]  # the logits of the first window
    for name, s in steps.items():
        own = runs[name][0].reshape(-1, len(chars))[: c.context]
        print(f"{name} KV-cache steps over the first window: {rel(s, own):.1e} from its own forward, {rel(s, first):.1e} from float64")


def trainings(rounds: int) -> None:
    """Round r trains each program at seed r. The two programs draw their weights and windows from
    different random streams, so equal seeds give unrelated runs, and only seeds average out."""
    programs = {
        "CUDA BF16": lambda r: [str(BINARY), "--seed", str(r)],
        "CUDA FP32": lambda r: [str(BINARY), "--fp32", "--seed", str(r)],
        "PyTorch BF16": lambda r: [sys.executable, "-c", f"import capri_milli_v2; capri_milli_v2.main({r})"],
    }
    pattern = re.compile(r"^\s*(\d+)\s+train ([\d.]+)\s+valid ([\d.]+)\s+([\d.]+) s$", re.M)
    results: dict[str, list[tuple[float, float, float, float]]] = {name: [] for name in programs}
    for r in range(rounds):
        for name, command in programs.items():
            out = subprocess.run(command(r), cwd=HERE, capture_output=True, text=True, check=True).stdout
            (HERE / "runs" / f"compare-{name.lower().replace(' ', '-')}-{r}.log").write_text(out)
            rows = {int(s): (float(v), float(t)) for s, _, v, t in pattern.findall(out)}
            test_line = re.search(r"^test ([\d.]+)$", out, re.M)
            assert test_line, out
            test = float(test_line.group(1))
            results[name].append((rows[10_000][0], test, rows[10_000][1] - rows[1_000][1], rows[10_000][1]))
            print(f"round {r}, {name}: valid {rows[10_000][0]:.4f}, test {test:.4f}", file=sys.stderr)
    print(f"{rounds} round(s), medians: {'':6} {'valid':>8} {'test':>8} {'s 1k-10k':>9} {'s total':>8}")
    for name, rs in results.items():
        cols = [statistics.median(col) for col in zip(*rs)]
        print(f"{name:32} {cols[0]:8.4f} {cols[1]:8.4f} {cols[2]:9.1f} {cols[3]:8.1f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    default = cm.Config(0)
    for name in ("width", "heads", "ffn", "context", "layers", "loops"):
        parser.add_argument(f"--{name}", type=int, default=getattr(default, name))
    parser.add_argument("--windows", type=int, default=8)
    parser.add_argument("--train", type=int, default=0, metavar="ROUNDS")
    a = parser.parse_args()
    shape = dataclasses.replace(
        default, width=a.width, heads=a.heads, ffn=a.ffn, context=a.context, layers=a.layers, loops=a.loops
    )
    numbers(shape, a.windows)
    if a.train:
        trainings(a.train)


if __name__ == "__main__":
    main()
