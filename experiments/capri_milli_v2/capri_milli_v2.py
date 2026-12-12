"""Capri-Milli v2, the model of its Field Notes article, trained on the characters of
Tiny Shakespeare.

Stack mask 643: RMS-normalized tied embedding rows serve lookup and classifier,
and the FFN writes rms(Down(SiLU(Up x))). Attention mask 26 = 24 + 2: RMSNorm on
each projected Q and K head, then 1D LeRoPE, and RMSNorm on the attention write.
Both writes of every block are scaled by 1/sqrt(2L), L blocks.
SSMax multiplies query row n, counted from zero, by s * ln(n + e). Every matrix
and the table start from N(0, 1/fan-in).

Precision is what NVIDIA Transformer Engine's guide allows in BF16 training. The matrices,
the table, the activations and the residual stream are BF16, and so are the matrix
products, forward and backward, and attention's scores and their gradients. RMSNorm, SiLU
and softmax compute in FP32 inside. FP32 stays where the guide asks for high precision
throughout: the loss, with the tied classifier running its product in BF16 and returning
FP32 logits, and the exponentials behind LeRoPE's angles.
The LeRoPE offsets and the SSMax gains are FP32. The optimizer keeps FP32 masters of the
BF16 parameters beside the AdamW moments.
"""

import argparse
import dataclasses
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

EVERY, BATCH, SCORE_WINDOWS = 250, 32, 128  # a report every EVERY updates; windows per update and per scoring pass
WARMUP, COOLDOWN = 0.01, 0.10  # fractions of the updates


@dataclass(frozen=True)
class Config:
    vocab: int
    width: int = 128
    heads: int = 4
    ffn: int = 512
    layers: int = 2  # blocks
    context: int = 64
    row_eps: float = 1e-5  # RMSNorm of the table rows and of both writes
    qk_eps: float = 2.0**-23  # RMSNorm of each projected Q and K head
    rotary_base: float = 10000.0  # band b of a head turns by rotary_base^(-2b/head) * exp(offset b)


@dataclass(frozen=True)
class Training:
    updates: int = 10_000  # the length of training, which the WSD schedule spans
    rate: float = 3e-3  # AdamW's peak rate
    decay: float = 1e-4  # AdamW's decoupled weight decay of the table and the matrices
    norms: bool = False  # every report adds the matrices' RMS, as a multiple of the initial one


def rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Split-half LeRoPE pairs: channel j turns with channel j + bands."""
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


class Logits(torch.autograd.Function):
    """The tied classifier x table^T: a product of BF16 operands that returns its FP32 sums,
    since the logits feed the loss. Backward rounds the incoming gradient to BF16 and runs
    both products in BF16. Wider operands keep their own dtype throughout."""

    @staticmethod
    def forward(ctx, x: Tensor, table: Tensor) -> Tensor:
        ctx.save_for_backward(x, table)
        a, b, out = x.flatten(0, -2), table.t(), torch.promote_types(x.dtype, torch.float32)
        return (a @ b if out == x.dtype else torch.mm(a, b, out_dtype=out)).view(*x.shape[:-1], -1)

    @staticmethod
    def backward(ctx, *grads: Tensor) -> tuple[Tensor, Tensor]:
        x, table = ctx.saved_tensors
        g = grads[0].flatten(0, -2).to(x.dtype)
        return (g @ table).view(x.shape), g.t() @ x.flatten(0, -2)


def attention(q: Tensor, k: Tensor, v: Tensor, causal: bool) -> Tensor:
    """softmax(q k^T) v, written out as in Transformer Engine's unfused attention: the scores,
    and in the backward the gradient of the probabilities, are BF16 tensors between their
    products and the softmax, which computes in FP32 inside. Flash attention keeps both FP32."""
    s = q @ k.transpose(-2, -1)
    if causal:
        s = s.masked_fill(torch.ones(s.shape[-2:], dtype=torch.bool, device=s.device).triu(1), -math.inf)
    return s.softmax(-1) @ v


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        d, H = c.width, c.ffn
        self.heads, self.gamma = c.heads, 1 / math.sqrt(2 * c.layers)
        self.row_eps, self.qk_eps = c.row_eps, c.qk_eps
        # Each matrix maps its columns (inputs) to its rows (outputs), drawn from N(0, 1/inputs)
        # and stored in BF16.
        self.qkv = nn.Parameter((torch.randn(3 * d, d) / math.sqrt(d)).bfloat16())  # Q, K, V: N(0, 1/d)
        self.out = nn.Parameter((torch.randn(d, d) / math.sqrt(d)).bfloat16())  # attention output: N(0, 1/d)
        self.up = nn.Parameter((torch.randn(H, d) / math.sqrt(d)).bfloat16())  # Up: N(0, 1/d)
        self.down = nn.Parameter((torch.randn(d, H) / math.sqrt(H)).bfloat16())  # Down: N(0, 1/H)
        self.gain = nn.Parameter(torch.ones(c.heads, 1))  # SSMax s of each head: 1, in FP32

    def forward(
        self, x: Tensor, cos: Tensor, sin: Tensor, ssmax: Tensor, cache: Tensor | None = None, t: int = 0
    ) -> Tensor:
        """Causal attention over the rows of x. With `cache` (2, batch, heads, context, head
        width), x is one row at position t: its key and value fill slot t mod context, and
        it attends to every filled slot."""
        B, T, d = x.shape
        h = self.heads
        q, k, v = F.linear(x, self.qkv).view(B, T, 3, h, d // h).unbind(2)
        q = (rotate(F.rms_norm(q, (d // h,), eps=self.qk_eps), cos, sin) * (self.gain * ssmax)).to(x.dtype)
        k = rotate(F.rms_norm(k, (d // h,), eps=self.qk_eps), cos, sin).to(x.dtype)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if cache is None:
            a = attention(q, k, v, causal=True)
        else:
            slot, filled = t % cache.shape[3], min(t + 1, cache.shape[3])
            cache[0, :, :, slot], cache[1, :, :, slot] = k[:, :, 0], v[:, :, 0]
            a = attention(q, cache[0, :, :, :filled], cache[1, :, :, :filled], causal=False)
        x = x + self.gamma * F.rms_norm(F.linear(a.transpose(1, 2).reshape(B, T, d), self.out), (d,), eps=self.row_eps)
        return x + self.gamma * F.rms_norm(F.linear(F.silu(F.linear(x, self.up)), self.down), (d,), eps=self.row_eps)


class CapriMilliV2(nn.Module):
    position: Tensor  # 0, ..., context - 1
    base: Tensor  # the rotary base frequency of each band
    ssmax: Tensor  # ln(n + e) / sqrt(head width) of query row n

    def __init__(self, c: Config):
        super().__init__()
        head = c.width // c.heads
        assert c.width % c.heads == 0 and head % 2 == 0
        self.width, self.row_eps = c.width, c.row_eps
        self.table = nn.Parameter((torch.randn(c.vocab, c.width) / math.sqrt(c.width)).bfloat16())  # tied: N(0, 1/d)
        self.offset = nn.Parameter(torch.zeros(head // 2))  # LeRoPE log-frequency offset of each band: 0, in FP32
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        n = torch.arange(c.context, dtype=torch.float32)
        self.register_buffer("position", n, persistent=False)
        self.register_buffer("base", c.rotary_base ** (-2 * torch.arange(head // 2) / head), persistent=False)
        self.register_buffer("ssmax", (torch.log(n + math.e) / head**0.5)[:, None, None], persistent=False)

    def forward(self, tokens: Tensor) -> Tensor:
        """Logits of every position of `tokens` (batch, time) over the vocabulary."""
        T = tokens.shape[1]
        table = F.rms_norm(self.table, (self.width,), eps=self.row_eps)
        angle = self.position[:T, None] * (self.base * self.offset.exp())
        cos, sin = angle.cos()[:, None], angle.sin()[:, None]
        x = F.embedding(tokens, table)  # compiled, its backward sums in FP32; table[tokens] sums in BF16 and sorts
        for block in self.blocks:
            x = block(x, cos, sin, self.ssmax[:T])
        return Logits.apply(x, table)

    def step(self, tokens: Tensor, t: int, caches: Tensor) -> Tensor:
        """Logits after `tokens` (batch,) at position t, each block reading and filling its
        cache in `caches` (blocks, 2, batch, heads, context, head width). LeRoPE turns by the
        absolute position, which leaves every score unchanged. SSMax takes the query's row in
        its window of at most `context` keys."""
        table = F.rms_norm(self.table, (self.width,), eps=self.row_eps)
        angle = t * (self.base * self.offset.exp())
        cos, sin, ssmax = angle.cos(), angle.sin(), self.ssmax[min(t, len(self.position) - 1)]
        x = F.embedding(tokens, table)[:, None]
        for block, cache in zip(self.blocks, caches):
            x = block(x, cos, sin, ssmax, cache, t)
        return Logits.apply(x[:, 0], table)


def load(path: Path) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """The sorted characters of the text, and the text as their indices on the GPU,
    cut at 90% and 95% into train, validation and test."""
    codes = torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.uint8)
    chars = codes.unique()
    data = torch.searchsorted(chars, codes).cuda()
    n = len(data)
    return chars, data[: n * 9 // 10], data[n * 9 // 10 : n * 19 // 20], data[n * 19 // 20 :]


def wsd(step: int, updates: int) -> float:
    """The rate of update `step` (from 1) of `updates` as a fraction of the peak rate: warm up
    linearly over the first WARMUP of the updates, stay at 1, then cool down along a cosine to 0
    over the last COOLDOWN, the last update included."""
    warmup, cooldown = max(round(WARMUP * updates), 1), updates - round(COOLDOWN * updates)
    if step > cooldown:
        return 0.5 * (1 + math.cos(math.pi * (step - cooldown) / (updates - cooldown)))
    return min(step / warmup, 1.0)


class MasterAdamW(torch.optim.AdamW):
    """AdamW on FP32 masters of the model's BF16 parameters, kept here beside the moments:
    each step moves the BF16 gradients into the masters, updates them and rounds them back
    into the parameters. The FP32 parameters, the LeRoPE offsets and the SSMax gains, are
    updated in place and without weight decay."""

    def __init__(self, model: CapriMilliV2, t: Training):
        self.low: list[Tensor] = [p for p in model.parameters() if p.dtype == torch.bfloat16]
        self.masters = [p.detach().float() for p in self.low]
        free = [p for p in model.parameters() if p.dtype != torch.bfloat16]
        groups = [{"params": self.masters}, {"params": free, "weight_decay": 0.0}]
        rate = torch.tensor(t.rate, device=self.masters[0].device)  # a tensor, so a captured step reads its current value
        super().__init__(groups, lr=rate, betas=(0.9, 0.98), eps=1e-8, weight_decay=t.decay, fused=True, capturable=True)

    @torch.no_grad()
    def step(self, closure=None):
        for low, master in zip(self.low, self.masters):
            assert low.grad is not None
            master.grad, low.grad = low.grad.float(), None
        loss = super().step(closure)
        torch._foreach_copy_(self.low, self.masters)
        return loss


def optimizer(model: CapriMilliV2, t: Training = Training()) -> tuple[MasterAdamW, torch.optim.lr_scheduler.LambdaLR]:
    """MasterAdamW on the WSD schedule."""
    opt = MasterAdamW(model, t)
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, lambda s: wsd(s + 1, t.updates))


def compiled(model: CapriMilliV2, train: Tensor, T: int) -> tuple[Callable[[Tensor], Tensor], Callable[[Tensor], Tensor]]:
    """Losses in nats per character, compiled: of the training windows that begin at
    `starts`, for capture into the update's CUDA graph by `graphed`, and of a whole text read
    in consecutive windows, in a CUDA graph of its own."""
    torch._dynamo.mark_static_address(train)  # no copy of the text into the graph per replay
    span = torch.arange(T + 1, device="cuda")

    @torch.compile(fullgraph=True, dynamic=False)  # captured with the whole update in `graphed`
    def loss(starts: Tensor) -> Tensor:
        x = train[starts[:, None] + span]
        return F.cross_entropy(model(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten())

    @torch.compile(mode="reduce-overhead", fullgraph=True, dynamic=False)
    @torch.no_grad()
    def score(text: Tensor) -> Tensor:
        m = (len(text) - 1) // T * T
        return F.cross_entropy(model(text[:m].view(-1, T)).flatten(0, 1), text[1 : m + 1])

    return loss, score


def update(model: CapriMilliV2, opt: torch.optim.Optimizer, loss: Callable[..., Tensor], *batch: Tensor) -> Tensor:
    """One AdamW update on `batch`; the gradient of the LeRoPE offsets is capped at norm 1."""
    value = loss(*batch)
    value.backward()
    g = model.offset.grad
    assert g is not None
    g.div_(g.norm().clamp_min(1.0))
    opt.step()
    opt.zero_grad(set_to_none=True)
    return value.detach()


def graphed(
    model: CapriMilliV2, opt: MasterAdamW, loss: Callable[..., Tensor], draw: Callable[[], tuple[Tensor, ...]], total: Tensor
) -> Callable[[], None]:
    """One whole update captured as a CUDA graph: a batch from `draw`, forward, backward, the
    offset cap, AdamW and the copy back into BF16, and the loss added into `total`. The caller
    has run a few updates first, so that nothing is compiled or allocated for the first time
    during the capture."""
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        total += update(model, opt, loss, *draw())
    return graph.replay


def norms(model: CapriMilliV2, opt: MasterAdamW) -> str:
    """The RMS of the table and of each kind of matrix, over every block, in the FP32 masters, as
    multiples of the initial 1/sqrt(fan-in)."""
    master = {id(low): m for low, m in zip(opt.low, opt.masters)}
    kinds: dict[str, list[Tensor]] = {"table": [model.table]}
    kinds |= {k: [getattr(b, k) for b in model.blocks] for k in ("qkv", "out", "up", "down")}

    def ratio(params: list[Tensor]) -> float:
        ms = [master[id(p)] for p in params]
        return math.sqrt(sum(m.square().sum().item() for m in ms) / sum(m.numel() for m in ms) * ms[0].shape[1])

    return "rms/init " + " ".join(f"{k} {ratio(ps):.4f}" for k, ps in kinds.items())


def run(
    model: CapriMilliV2,
    t: Training,
    loss: Callable[..., Tensor],
    draw: Callable[[], tuple[Tensor, ...]],
    report: Callable[[], str],
) -> None:
    """t.updates updates on batches from `draw`, replayed as one CUDA graph from the fourth on;
    every EVERY updates, the mean training loss and what `report` returns."""
    opt, schedule = optimizer(model, t)
    total, start, warm = torch.zeros((), device="cuda"), time.perf_counter(), torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):  # the first updates compile and allocate, off the capture's stream
        for _ in range(3):
            total += update(model, opt, loss, *draw())
            schedule.step()
    torch.cuda.current_stream().wait_stream(warm)
    replay = graphed(model, opt, loss, draw, total)
    for step in range(4, t.updates + 1):
        replay()
        schedule.step()
        if step % EVERY == 0:
            seconds, scores = time.perf_counter() - start, report() + (f"  {norms(model, opt)}" if t.norms else "")
            print(f"{step:6d}  train {total.item() / EVERY:.4f}  {scores}  {seconds:6.1f} s", flush=True)
            total.zero_()


@torch.no_grad()
def sample(model: CapriMilliV2, chars: Tensor, c: Config, n: int = 500) -> str:
    """`n` characters drawn after a newline. Each position is computed once: a KV cache keeps
    the keys and values of the last `context` positions of every block, and the new position
    attends to them. Past `context`, keys of later blocks carry what their positions saw
    before the window, unlike a model rerun on the last `context` characters."""
    shape = (c.layers, 2, 1, c.heads, c.context, c.width // c.heads)
    caches = torch.zeros(shape, dtype=model.table.dtype, device="cuda")
    tokens = [(chars == ord("\n")).nonzero()[0].cuda()]
    for t in range(n):
        probs = model.step(tokens[-1], t, caches).softmax(-1)
        tokens.append(torch.multinomial(probs, 1)[:, 0])
    return bytes(chars[torch.cat(tokens).cpu()].tolist()).decode()


def train_text(c: Config, t: Training, path: Path) -> None:
    """Training on windows of the text at random starts, validation on the whole validation
    split every EVERY updates; at the end, the test split and a sample."""
    chars, train, valid, test = load(path)
    c = dataclasses.replace(c, vocab=len(chars))
    model = CapriMilliV2(c).cuda()
    loss, score = compiled(model, train, c.context)
    draw = lambda: (torch.randint(len(train) - c.context, (BATCH,), device="cuda"),)  # noqa: E731
    run(model, t, loss, draw, lambda: f"valid {score(valid).item():.4f}")
    print(f"test {score(test).item():.4f}\n{sample(model, chars, c)}")


# N-Hop Lookup (stress_tests_for_gpt.md): TABLES tables of POOL rows, table t mapping pool t of
# fictional names onto pool t + 1, then questions: a hop count n and a name of pool 0, answered at
# the name by the name that n lookups reach. Tokens: the names, the bar that opens a table, and
# BAR + n for "n hops".
NAMES, POOL, TABLES = 60, 5, 10
BAR, TABLE_TOKENS = NAMES, TABLES * (1 + 2 * POOL)
VALID_SEED, TEST_SEED = 0x76616C6964, 0x74657374  # questions shared by every run


def lookups(
    windows: int, context: int, fewest: int, most: Tensor | int, generator: torch.Generator | None = None
) -> tuple[Tensor, Tensor]:
    """Tokens and targets of lookup windows: pools of distinct names in random order, name i of
    pool t mapping to name i of pool t + 1, each table printed as a bar and its rows, key then
    value, in a fresh random order; then questions to the end, of `fewest` to `most` hops. Only
    the questions' names have targets; every other target is -1."""
    def rand(*shape: int) -> Tensor:
        return torch.rand(shape, device="cuda", generator=generator)

    pools = rand(windows, NAMES).argsort(1)[:, : (TABLES + 1) * POOL].view(windows, TABLES + 1, POOL)
    rows = rand(windows, TABLES, POOL).argsort(2)
    keys, values = pools[:, :-1].gather(2, rows), pools[:, 1:].gather(2, rows)
    bars = torch.full((windows, TABLES, 1), BAR, device="cuda")
    head = torch.cat((bars, torch.stack((keys, values), 3).flatten(2)), 2).flatten(1)
    head = torch.cat((head, bars[:, 0, : (context - TABLE_TOKENS) % 2]), 1)  # a bar more if the questions leave one slot
    n = fewest + (rand(windows, (context - TABLE_TOKENS) // 2) * (most - fewest + 1)).long()
    i = (rand(*n.shape) * POOL).long()
    start, answer = pools[:, 0].gather(1, i), pools.flatten(1).gather(1, n * POOL + i)
    tokens = torch.cat((head, torch.stack((BAR + n, start), 2).flatten(1)), 1)
    targets = torch.cat((torch.full_like(head, -1), torch.stack((torch.full_like(answer, -1), answer), 2).flatten(1)), 1)
    return tokens, targets


@torch.no_grad()
def lookup_score(model: CapriMilliV2, tokens: Tensor, targets: Tensor) -> tuple[float, Tensor, Tensor]:
    """Loss per question on lookup windows, and for each hop count n the questions whose largest
    logit (the first, on ties) is the answer, hits[n], and all questions, asked[n]."""
    loss, hits, asked = torch.zeros((), device="cuda"), *torch.zeros(2, TABLES + 1, device="cuda")
    for x, y in zip(tokens.split(SCORE_WINDOWS), targets.split(SCORE_WINDOWS)):
        z, q = model(x), y >= 0
        loss += F.cross_entropy(z.flatten(0, 1), y.flatten(), ignore_index=-1, reduction="sum")
        n = x.roll(1, 1)[q] - BAR  # a question's hop count is the token before its name
        hits += torch.bincount(n, (z.argmax(-1)[q] == y[q]).float(), minlength=TABLES + 1)
        asked += torch.bincount(n, minlength=TABLES + 1)
    return loss.item() / asked.sum().item(), hits, asked


def train_lookup(c: Config, t: Training, fewest: int, hops: int, ramp: int) -> None:
    """N-Hop Lookup on fresh windows for every update, of `fewest` hops at first and of `fewest`
    to `hops` after `ramp` updates (-1: half of them; 0: from the start); every EVERY updates, the
    loss and accuracy on 1,024 validation windows of as many hops; at the end, accuracy by hop
    count, 1 to TABLES, on 8,192 test windows."""
    if (c.context - TABLE_TOKENS) // 2 < 1 or not 1 <= fewest <= hops <= TABLES:
        raise SystemExit(f"N-Hop Lookup needs a context of at least {TABLE_TOKENS + 2} and 1 <= fewest <= most <= {TABLES} hops")
    ramp = t.updates // 2 if ramp < 0 else ramp
    model = CapriMilliV2(dataclasses.replace(c, vocab=NAMES + 1 + TABLES)).cuda()
    done = torch.zeros((), dtype=torch.long, device="cuda")  # updates done, on the GPU, where the graph counts them

    def draw() -> tuple[Tensor, Tensor]:
        most = (fewest + done * (hops - fewest + 1) // ramp).clamp(max=hops) if ramp > 0 else hops
        done.add_(1)
        return lookups(BATCH, c.context, fewest, most)

    @torch.compile(fullgraph=True, dynamic=False)  # captured with the whole update in `graphed`
    def loss(tokens: Tensor, targets: Tensor) -> Tensor:
        return F.cross_entropy(model(tokens).flatten(0, 1), targets.flatten(), ignore_index=-1)

    def fixed(seed: int) -> torch.Generator:
        return torch.Generator(device="cuda").manual_seed(seed)

    valid = lookups(1024, c.context, fewest, hops, fixed(VALID_SEED))
    test = lookups(8192, c.context, 1, TABLES, fixed(TEST_SEED))

    def report() -> str:
        value, hits, asked = lookup_score(model, *valid)
        return f"valid {value:.4f}  accuracy {(hits.sum() / asked.sum()).item():.4f}"

    run(model, t, loss, draw, report)
    value, hits, asked = lookup_score(model, *test)
    print(f"test {value:.4f}")
    for n in range(1, TABLES + 1):
        print(f"hops {n:2d}  accuracy {(hits[n] / asked[n]).item():.4f}  of {int(asked[n])}")


def main(argv: list[str] | None = None) -> None:
    default, t = Config(0), Training()
    p = argparse.ArgumentParser(description="Train Capri-Milli v2 on Tiny Shakespeare, or on N-Hop Lookup.")
    shape = ("width", "heads", "ffn", "context", "layers")
    for name in shape:
        p.add_argument(f"--{name}", type=int, default=getattr(default, name))
    p.add_argument("--updates", type=int, default=t.updates)
    p.add_argument("--rate", type=float, default=t.rate, help="AdamW's peak rate")
    p.add_argument("--decay", type=float, default=t.decay, help="AdamW's weight decay")
    p.add_argument("--norms", action="store_true", help="add the matrices' RMS to every report")
    p.add_argument("--seed", type=int, default=0, help="of the initial weights, the windows and the sample")
    p.add_argument("--text", type=Path, default=Path(__file__).with_name("tinyshakespeare.txt"))
    p.add_argument("--lookup", action="store_true", help="train on N-Hop Lookup instead of the text")
    p.add_argument("--hops", type=int, default=TABLES, help="the most hops asked in training")
    p.add_argument("--min-hops", type=int, default=1, help="the fewest hops asked in training")
    p.add_argument("--ramp", type=int, default=-1, help="updates until --hops is asked (-1: half of them; 0: at once)")
    a = p.parse_args(argv)
    torch.manual_seed(a.seed)
    c = dataclasses.replace(default, **{name: getattr(a, name) for name in shape})
    t = Training(a.updates, a.rate, a.decay, a.norms)
    if a.lookup:
        train_lookup(c, t, a.min_hops, a.hops, a.ramp)
    else:
        train_text(c, t, a.text)


if __name__ == "__main__":
    main()
