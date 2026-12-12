"""Capri-Milli v2, the model of its Field Notes article, trained on the characters of
Tiny Shakespeare.

Stack mask 643: RMS-normalized tied embedding rows serve lookup and classifier,
and the FFN writes rms(Down(SiLU(Up x))). Attention mask 26 = 24 + 2: RMSNorm on
each projected Q and K head, then 1D LeRoPE, and RMSNorm on the attention write.
The blocks run in Capri-Centi's loop: the first, the middle ones `loops` times,
then the last. Both writes of every visit are scaled by 1/sqrt(2E), E visits.
SSMax multiplies query row n, counted from zero, by s * ln(n + e). Every matrix
and the table start from N(0, 1/fan-in).

Precision: the matrix products of Q, K, V, the attention output, Up, Down and the tied
classifier take BF16 operands and return FP32 sums; their backward products take TF32
operands. Everything else is FP32: attention, RMSNorm, LeRoPE, SSMax, SiLU, the residual
stream, the loss, the table, the LeRoPE offsets and the SSMax gains. The model stores the
matrices in BF16; the optimizer keeps their FP32 masters beside the AdamW moments.
"""

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

ROW_EPS, QK_EPS = 1e-5, 2.0**-23
RATE, UPDATES, EVERY, BATCH = 3e-3, 10_000, 250, 32
WARMUP, COOLDOWN = 0.01, 0.10  # fractions of UPDATES
MATRICES = ("qkv", "out", "up", "down")  # the BF16 matrices of a block


@dataclass(frozen=True)
class Config:
    vocab: int
    width: int = 128
    heads: int = 4
    ffn: int = 512
    layers: int = 2  # stored blocks
    loops: int = 1  # how many times the middle blocks 1, ..., layers - 2 run
    context: int = 64


def visits(layers: int, loops: int) -> list[int]:
    """The block of each visit, in order: 0, the middle blocks `loops` times, then the last."""
    return [0] if layers == 1 else [0, *list(range(1, layers - 1)) * loops, layers - 1]


def rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Split-half LeRoPE pairs: channel j turns with channel j + bands."""
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


class Linear(torch.autograd.Function):
    """x w^T from the BF16 values of x and w, summed in FP32. Backward multiplies the FP32
    incoming gradient by the same BF16 operands in TF32 (main sets TF32 for FP32 products)
    and returns the weight gradient in FP32 as the gradient of `master`: autograd would
    round a gradient of the BF16 w itself to BF16. The values of `master` are never read."""

    @staticmethod
    def forward(ctx, x: Tensor, w: Tensor, master: Tensor) -> Tensor:
        x16 = x.reshape(-1, x.shape[-1]).bfloat16()
        ctx.shape = x.shape
        ctx.save_for_backward(x16, w)
        return torch.mm(x16, w.t(), out_dtype=torch.float32).view(*x.shape[:-1], w.shape[0])

    @staticmethod
    def backward(ctx, *grads: Tensor) -> tuple[Tensor, None, Tensor]:
        x16, w = ctx.saved_tensors
        g = grads[0].reshape(-1, w.shape[0])
        return (g @ w.float()).view(ctx.shape), None, g.t() @ x16.float()


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        d, H = c.width, c.ffn
        self.heads, self.gamma = c.heads, 1 / math.sqrt(2 * len(visits(c.layers, c.loops)))
        # Each matrix maps its columns (inputs) to its rows (outputs), drawn from N(0, 1/inputs)
        # and stored in BF16. The optimizer trains them through FP32 masters in `masters`.
        self.qkv = nn.Parameter((torch.randn(3 * d, d) / math.sqrt(d)).bfloat16(), False)  # Q, K, V: N(0, 1/d)
        self.out = nn.Parameter((torch.randn(d, d) / math.sqrt(d)).bfloat16(), False)  # attention output: N(0, 1/d)
        self.up = nn.Parameter((torch.randn(H, d) / math.sqrt(d)).bfloat16(), False)  # Up: N(0, 1/d)
        self.down = nn.Parameter((torch.randn(d, H) / math.sqrt(H)).bfloat16(), False)  # Down: N(0, 1/H)
        self.gain = nn.Parameter(torch.ones(c.heads, 1))  # SSMax s of each head: 1
        self.masters: dict[str, Tensor] = {}

    def mm(self, x: Tensor, name: str) -> Tensor:
        """x times the BF16 matrix `name`; its weight gradient goes to its FP32 master."""
        w = getattr(self, name)
        return Linear.apply(x, w, self.masters.get(name, w))

    def forward(
        self, x: Tensor, cos: Tensor, sin: Tensor, ssmax: Tensor, cache: Tensor | None = None, t: int = 0
    ) -> Tensor:
        """Causal attention over the rows of x. With `cache` (2, batch, heads, context, head
        width), x is one row at position t: its key and value fill slot t mod context, and
        it attends to every filled slot."""
        B, T, d = x.shape
        h = self.heads
        q, k, v = self.mm(x, "qkv").view(B, T, 3, h, d // h).unbind(2)
        q = rotate(F.rms_norm(q, (d // h,), eps=QK_EPS), cos, sin) * (self.gain * ssmax)
        k = rotate(F.rms_norm(k, (d // h,), eps=QK_EPS), cos, sin)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if cache is None:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=1.0)
        else:
            slot, filled = t % cache.shape[3], min(t + 1, cache.shape[3])
            cache[0, :, :, slot], cache[1, :, :, slot] = k[:, :, 0], v[:, :, 0]
            a = F.scaled_dot_product_attention(q, cache[0, :, :, :filled], cache[1, :, :, :filled], scale=1.0)
        x = x + self.gamma * F.rms_norm(self.mm(a.transpose(1, 2).reshape(B, T, d), "out"), (d,), eps=ROW_EPS)
        return x + self.gamma * F.rms_norm(self.mm(F.silu(self.mm(x, "up")), "down"), (d,), eps=ROW_EPS)


class CapriMilliV2(nn.Module):
    position: Tensor  # 0, ..., context - 1
    base: Tensor  # the rotary base frequency of each band
    ssmax: Tensor  # ln(n + e) / sqrt(head width) of query row n

    def __init__(self, c: Config):
        super().__init__()
        head = c.width // c.heads
        assert c.width % c.heads == 0 and head % 2 == 0
        self.width = c.width
        self.table = nn.Parameter(torch.randn(c.vocab, c.width) / math.sqrt(c.width))  # tied table: N(0, 1/d)
        self.offset = nn.Parameter(torch.zeros(head // 2))  # LeRoPE log-frequency offset of each band: 0
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.order = visits(c.layers, c.loops)
        n = torch.arange(c.context, dtype=torch.float32)
        self.register_buffer("position", n, persistent=False)
        self.register_buffer("base", 10000.0 ** (-2 * torch.arange(head // 2) / head), persistent=False)
        self.register_buffer("ssmax", (torch.log(n + math.e) / head**0.5)[:, None, None], persistent=False)

    def forward(self, tokens: Tensor) -> Tensor:
        """Logits of every position of `tokens` (batch, time) over the vocabulary."""
        T = tokens.shape[1]
        table = F.rms_norm(self.table, (self.width,), eps=ROW_EPS)
        angle = self.position[:T, None] * (self.base * self.offset.exp())
        cos, sin = angle.cos()[:, None], angle.sin()[:, None]
        x = table[tokens]
        for i in self.order:
            x = self.blocks[i](x, cos, sin, self.ssmax[:T])
        return Linear.apply(x, table.bfloat16(), table)

    def step(self, tokens: Tensor, t: int, caches: Tensor) -> Tensor:
        """Logits after `tokens` (batch,) at position t, each visit reading and filling its
        cache in `caches` (visits, 2, batch, heads, context, head width). LeRoPE turns by the
        absolute position, which leaves every score unchanged. SSMax takes the query's row in
        its window of at most `context` keys."""
        table = F.rms_norm(self.table, (self.width,), eps=ROW_EPS)
        angle = t * (self.base * self.offset.exp())
        cos, sin, ssmax = angle.cos(), angle.sin(), self.ssmax[min(t, len(self.position) - 1)]
        x = table[tokens][:, None]
        for i, cache in zip(self.order, caches):
            x = self.blocks[i](x, cos, sin, ssmax, cache, t)
        return Linear.apply(x[:, 0], table.bfloat16(), table)


def load(path: Path) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """The sorted characters of the text, and the text as their indices on the GPU,
    cut at 90% and 95% into train, validation and test."""
    codes = torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.uint8)
    chars = codes.unique()
    data = torch.searchsorted(chars, codes).cuda()
    n = len(data)
    return chars, data[: n * 9 // 10], data[n * 9 // 10 : n * 19 // 20], data[n * 19 // 20 :]


def wsd(step: int) -> float:
    """The rate of update `step` (from 1) as a fraction of RATE: warm up linearly over the
    first WARMUP of the updates, stay at 1, then cool down along a cosine to 0 over the last
    COOLDOWN, the last update included."""
    warmup, cooldown = max(round(WARMUP * UPDATES), 1), UPDATES - round(COOLDOWN * UPDATES)
    if step > cooldown:
        return 0.5 * (1 + math.cos(math.pi * (step - cooldown) / (UPDATES - cooldown)))
    return min(step / warmup, 1.0)


class MasterAdamW(torch.optim.AdamW):
    """AdamW that keeps an FP32 master of every BF16 matrix of the model beside its moments,
    updates the masters, and rounds them back into the matrices. The table, the LeRoPE
    offsets and the SSMax gains are FP32 and trained in place; the offsets and the gains
    have no weight decay."""

    def __init__(self, model: CapriMilliV2):
        blocks = [b for b in model.modules() if isinstance(b, Block)]
        for b in blocks:
            b.masters = {name: getattr(b, name).float().requires_grad_() for name in MATRICES}
        self.low = [getattr(b, name) for b in blocks for name in MATRICES]
        self.masters = [b.masters[name] for b in blocks for name in MATRICES]
        free = [p for name, p in model.named_parameters() if name == "offset" or name.endswith(".gain")]
        groups = [{"params": [*self.masters, model.table]}, {"params": free, "weight_decay": 0.0}]
        super().__init__(groups, lr=RATE, betas=(0.9, 0.98), eps=1e-8, weight_decay=1e-4, fused=True)

    @torch.no_grad()
    def step(self, closure=None):
        loss = super().step(closure)
        torch._foreach_copy_(self.low, self.masters)
        return loss


def optimizer(model: CapriMilliV2) -> tuple[MasterAdamW, torch.optim.lr_scheduler.LambdaLR]:
    """MasterAdamW on the WSD schedule."""
    opt = MasterAdamW(model)
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, lambda s: wsd(s + 1))


def compiled(
    model: CapriMilliV2, opt: MasterAdamW, train: Tensor, T: int
) -> tuple[Callable[[Tensor], Tensor], Callable[[Tensor], Tensor]]:
    """Losses in nats per character, compiled into CUDA graphs: of the training windows
    that begin at `starts`, and of a whole text read in consecutive windows."""
    for t in (train, *opt.masters):
        torch._dynamo.mark_static_address(t)  # no copy into the graph per replay
    span = torch.arange(T + 1, device="cuda")

    @torch.compile(mode="reduce-overhead", fullgraph=True, dynamic=False)
    def loss(starts: Tensor) -> Tensor:
        x = train[starts[:, None] + span]
        return F.cross_entropy(model(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten())

    @torch.compile(mode="reduce-overhead", fullgraph=True, dynamic=False)
    @torch.no_grad()
    def score(text: Tensor) -> Tensor:
        m = (len(text) - 1) // T * T
        return F.cross_entropy(model(text[:m].view(-1, T)).flatten(0, 1), text[1 : m + 1])

    return loss, score


def update(model: CapriMilliV2, opt: torch.optim.Optimizer, loss: Callable[[Tensor], Tensor], starts: Tensor) -> Tensor:
    """One AdamW update; the gradient of the LeRoPE offsets is capped at norm 1."""
    value = loss(starts)
    value.backward()
    g = model.offset.grad
    assert g is not None
    g.div_(g.norm().clamp_min(1.0))
    opt.step()
    opt.zero_grad(set_to_none=True)
    return value.detach()


@torch.no_grad()
def sample(model: CapriMilliV2, chars: Tensor, c: Config, n: int = 500) -> str:
    """`n` characters drawn after a newline. Each position is computed once: a KV cache keeps
    the keys and values of the last `context` positions of every visit, and the new position
    attends to them. Past `context`, keys of later blocks carry what their positions saw
    before the window, unlike a model rerun on the last `context` characters."""
    caches = torch.zeros(len(model.order), 2, 1, c.heads, c.context, c.width // c.heads, device="cuda")
    tokens = [(chars == ord("\n")).nonzero()[0].cuda()]
    for t in range(n):
        probs = model.step(tokens[-1], t, caches).softmax(-1)
        tokens.append(torch.multinomial(probs, 1)[:, 0])
    return bytes(chars[torch.cat(tokens).cpu()].tolist()).decode()


def main() -> None:
    torch.manual_seed(0)
    torch.backends.cuda.matmul.fp32_precision = "tf32"  # the backward products of Linear
    chars, train, valid, test = load(Path(__file__).with_name("tinyshakespeare.txt"))
    c = Config(len(chars))
    model = CapriMilliV2(c).cuda()
    opt, schedule = optimizer(model)
    loss, score = compiled(model, opt, train, c.context)
    total, start = torch.zeros((), device="cuda"), time.perf_counter()
    for step in range(1, UPDATES + 1):
        total += update(model, opt, loss, torch.randint(len(train) - c.context, (BATCH,), device="cuda"))
        schedule.step()
        if step % EVERY == 0:
            seconds = time.perf_counter() - start
            print(f"{step:6d}  train {total.item() / EVERY:.4f}  valid {score(valid).item():.4f}  {seconds:6.1f} s")
            total.zero_()
    print(f"test {score(test).item():.4f}\n{sample(model, chars, c)}")


if __name__ == "__main__":
    main()
