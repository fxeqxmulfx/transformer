"""Capri-Milli v2, the model of its Field Notes article, trained on the characters of
Tiny Shakespeare.

Stack mask 643: RMS-normalized tied embedding rows serve lookup and classifier,
and the FFN writes rms(Down(SiLU(Up x))). Attention mask 26 = 24 + 2: RMSNorm on
each projected Q and K head, then 1D LeRoPE, and RMSNorm on the attention write.
The blocks run in Capri-Centi's loop: the first, the middle ones `loops` times,
then the last. Both writes of every visit are scaled by 1/sqrt(2E), E visits.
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

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

RATE, UPDATES, EVERY, BATCH = 3e-3, 10_000, 250, 32
WARMUP, COOLDOWN = 0.01, 0.10  # fractions of UPDATES


@dataclass(frozen=True)
class Config:
    vocab: int
    width: int = 128
    heads: int = 4
    ffn: int = 512
    layers: int = 2  # stored blocks
    loops: int = 1  # how many times the middle blocks 1, ..., layers - 2 run
    context: int = 64
    row_eps: float = 1e-5  # RMSNorm of the table rows and of both writes
    qk_eps: float = 2.0**-23  # RMSNorm of each projected Q and K head
    rotary_base: float = 10000.0  # band b of a head turns by rotary_base^(-2b/head) * exp(offset b)


def visits(layers: int, loops: int) -> list[int]:
    """The block of each visit, in order: 0, the middle blocks `loops` times, then the last."""
    return [0] if layers == 1 else [0, *list(range(1, layers - 1)) * loops, layers - 1]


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
        self.heads, self.gamma = c.heads, 1 / math.sqrt(2 * len(visits(c.layers, c.loops)))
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
        self.order = visits(c.layers, c.loops)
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
        for i in self.order:
            x = self.blocks[i](x, cos, sin, self.ssmax[:T])
        return Logits.apply(x, table)

    def step(self, tokens: Tensor, t: int, caches: Tensor) -> Tensor:
        """Logits after `tokens` (batch,) at position t, each visit reading and filling its
        cache in `caches` (visits, 2, batch, heads, context, head width). LeRoPE turns by the
        absolute position, which leaves every score unchanged. SSMax takes the query's row in
        its window of at most `context` keys."""
        table = F.rms_norm(self.table, (self.width,), eps=self.row_eps)
        angle = t * (self.base * self.offset.exp())
        cos, sin, ssmax = angle.cos(), angle.sin(), self.ssmax[min(t, len(self.position) - 1)]
        x = F.embedding(tokens, table)[:, None]
        for i, cache in zip(self.order, caches):
            x = self.blocks[i](x, cos, sin, ssmax, cache, t)
        return Logits.apply(x[:, 0], table)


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
    """AdamW on FP32 masters of the model's BF16 parameters, kept here beside the moments:
    each step moves the BF16 gradients into the masters, updates them and rounds them back
    into the parameters. The FP32 parameters, the LeRoPE offsets and the SSMax gains, are
    updated in place and without weight decay."""

    def __init__(self, model: CapriMilliV2):
        self.low: list[Tensor] = [p for p in model.parameters() if p.dtype == torch.bfloat16]
        self.masters = [p.detach().float() for p in self.low]
        free = [p for p in model.parameters() if p.dtype != torch.bfloat16]
        groups = [{"params": self.masters}, {"params": free, "weight_decay": 0.0}]
        rate = torch.tensor(RATE, device=self.masters[0].device)  # a tensor, so a captured step reads its current value
        super().__init__(groups, lr=rate, betas=(0.9, 0.98), eps=1e-8, weight_decay=1e-4, fused=True, capturable=True)

    @torch.no_grad()
    def step(self, closure=None):
        for low, master in zip(self.low, self.masters):
            assert low.grad is not None
            master.grad, low.grad = low.grad.float(), None
        loss = super().step(closure)
        torch._foreach_copy_(self.low, self.masters)
        return loss


def optimizer(model: CapriMilliV2) -> tuple[MasterAdamW, torch.optim.lr_scheduler.LambdaLR]:
    """MasterAdamW on the WSD schedule."""
    opt = MasterAdamW(model)
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, lambda s: wsd(s + 1))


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


def graphed(model: CapriMilliV2, opt: MasterAdamW, loss: Callable[[Tensor], Tensor], total: Tensor, n: int, T: int) -> Callable[[], None]:
    """One whole update captured as a CUDA graph: random window starts in a text of length n,
    forward, backward, the offset cap, AdamW and the copy back into BF16, and the loss added
    into `total`. The caller has run a few updates first, so that nothing is compiled or
    allocated for the first time during the capture."""
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        total += update(model, opt, loss, torch.randint(n - T, (BATCH,), device="cuda"))
    return graph.replay


@torch.no_grad()
def sample(model: CapriMilliV2, chars: Tensor, c: Config, n: int = 500) -> str:
    """`n` characters drawn after a newline. Each position is computed once: a KV cache keeps
    the keys and values of the last `context` positions of every visit, and the new position
    attends to them. Past `context`, keys of later blocks carry what their positions saw
    before the window, unlike a model rerun on the last `context` characters."""
    shape = (len(model.order), 2, 1, c.heads, c.context, c.width // c.heads)
    caches = torch.zeros(shape, dtype=model.table.dtype, device="cuda")
    tokens = [(chars == ord("\n")).nonzero()[0].cuda()]
    for t in range(n):
        probs = model.step(tokens[-1], t, caches).softmax(-1)
        tokens.append(torch.multinomial(probs, 1)[:, 0])
    return bytes(chars[torch.cat(tokens).cpu()].tolist()).decode()


def main(seed: int = 0) -> None:
    torch.manual_seed(seed)
    chars, train, valid, test = load(Path(__file__).with_name("tinyshakespeare.txt"))
    c = Config(len(chars))
    model = CapriMilliV2(c).cuda()
    opt, schedule = optimizer(model)
    loss, score = compiled(model, train, c.context)
    total, start, warm = torch.zeros((), device="cuda"), time.perf_counter(), torch.cuda.Stream()
    warm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm):  # the first updates compile and allocate, off the capture's stream
        for _ in range(3):
            total += update(model, opt, loss, torch.randint(len(train) - c.context, (BATCH,), device="cuda"))
            schedule.step()
    torch.cuda.current_stream().wait_stream(warm)
    replay = graphed(model, opt, loss, total, len(train), c.context)
    for step in range(4, UPDATES + 1):
        replay()
        schedule.step()
        if step % EVERY == 0:
            seconds = time.perf_counter() - start
            print(f"{step:6d}  train {total.item() / EVERY:.4f}  valid {score(valid).item():.4f}  {seconds:6.1f} s")
            total.zero_()
    print(f"test {score(test).item():.4f}\n{sample(model, chars, c)}")


if __name__ == "__main__":
    main()
