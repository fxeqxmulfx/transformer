"""Capri-Milli MNIST in PyTorch: one causal transformer that reads black and white MNIST digits and draws them.

An example is one sequence of 789 tokens in one of two orders,

    recognition   IMAGE, 784 pixels, END_IMAGE, TEXT, digit, END_TEXT
    drawing       TEXT, digit, END_TEXT, IMAGE, 784 pixels, END_IMAGE

each pixel one token, BLACK or WHITE, visited by a snake: the rows from the top, the even ones from the left and the
odd ones from the right. Row t predicts row t + 1, and the last row END_OF_SEQUENCE. Every row sits at a point of a
plane: a word at row t before the image at (t, t), the pixel (y, x) at (c + y, c + x), c the row after IMAGE, and the
i-th row after the image at (c + 28 + i, c + 28 + i). Queries and keys turn by these points (2D rotary embeddings of
learned frequencies), and attention is causal in the row index t, which also sharpens it by ln(t + e).

A port of the Rust and CUDA program beside it (`../src`): the same model, initialization, objective and schedule, and
the same checkpoint format, so that each program reads the other's checkpoints.

    uv run capri_milli_mnist.py train --run ../runs/python-depth3-feedforward128 --depth 3 --feed-forward 128 \\
        --updates 30000
    uv run capri_milli_mnist.py eval --run ../runs/w128-d3-f128-u30000-wd0.1-lr0.003
    uv run capri_milli_mnist.py draw --run ../runs/w128-d3-f128-u30000-wd0.1-lr0.003 --guidance 2
"""

import argparse
import math
import struct
import time
import zlib
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as functional
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

SIDE = 28
PIXELS = SIDE * SIDE
ROWS = PIXELS + 5
# The vocabulary: TEXT, the digit d at 1 + d, END_TEXT, then the image's tokens.
TEXT, END_TEXT, IMAGE, BLACK, WHITE, END_IMAGE, END_OF_SEQUENCE = 0, 11, 12, 13, 14, 15, 16
VOCABULARY = 17
# The byte of MNIST from which a pixel is white, the ink.
THRESHOLD = 128
HEAD_WIDTH = 16
BANDS = HEAD_WIDTH // 2
# ε of every RMS, and c of the bounded SiLU c tanh(u / c) σ(u).
EPSILON = 1e-5
BOUND = 6.0
RECOGNITION, DRAWING = 0, 1


def snake(step: int) -> tuple[int, int]:
    """The pixel (y, x) at step `step` of the snake."""
    y, along = divmod(step, SIDE)
    return (y, along) if y % 2 == 0 else (y, SIDE - 1 - along)


# The index y * 28 + x of the pixel at each step of the snake.
SNAKE = torch.tensor([y * SIDE + x for y, x in map(snake, range(PIXELS))])


@dataclass(frozen=True)
class Order:
    """The rows of one order: the row of IMAGE, whose next rows are the pixels, the row of TEXT, whose next row is
    the digit, and the point (y, x) of each row."""

    image_row: int
    text_row: int
    positions: tuple[tuple[int, int], ...]


def make_order(drawing: bool) -> Order:
    image_row = 3 if drawing else 0
    corner = image_row + 1
    positions = []
    for row in range(ROWS):
        step = row - corner
        if 0 <= step < PIXELS:
            y, x = snake(step)
            positions.append((corner + y, corner + x))
        elif row < corner:
            positions.append((row, row))
        else:
            after = corner + SIDE + step - PIXELS
            positions.append((after, after))
    return Order(image_row, 0 if drawing else PIXELS + 2, tuple(positions))


ORDERS = (make_order(drawing=False), make_order(drawing=True))


def sequences(drawing: bool, digits: torch.Tensor, pixels: torch.Tensor) -> torch.Tensor:
    """The tokens [N, 789] of N examples in one order, of `digits` [N] and `pixels` [N, 784]: 1 for white, in the
    snake's order."""
    count = digits.shape[0]

    def column(token: int) -> torch.Tensor:
        return torch.full((count, 1), token, dtype=torch.long, device=digits.device)

    image = torch.cat([column(IMAGE), BLACK + pixels.long(), column(END_IMAGE)], 1)
    words = torch.cat([column(TEXT), 1 + digits.long().view(count, 1), column(END_TEXT)], 1)
    return torch.cat([words, image] if drawing else [image, words], 1)


def next_tokens(tokens: torch.Tensor) -> torch.Tensor:
    """What each row predicts: the next row's token, and END_OF_SEQUENCE after the last."""
    return torch.cat([tokens[:, 1:], torch.full_like(tokens[:, :1], END_OF_SEQUENCE)], 1)


@dataclass
class Digits:
    pixels: torch.Tensor  # [N, 784] uint8, 1 for white, in the snake's order
    labels: torch.Tensor  # [N] long


def read_digits(directory: Path, name: str) -> tuple[torch.Tensor, torch.Tensor]:
    """The images [N, 784] (bytes, row by row) and labels [N] of MNIST's IDX files `{name}-images-idx3-ubyte` and
    `{name}-labels-idx1-ubyte`."""
    images = (directory / f"{name}-images-idx3-ubyte").read_bytes()
    labels = (directory / f"{name}-labels-idx1-ubyte").read_bytes()
    magic, count, height, width = struct.unpack(">4I", images[:16])
    if (magic, height, width) != (0x803, SIDE, SIDE) or struct.unpack(">2I", labels[:8]) != (0x801, count):
        raise ValueError(f"{directory}: no MNIST files named {name}")
    image_bytes = torch.frombuffer(bytearray(images[16:]), dtype=torch.uint8).view(count, PIXELS)
    return image_bytes, torch.frombuffer(bytearray(labels[8:]), dtype=torch.uint8).long()


def in_snake_order(image_bytes: torch.Tensor) -> torch.Tensor:
    """Black and white pixels [N, 784], 1 for white, in the snake's order, of images [N, 784] row by row."""
    return (image_bytes >= THRESHOLD)[:, SNAKE.to(image_bytes.device)].to(torch.uint8)


def row_by_row(pixels: torch.Tensor) -> torch.Tensor:
    """Pixels in the snake's order put back row by row."""
    images = torch.zeros_like(pixels)
    images[:, SNAKE.to(pixels.device)] = pixels
    return images


def splits(directory: Path, device: torch.device) -> dict[str, Digits]:
    """The first 50,000 training digits for training, the last 10,000 for validation, and the 10,000 of the test."""
    train_bytes, train_labels = read_digits(directory, "train")
    test_bytes, test_labels = read_digits(directory, "t10k")
    kept = train_labels.shape[0] - 10_000

    def digits(image_bytes: torch.Tensor, labels: torch.Tensor) -> Digits:
        return Digits(in_snake_order(image_bytes).to(device), labels.to(device))

    return {
        "train": digits(train_bytes[:kept], train_labels[:kept]),
        "validation": digits(train_bytes[kept:], train_labels[kept:]),
        "test": digits(test_bytes, test_labels),
    }


def normalize(values: torch.Tensor) -> torch.Tensor:
    """values / rms(values) over the last axis, with ε, in float32."""
    values = values.float()
    return values * torch.rsqrt(values.square().mean(-1, keepdim=True) + EPSILON)


def bounded_silu(values: torch.Tensor) -> torch.Tensor:
    """c tanh(u / c) σ(u): SiLU, whose growth stops near c = 6."""
    values = values.float()
    return BOUND * torch.tanh(values / BOUND) * torch.sigmoid(values)


def rotate(vectors: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor) -> torch.Tensor:
    """Turns the plane of the channels (j, j + 8) of each head by the angle of band j."""
    low, high = vectors[..., :BANDS], vectors[..., BANDS:]
    return torch.cat([cosine * low - sine * high, sine * low + cosine * high], -1)


def causal(sequence, head, query, key):
    return query >= key


def attend(queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    """Causal attention [N, heads, T, 16], the queries scaled already. Compiled, a FlexAttention kernel made for heads
    of 16 channels over blocks of 64 rows, twice as fast as flash attention, which pads them to 32; eager, the fused
    kernel of scaled_dot_product_attention, since FlexAttention would hold every score."""
    if not torch.compiler.is_compiling():
        return functional.scaled_dot_product_attention(queries, keys, values, is_causal=True, scale=1.0)
    length = queries.shape[2]
    mask = create_block_mask(causal, None, None, length, length, device=queries.device, BLOCK_SIZE=64)
    return flex_attention(queries, keys, values, block_mask=mask, scale=1.0)


def row_scale(rows: torch.Tensor) -> torch.Tensor:
    """ln(t + e) / √16 of the causal index t: the attention of later rows is sharper."""
    return torch.log(rows.float() + math.e) / math.sqrt(HEAD_WIDTH)


class CapriMilli(torch.nn.Module):
    """E blocks over a residual stream of `width` channels, without a norm before them: each adds γ rms(·) of its
    attention and of its feed-forward layer, γ = 1/√(2E). Queries and keys are RMS-normalized per head and turned by
    2D rotary embeddings; the logits are the stream times the RMS-normalized embedding Ê."""

    def __init__(self, width: int = 128, heads: int = 8, depth: int = 4, inner: int = 512) -> None:
        super().__init__()
        if width != heads * HEAD_WIDTH:
            raise ValueError(f"heads of {HEAD_WIDTH} channels: width {width} and {heads} heads")
        self.width, self.heads, self.depth, self.inner = width, heads, depth, inner
        self.gamma = 1 / math.sqrt(2 * depth)

        def matrices(rows: int, columns: int) -> torch.nn.ParameterList:
            return torch.nn.ParameterList(torch.nn.Parameter(torch.empty(rows, columns)) for _ in range(depth))

        self.embedding = torch.nn.Parameter(torch.empty(VOCABULARY, width))
        self.delta = torch.nn.Parameter(torch.zeros(BANDS))
        self.query_key_value = matrices(width, 3 * width)
        self.output = matrices(width, width)
        self.up = matrices(width, inner)
        self.down = matrices(inner, width)
        self.gain = torch.nn.ParameterList(torch.nn.Parameter(torch.ones(heads)) for _ in range(depth))
        # base_j = −(4/16) ln(10000) ⌊j/2⌋, its factor rounded to float32 as the Rust program rounds it.
        factor = torch.tensor(-(4 / HEAD_WIDTH) * math.log(10000), dtype=torch.float32)
        self.register_buffer("base", factor * (torch.arange(BANDS) // 2).float(), persistent=False)
        # Band j turns by y if j is even, by x if it is odd.
        self.register_buffer("axis", torch.arange(BANDS) % 2, persistent=False)
        positions = torch.tensor([each.positions for each in ORDERS], dtype=torch.float32)
        self.register_buffer("positions", positions, persistent=False)

    def initialize(self, seed: int) -> None:
        """Emb, W_qkv, W_O, W_up ~ N(0, 1/width), W_down ~ N(0, 1/inner), δ = 0 and κ = 1."""
        generator = torch.Generator().manual_seed(seed)
        narrow, wide = 1 / math.sqrt(self.width), 1 / math.sqrt(self.inner)
        with torch.no_grad():
            for tensor, deviation in [(self.embedding, narrow)] + [
                pair
                for block in range(self.depth)
                for pair in [
                    (self.query_key_value[block], narrow),
                    (self.output[block], narrow),
                    (self.up[block], narrow),
                    (self.down[block], wide),
                ]
            ]:
                tensor.copy_(torch.randn(tensor.shape, generator=generator) * deviation)
            self.delta.zero_()
            for gain in self.gain:
                gain.fill_(1.0)

    def ordered(self) -> list[torch.nn.Parameter]:
        """The parameters in the order of a checkpoint: Emb, δ, then of each block W_qkv, W_O, W_up, W_down, κ."""
        tensors = [self.embedding, self.delta]
        for block in range(self.depth):
            tensors += [self.query_key_value[block], self.output[block], self.up[block], self.down[block]]
            tensors.append(self.gain[block])
        return tensors

    def turn(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """cos θ and sin θ [..., 1, BANDS] of points [..., 2]: θ_j = (y or x) exp(δ_j + base_j)."""
        angles = positions[..., self.axis] * torch.exp(self.delta + self.base)
        return angles.cos().unsqueeze(-2), angles.sin().unsqueeze(-2)

    def lower(self, device: torch.device) -> torch.dtype:
        """The precision of the products: FP16 on the GPU, as the Rust program has it; the stream, the norms and the
        logits stay float32."""
        return torch.float16 if device.type == "cuda" else torch.float32

    def forward(self, tokens: torch.Tensor, orders: torch.Tensor) -> torch.Tensor:
        """The logits [N, T, VOCABULARY] of the first T rows of N sequences, sequence n in order `orders[n]`."""
        count, length = tokens.shape
        lower = self.lower(tokens.device)
        with torch.autocast(tokens.device.type, dtype=lower, enabled=lower != torch.float32):
            table = normalize(self.embedding)
            stream = table[tokens]
            cosine, sine = self.turn(self.positions[orders, :length])
            scale = row_scale(torch.arange(length, device=tokens.device)).view(1, length, 1, 1)
            for block in range(self.depth):
                projected = (stream @ self.query_key_value[block]).view(count, length, 3, self.heads, HEAD_WIDTH)
                gain = self.gain[block].view(1, 1, self.heads, 1) * scale
                queries = rotate(normalize(projected[:, :, 0]), cosine, sine) * gain
                keys = rotate(normalize(projected[:, :, 1]), cosine, sine)
                attended = attend(*(part.transpose(1, 2).to(lower) for part in (queries, keys, projected[:, :, 2])))
                attended = attended.transpose(1, 2).reshape(count, length, self.width)
                stream = stream + self.gamma * normalize(attended @ self.output[block])
                stream = stream + self.gamma * normalize(bounded_silu(stream @ self.up[block]) @ self.down[block])
        return stream @ table.T

    def step(
        self, tokens: torch.Tensor, rows: torch.Tensor, orders: torch.Tensor, cache: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One row of each of N sequences, the token `tokens[n]` at row `rows[n]` of order `orders[n]`, reading the
        keys and values of the earlier rows from `cache` [depth, 2, N, heads, ROWS, 16]. The row's logits
        [N, VOCABULARY], and its keys and values [N, depth, 2, heads, 16] for the cache."""
        count = tokens.shape[0]
        lower = self.lower(tokens.device)
        with torch.autocast(tokens.device.type, dtype=lower, enabled=lower != torch.float32):
            table = normalize(self.embedding)
            stream = table[tokens]
            cosine, sine = self.turn(self.positions[orders, rows])
            scale = row_scale(rows).view(count, 1, 1)
            earlier = torch.arange(ROWS, device=tokens.device).view(1, 1, ROWS) < rows.view(count, 1, 1)
            fresh = []
            for block in range(self.depth):
                projected = (stream @ self.query_key_value[block]).view(count, 3, self.heads, HEAD_WIDTH)
                gain = self.gain[block].view(1, self.heads, 1) * scale
                queries = (rotate(normalize(projected[:, 0]), cosine, sine) * gain).to(lower)
                keys = rotate(normalize(projected[:, 1]), cosine, sine).to(lower)
                values = projected[:, 2].to(lower)
                scores = torch.einsum("nhc,nhtc->nht", queries, cache[block, 0]).float()
                scores = scores.masked_fill(~earlier, -math.inf)
                own = (queries.float() * keys.float()).sum(-1, keepdim=True)
                weights = torch.softmax(torch.cat([scores, own], -1), -1)
                attended = torch.einsum("nht,nhtc->nhc", weights[..., :ROWS].to(lower), cache[block, 1])
                attended = attended.float() + weights[..., ROWS:] * values.float()
                stream = stream + self.gamma * normalize(attended.reshape(count, self.width) @ self.output[block])
                stream = stream + self.gamma * normalize(bounded_silu(stream @ self.up[block]) @ self.down[block])
                fresh.append(torch.stack([keys, values], 1))
        return stream @ table.T, torch.stack(fresh, 1)


def objective(model: CapriMilli, tokens: torch.Tensor, orders: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Σ CE over every row of the sequences, and its parts [4]: of the digit and of the rest, in recognition, then
    in drawing."""
    targets = next_tokens(tokens)
    logits = model(tokens, orders)
    entropies = functional.cross_entropy(logits.reshape(-1, VOCABULARY), targets.reshape(-1), reduction="none")
    entropies = entropies.view(tokens.shape)
    text = (targets > TEXT) & (targets < END_TEXT)
    drawing = (orders == DRAWING).view(-1, 1)
    parts = [
        (entropies * mask).sum()
        for mask in (text & ~drawing, ~text & ~drawing, text & drawing, ~text & drawing)
    ]
    return entropies.sum(), torch.stack(parts).detach()


def rate(peak: float, updates: int, warmup_percent: int, step: int) -> float:
    """The learning rate of update `step`, 1 to `updates`: a linear rise over ⌊K p / 100⌋ updates, at least one,
    the peak, and a cosine over the last ⌊K / 10⌋ that would reach 0 at update K + 1."""
    warm = max(updates * warmup_percent // 100, 1)
    cool = updates // 10
    start = updates - cool
    if step <= start:
        return peak * min(step / warm, 1.0)
    return peak / 2 * (1 + math.cos(math.pi * (step - start) / (cool + 1)))


class Examples:
    """The training digits read in a line across epochs, shuffled afresh each epoch by a generator of seed
    `seed + epoch`, which depends on the epoch alone."""

    def __init__(self, count: int, seed: int, device: torch.device) -> None:
        self.count, self.seed, self.device = count, seed, device
        self.epoch, self.permutation = -1, torch.empty(0)

    def take(self, start: int, size: int) -> torch.Tensor:
        pieces = []
        while size > 0:
            epoch, offset = divmod(start, self.count)
            if epoch != self.epoch:
                generator = torch.Generator(self.device).manual_seed(self.seed + epoch)
                self.permutation = torch.randperm(self.count, generator=generator, device=self.device)
                self.epoch = epoch
            piece = min(size, self.count - offset)
            pieces.append(self.permutation[offset : offset + piece])
            start, size = start + piece, size - piece
        return torch.cat(pieces)


@torch.no_grad()
def recognize(forward, pixels: torch.Tensor, chunk: int = 1000) -> torch.Tensor:
    """The log-probabilities [N, 10] of the ten digits after each image, at the TEXT row of recognition: the
    softmax over the whole vocabulary. The rows after TEXT do not reach it and are not run."""
    length = ORDERS[RECOGNITION].text_row + 1
    answers = []
    for start in range(0, pixels.shape[0], chunk):
        part = pixels[start : start + chunk]
        zeros = torch.zeros(part.shape[0], dtype=torch.long, device=part.device)
        logits = forward(sequences(False, zeros, part)[:, :length], zeros)[:, -1]
        answers.append(torch.log_softmax(logits.float(), -1)[:, 1:11])
    return torch.cat(answers)


@torch.no_grad()
def evaluate(forward, digits: Digits, chunk: int = 500) -> dict[str, float]:
    """Recognition's accuracy and digit cross-entropy, and the image's nats in either order: after the image alone,
    and after its digit."""
    count = digits.labels.shape[0]
    log_probabilities = recognize(forward, digits.pixels)
    accuracy = (log_probabilities.argmax(1) == digits.labels).double().mean().item()
    digit = -log_probabilities.gather(1, digits.labels.view(-1, 1)).double().sum().item() / count
    nats = [0.0, 0.0]
    for order in (RECOGNITION, DRAWING):
        for start in range(0, count, chunk):
            pixels, labels = digits.pixels[start : start + chunk], digits.labels[start : start + chunk]
            tokens = sequences(order == DRAWING, labels, pixels)
            targets = next_tokens(tokens)
            logits = forward(tokens, torch.full_like(labels, order))
            entropies = functional.cross_entropy(logits.reshape(-1, VOCABULARY), targets.reshape(-1), reduction="none")
            image = ~((targets > TEXT) & (targets < END_TEXT)).reshape(-1)
            nats[order] += entropies[image].double().sum().item() / count
    return {"accuracy": accuracy, "digit_cross_entropy": digit, "image_nats": nats[0], "given_image_nats": nats[1]}


@torch.no_grad()
def draw(
    model: CapriMilli,
    digits: torch.Tensor,
    guidance: float = 1.0,
    temperature: float = 1.0,
    seed: int = 17,
    step=None,
    alone: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draws an image of each of `digits` [N] in the drawing order, pixel after pixel in the snake's order, each
    sampled from the log-odds of WHITE against BLACK at the row before it, one row a step with a cache of keys and
    values. With `guidance` g the log-odds are alone + g (given − alone): `given` after the digit, `alone` after the
    image's pixels only, in the recognition order, worked out beside it unless g is 1 (or `alone` says so). They are
    divided by `temperature` before the sigmoid. The images [N, 784], 1 for white, row by row, and the
    log-probability of each under the model after its digit, whatever the sampling."""
    step = step or model.step
    device = digits.device
    count = digits.shape[0]
    both = guidance != 1.0 if alone is None else alone
    orders = torch.full((count * (2 if both else 1),), DRAWING, device=device)
    orders[count:] = RECOGNITION
    total = orders.shape[0]
    every = torch.arange(total, device=device)
    # The row of the first pixel: 4 in drawing, after TEXT, digit, END_TEXT, IMAGE; 1 in recognition.
    first = torch.where(orders == DRAWING, ORDERS[DRAWING].image_row + 1, ORDERS[RECOGNITION].image_row + 1)
    generator = torch.Generator(device).manual_seed(seed)
    uniforms = torch.rand(PIXELS, count, generator=generator, device=device)
    # What a step changes, in place, so that a CUDA graph of one step can replay it.
    shape = (model.depth, 2, total, model.heads, ROWS, HEAD_WIDTH)
    cache = torch.zeros(shape, dtype=model.lower(device), device=device)
    pixel = torch.zeros(1, dtype=torch.long, device=device)
    previous = torch.full((total,), IMAGE, device=device)
    pixels = torch.zeros(count, PIXELS, dtype=torch.uint8, device=device)
    log_probability = torch.zeros(count, dtype=torch.float64, device=device)

    def advance() -> None:
        """Samples pixel `pixel` of every drawing from the row before it, and moves on to the next."""
        rows = first - 1 + pixel
        logits, fresh = step(previous, rows, orders, cache)
        cache[:, :, every, :, rows] = fresh
        odds = (logits[:, WHITE] - logits[:, BLACK]).float()
        given = odds[:count]
        steered = odds[count:] + guidance * (given - odds[count:]) if both else given
        white = uniforms.index_select(0, pixel).view(count) < torch.sigmoid(steered / temperature)
        log_probability.add_(functional.logsigmoid(torch.where(white, given, -given)).double())
        pixels.index_copy_(1, pixel, white.view(count, 1).to(torch.uint8))
        previous.copy_((BLACK + white.long()).repeat(total // count))
        pixel.add_(1)

    run = advance
    if device.type == "cuda":
        # Warm up on a side stream, as a capture needs, then start again from nothing.
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                advance()
        torch.cuda.current_stream().wait_stream(side)
        for state in (cache, pixel, pixels, log_probability):
            state.zero_()
        previous.fill_(IMAGE)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            advance()
        run = graph.replay
    # The drawing order's words before IMAGE; the recognition order has none, and meanwhile runs its row 0, IMAGE,
    # whose keys and values are the same each time.
    words = torch.stack([torch.full_like(digits, TEXT), 1 + digits, torch.full_like(digits, END_TEXT)], 1)
    for row in range(3):
        tokens = torch.cat([words[:, row], torch.full((total - count,), IMAGE, device=device)])
        rows = torch.where(orders == DRAWING, row, 0)
        cache[:, :, every, :, rows] = step(tokens, rows, orders, cache)[1]
    for _ in range(PIXELS):
        run()
    return row_by_row(pixels), log_probability


MAGIC, MAGIC_WITHOUT_DECAY = b"CMM2", b"CMM1"
SETTINGS = (
    "width", "heads", "depth", "inner", "batch", "updates", "seed",
    "rate_millionths", "warmup_percent", "weight_decay_millionths",
)  # fmt: skip


def read_checkpoint(path: Path) -> tuple[dict[str, int], list[int], torch.Tensor]:
    """A checkpoint of either program: its settings; AdamW's steps, the updates done, the loss scale's bits and its
    clean updates; the parameters and AdamW's two moments [3, total], in the order of `CapriMilli.ordered`."""
    data = path.read_bytes()
    kept = {MAGIC: len(SETTINGS), MAGIC_WITHOUT_DECAY: len(SETTINGS) - 1}.get(data[:4])
    if kept is None:
        raise ValueError(f"{path} is no checkpoint of Capri-Milli MNIST")
    header = 4 + 8 * (kept + 4)
    words = struct.unpack(f"<{kept + 4}Q", data[4:header])
    # A checkpoint without the weight decay was written with 0.1 of it.
    settings = dict(zip(SETTINGS, list(words[:kept]) + [100_000] * (len(SETTINGS) - kept)))
    return settings, list(words[kept:]), torch.frombuffer(bytearray(data[header:]), dtype=torch.float32).view(3, -1)


def unflatten(tensors: list[torch.Tensor], flat: torch.Tensor) -> None:
    if flat.numel() != sum(tensor.numel() for tensor in tensors):
        raise ValueError(f"{flat.numel()} values for {sum(tensor.numel() for tensor in tensors)} parameters")
    with torch.no_grad():
        for tensor, piece in zip(tensors, flat.split([tensor.numel() for tensor in tensors])):
            tensor.copy_(piece.view(tensor.shape))


def flatten(tensors: list[torch.Tensor]) -> torch.Tensor:
    return torch.cat([tensor.detach().float().reshape(-1).cpu() for tensor in tensors])


def load_model(path: Path, device: torch.device) -> CapriMilli:
    """The model of a checkpoint, of either program."""
    settings, _, state = read_checkpoint(path)
    model = CapriMilli(settings["width"], settings["heads"], settings["depth"], settings["inner"])
    unflatten(model.ordered(), state[0])
    return model.to(device).eval()


def settings_of(options: argparse.Namespace) -> list[int]:
    return [
        options.width, options.heads, options.depth, options.feed_forward, options.batch, options.updates,
        options.seed, round(options.learning_rate * 1e6), options.warmup_percent, round(options.weight_decay * 1e6),
    ]  # fmt: skip


def write_checkpoint(
    path: Path, model: CapriMilli, optimizer: torch.optim.Optimizer, options: argparse.Namespace, done: int
) -> None:
    """The parameters, AdamW's moments and the counts, in the Rust program's format, through a file renamed into
    place. The loss scale is 1: this program does not scale its loss."""
    parameters = model.ordered()
    states = [optimizer.state.get(parameter, {}) for parameter in parameters]
    moments = [
        flatten([state.get(name, torch.zeros_like(parameter)) for state, parameter in zip(states, parameters)])
        for name in ("exp_avg", "exp_avg_sq")
    ]
    steps = int(states[0]["step"]) if "step" in states[0] else 0
    words = settings_of(options) + [steps, done, 0x3F80_0000, 0]
    temporary = path.with_suffix(".bin.partial")
    temporary.write_bytes(
        MAGIC + struct.pack(f"<{len(words)}Q", *words) + torch.cat([flatten(parameters)] + moments).numpy().tobytes()
    )
    temporary.replace(path)


def resume(path: Path, model: CapriMilli, optimizer: torch.optim.Optimizer, options: argparse.Namespace) -> int:
    """Reads a checkpoint of the same settings into the model and AdamW; the updates done."""
    settings, counts, state = read_checkpoint(path)
    if list(settings.values()) != settings_of(options):
        raise ValueError(f"{path} was written with {settings}")
    parameters = model.ordered()
    unflatten(parameters, state[0])
    sizes = [parameter.numel() for parameter in parameters]
    device = parameters[0].device
    for parameter, first, second in zip(parameters, state[1].split(sizes), state[2].split(sizes)):
        optimizer.state[parameter] = {
            "step": torch.tensor(float(counts[0]), dtype=torch.float32, device=device),
            "exp_avg": first.view(parameter.shape).to(device).clone(),
            "exp_avg_sq": second.view(parameter.shape).to(device).clone(),
        }
    return counts[1]


def write_png(path: Path, image: torch.Tensor) -> None:
    """A grayscale PNG of an image [height, width] of bytes."""
    height, width = image.shape
    raw = b"".join(b"\x00" + bytes(row) for row in image.cpu().to(torch.uint8).tolist())

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">2I5B", width, height, 8, 0, 0, 0, 0)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    )


def sheet(rows: list[torch.Tensor], scale: int = 2, gap: int = 2) -> torch.Tensor:
    """Rows of images [k, 784] (1 for white, row by row) side by side on a gray sheet."""
    cell = SIDE * scale + gap
    columns = max(row.shape[0] for row in rows)
    canvas = torch.full((len(rows) * cell + gap, columns * cell + gap), 96, dtype=torch.uint8)
    for line, images in enumerate(rows):
        for column, image in enumerate(images.cpu()):
            block = (image.view(SIDE, SIDE) * 255).repeat_interleave(scale, 0).repeat_interleave(scale, 1)
            top, left = gap + line * cell, gap + column * cell
            canvas[top : top + SIDE * scale, left : left + SIDE * scale] = block
    return canvas


def device_of() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def report(name: str, values: dict[str, float]) -> None:
    print(name, " ".join(f"{key}={value:.6g}" for key, value in values.items()), flush=True)


def train(options: argparse.Namespace) -> None:
    device = device_of()
    torch.backends.cuda.matmul.allow_tf32 = True
    data = splits(options.data, device)
    train_digits = data["train"]
    model = CapriMilli(options.width, options.heads, options.depth, options.feed_forward)
    model.initialize(options.seed)
    model.to(device)
    kept = [model.delta, *model.gain]
    decayed = [parameter for parameter in model.ordered() if all(parameter is not other for other in kept)]
    optimizer = torch.optim.AdamW(
        [{"params": decayed, "weight_decay": options.weight_decay}, {"params": kept, "weight_decay": 0.0}],
        lr=0.0,
        betas=(0.9, 0.98),
        eps=1e-8,
        fused=device.type == "cuda",
    )
    options.run.mkdir(parents=True, exist_ok=True)
    checkpoint = options.run / "model.bin"
    done = 0
    if options.resume:
        done = resume(checkpoint, model, optimizer, options)
    elif checkpoint.exists():
        raise SystemExit(f"{checkpoint} exists: pass --resume")
    compiled_objective = torch.compile(objective, dynamic=False) if options.compile else objective
    # The FP16 gradient of Σ CE at a loss scale of 1, as the Rust program starts: the mean's times the batch. An
    # update whose gradient is not finite is skipped and the scale halves; it does not grow again.
    scaler = torch.amp.GradScaler(device.type, init_scale=float(options.batch), growth_interval=1 << 62)
    forward = torch.compile(model, dynamic=False) if options.compile else model
    batch = options.batch
    examples = Examples(train_digits.labels.shape[0], options.seed, device)
    recognizing = (batch + 1) // 2
    orders = torch.cat([torch.zeros(recognizing, dtype=torch.long), torch.ones(batch - recognizing, dtype=torch.long)])
    orders = orders.to(device)
    report("start", {"parameters": sum(p.numel() for p in model.ordered()), "updates": options.updates, "done": done})
    last = options.updates if options.steps is None else min(options.updates, done + options.steps)
    # The seconds of training alone, without the validations.
    start, seen, aside = time.perf_counter(), 0, 0.0
    while done < last:
        chosen = examples.take(done * batch, batch)
        first, second = chosen[0::2], chosen[1::2]
        tokens = torch.cat([
            sequences(False, train_digits.labels[first], train_digits.pixels[first]),
            sequences(True, train_digits.labels[second], train_digits.pixels[second]),
        ])  # fmt: skip
        total, parts = compiled_objective(model, tokens, orders)
        scaler.scale(total / batch).backward()
        learning_rate = rate(options.learning_rate, options.updates, options.warmup_percent, done + 1)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        done, seen = done + 1, seen + batch
        if done == 1 or done % options.log_every == 0 or done == last:
            parts = parts.tolist()
            elapsed = time.perf_counter() - start - aside
            report(
                "update",
                {
                    "update": done,
                    "epoch": done * batch / train_digits.labels.shape[0],
                    "loss": total.item() / batch,
                    "digit_cross_entropy": parts[0] / recognizing,
                    "image_nats": parts[1] / recognizing,
                    "prior_digit_cross_entropy": parts[2] / (batch - recognizing),
                    "given_image_nats": parts[3] / (batch - recognizing),
                    "learning_rate": learning_rate,
                    "loss_scale": scaler.get_scale() / batch,
                    "seconds": elapsed,
                    "images_per_second": seen / elapsed,
                },
            )
        if options.evaluate_every and done % options.evaluate_every == 0 and done < options.updates:
            paused = time.perf_counter()
            log_probabilities = recognize(forward, data["validation"].pixels)
            accuracy = (log_probabilities.argmax(1) == data["validation"].labels).double().mean().item()
            report("validation", {"update": done, "accuracy": accuracy})
            aside += time.perf_counter() - paused
        if done % options.save_every == 0 or done == last:
            write_checkpoint(checkpoint, model, optimizer, options, done)
    if done < options.updates:
        return
    for split in ("validation", "test"):
        report(split, evaluate(forward, data[split]))
    write_sheet(model, options, options.run / f"drawings-python-seed{options.seed}.png")


def write_sheet(model: CapriMilli, options: argparse.Namespace, path: Path, judge=None) -> None:
    """Draws `samples` of each digit, reads them back, and writes the first ten of each digit on a sheet."""
    device = model.embedding.device
    samples = getattr(options, "samples", 10)
    guidance, temperature = getattr(options, "guidance", 1.0), getattr(options, "temperature", 1.0)
    digits = torch.arange(10, device=device).repeat_interleave(samples)
    start = time.perf_counter()
    step = torch.compile(model.step, dynamic=False) if options.compile else model.step
    images, log_probability = draw(model, digits, guidance, temperature, options.seed, step)
    seconds = time.perf_counter() - start
    pixels = in_snake_order(images * 255)
    values = {"drawings": digits.shape[0], "guidance": guidance, "temperature": temperature}
    values["read_as_asked"] = (recognize(model, pixels).argmax(1) == digits).sum().item()
    if judge is not None:
        values["judge_read_as_asked"] = (recognize(judge, pixels).argmax(1) == digits).sum().item()
    values |= {"mean_log_probability": log_probability.mean().item(), "seconds": seconds}
    report("drawings", values)
    write_png(path, sheet([images[digits == digit][:10] for digit in range(10)]))
    print(f"sheet={path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("train", "eval", "draw"))
    parser.add_argument("--data", type=Path, default=Path(__file__).parent.parent / "data")
    parser.add_argument("--run", type=Path, required=True, help="the run's directory, which holds model.bin")
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--feed-forward", type=int, default=512, help="the inner width of the feed-forward layer")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--updates", type=int, default=20_000, help="the updates of the schedule")
    parser.add_argument("--steps", type=int, help="the updates to run now, of those left; all if not given")
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--warmup-percent", type=int, default=2)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--evaluate-every", type=int, default=1000, help="validation accuracy; 0 for never")
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-compile", dest="compile", action="store_false")
    parser.add_argument("--samples", type=int, default=10, help="drawings of each digit")
    parser.add_argument("--guidance", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--judge", type=Path, help="a run whose model reads the drawings too")
    options = parser.parse_args()
    if options.mode == "train":
        return train(options)
    device = device_of()
    model = load_model(options.run / "model.bin", device)
    if options.mode == "eval":
        data = splits(options.data, device)
        forward = torch.compile(model, dynamic=False) if options.compile else model
        for split in ("validation", "test"):
            report(split, evaluate(forward, data[split]))
        return
    judge = load_model(options.judge / "model.bin", device) if options.judge else None
    label = f"python-seed{options.seed}-t{options.temperature:g}-g{options.guidance:g}"
    write_sheet(model, options, options.run / f"drawings-{label}.png", judge)


if __name__ == "__main__":
    main()
