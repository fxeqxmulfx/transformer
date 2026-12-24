# Capri-Milli MNIST

**Question.** The Capri-Centi models read a digit through tiles and drew few digits that a reader takes for the one
asked: 16 and 28 of 100 in [`capri_centi_image_recognize`](../capri_centi_image_recognize). Does a small model that
reads every pixel as a token of its own, with nothing compressed, learn to recognize MNIST digits and to draw the digit
it is asked for? The targets: 99% of the test digits recognized by the smallest model that can, and 99% of its
drawings read as the digit asked.

## The model

Capri-Milli v3 of [`capri_milli_v3`](../capri_milli_v3) without its loop: each block runs once, `γ = 1/√(2L)`, with
SSMax per block and head, q and k normalized by their RMS, bounded-silu `c tanh(u/c) σ(u)` with `c = 6`, an RMS-normalized
write on each residual branch and the RMS-normalized tied table Ê for the logits. Its positions are the 2D LeRoPE of
Capri-Centi v5 ([`capri_centi_v5`](../capri_centi_v5)): band `j` of a head turns by `(y, x)[j mod 2] exp(δ_j + base_j)`.

An example is one causal sequence of 789 tokens, of 17 kinds: TEXT, ten digits, END_TEXT, IMAGE, BLACK, WHITE,
END_IMAGE and END_OF_SEQUENCE.

- A pixel is WHITE where MNIST's byte is at least 128, the ink, and BLACK elsewhere.
- The 784 pixels follow one snake that visits each pixel once: the rows from the top, the even ones from the left and
  the odd ones from the right, so that each step goes to a neighbour. No tile, no overlap, no summary row.
- Recognition is `IMAGE, 784 pixels, END_IMAGE, TEXT, digit, END_TEXT`; drawing is `TEXT, digit, END_TEXT, IMAGE, 784
  pixels, END_IMAGE`. Each row predicts the next, the last one END_OF_SEQUENCE. The even examples of a batch recognize
  and the odd ones draw, as in Capri-Centi.
- Each row has two indices. Its place in the sequence, 0 to 788, sets the causal order and SSMax's `ln(t + e)`. Its 2D
  position sets the rotation: a token at row `t` up to IMAGE sits at `(t, t)`, the pixel `(i, j)` at `(c + i, c + j)`
  with `c` the row after IMAGE, and the rows after the image go on along the diagonal past the canvas's corner.

The first model is of width 128, 4 blocks, 8 heads of 16 channels and feed-forward width 512: 788,648 parameters, of
which 2,176 in Emb. The runs below change the depth and the feed-forward width.

Recognition takes the most probable of the ten digit tokens at the TEXT row, from the softmax over the whole vocabulary.
`draw` asks for each digit in the drawing order and samples each pixel once, in the snake's order, from the log-odds of
WHITE against BLACK at the row before it. By default these are the model's own, `given`, after the digit. With
`--guidance g`, classifier-free guidance, they are `alone + g (given − alone)`, where `alone` is the log-odds after
the pixels only, from the recognition order, whose image comes before any digit: above 1 the pixel leans further
toward what tells the digit asked apart. `--temperature T` divides the log-odds by `T`. The drawing model then reads
each drawing in the recognition order, and with `--judge` another model reads it too; a drawing counts when it is read
as the digit that was asked. One sheet puts the first ten drawings of each digit in columns 0 to 9, another the
drawings misread.

## The program

The GPU code is that of `capri_centi_v5`, a path dependency: its products, attention, rows and AdamW kernels for
kernite 0.11.0, and its f64 reference. Its stack runs here without the prefix, the forks and the tiles. A batch runs in
chunks of at most 128 sequences of one order. Each chunk's gradient is checked for values that are not finite and is
worked out again at a 16th of its loss scale if it has any, as Capri-Centi v5 does per example. The gradient is that of
`Σ CE`, and AdamW scales it by `1/B`: β = 0.9 and 0.98, ε = 1e-8, and a decoupled weight decay of 0.1, `p *= 1 −
0.1 rate` before each step, of all but δ and κ. The rate rises over the
first 2% of the updates, stays at its peak and falls along a cosine over the last tenth.

For this model `capri_centi_v5` gained two things. Its Config takes the vocabulary as a setting. Its products of
weight gradients on blocks of 128 by 128 take parts of the rows, as its wide blocks did, and add them by atomic adds:
at width 128 the gradient of W_O was otherwise one block over every row of a chunk.

`cargo test --release` checks the snake and the orders, and the whole batch gradient on the GPU against the f64
reference on 4 random digits of width 128 and 2 blocks: within 2.3e-3 relative for every parameter, the loss sums
within 2e-5. It also checks a batch whose loss scale of 2^20 overflows every chunk, and that recognition reads the same
digit loss as the batch does.

MNIST is `train-images-idx3-ubyte` and its three sibling files from the PyTorch mirror
`https://ossci-datasets.s3.amazonaws.com/mnist/`, whose MD5 sums are those that torchvision checks
(`f68b3c2dcbeaaa9fbdd348bbdeb94873`, `d53e105ee54ea40749a09fcbcd1e9432`, `9fb629c4189551a2d022fa330f9573f3`,
`ec29112dd5afa0611ce80d1b7f02629c`), unpacked with `gunzip -k` into `data/`. The training file's first 50,000 digits
train, its last 10,000 validate, and the 10,000 of `t10k` test.

```sh
cargo build --release
./target/release/capri-milli-mnist train --run runs/<label> --updates 20000 --lr 0.003 --warmup-percent 2
./target/release/capri-milli-mnist eval --run runs/<label>
./target/release/capri-milli-mnist draw --run runs/<label> --seed 17
./target/release/capri-milli-mnist draw --run runs/<label> --samples 100 --guidance 2 --judge runs/<other label>
```

`eval` and `draw` take the model's shape from its checkpoint.

On the RTX 5070 Ti an update of 256 digits takes 0.043 s, 6,000 digits a second, at about 290 W and 2.7 GB: an epoch
in 8.3 s. Evaluating 10,000 digits takes 1.9 s, and drawing 100 digits 2.5 s.

## The PyTorch port and the paper

At the user's request, an exception to the repository's rule against Python, `python/` holds a PyTorch port for the
paper's appendix: `capri_milli_mnist.py` trains, evaluates and draws, and reads and writes the Rust program's
checkpoints; `web.py` serves a page that reads a digit drawn with the mouse and draws eight of the digit asked;
`paper_figures.py` writes the paper's data and pictures from the runs. It runs under uv with Python 3.15 and torch
2.16.0 (CUDA 13.2), from `python/` only.

The port computes the products in FP16 under autocast, with a gradient scaler held at the Rust program's loss scale of
1, attends with FlexAttention on blocks of 64 rows inside `torch.compile`, and draws with a cache of keys and values,
replaying one pixel of every drawing as one CUDA graph. On the Rust checkpoint of `w128-d3-f128-u30000-wd0.1-lr0.003`
it gives the Rust program's accuracies, 99.12% of validation and 99.09% of test, and its digit losses within 2e-5; in
bfloat16 it misreads 2 more test digits. Its one-row step agrees with its full forward pass within 1.3e-4 in float32.
An update takes 0.030 s against Rust's 0.027 s; 1,000 guided drawings take 3.3 s against Rust's 34.3 s.

```sh
cd python
uv run capri_milli_mnist.py train --run ../runs/python-depth3-feedforward128-updates30000 --depth 3 \
    --feed-forward 128 --updates 30000 --evaluate-every 500
uv run capri_milli_mnist.py eval --run ../runs/w128-d3-f128-u30000-wd0.1-lr0.003
uv run capri_milli_mnist.py draw --run ../runs/w128-d3-f128-u30000-wd0.1-lr0.003 --samples 100 --guidance 2
uv run web.py --run ../runs/w128-d3-f128-u30000-wd0.1-lr0.003     # http://127.0.0.1:8000
```

`paper/` holds the paper in LuaLaTeX, `paper.tex` and `references.bib`, with its French and Russian translations,
`paper-french.tex` and `paper-russian.tex`, which set numbers in their own convention through siunitx.
`paper/build.sh` runs `paper_figures.py`, which needs the runs `w128-d3-f128-u30000-wd0.1-lr0.003` and
`python-depth3-feedforward128-updates30000` with the latter's `rust-eval.log` and `draw-guided.log` (the commands are
in the paper's appendix C), then `latexmk -lualatex` on the three; `--pdf-only` skips the figures and `--clean`
removes what the build wrote. The figures and the PDFs are not committed.

## Runs

| run | blocks | FFN | parameters | updates | epochs | peak rate | weight decay | validation | test | image, nats | given the digit | drawings read as asked |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `probe-u2000-lr0.003` | 4 | 512 | 788,648 | 2,000 | 10.2 | 0.003 | 0.1 | 96.42% | 96.14% | 59.4 | 55.7 | 79 of 100 |
| `w128-u20000-lr0.003` | 4 | 512 | 788,648 | 20,000 | 102.4 | 0.003 | 0.1 | 99.13% | 99.07% | 55.9 | 53.3 | 91 of 100 |
| `w128-d4-f512-wd1-lr0.003` | 4 | 512 | 788,648 | 4,300 of 20,000 | 22.0 | 0.003 | 1.0 | stopped | | | | |
| `w128-d4-f128-wd0.1-lr0.003` | 4 | 128 | 395,432 | 20,000 | 102.4 | 0.003 | 0.1 | 99.05% | 99.09% | 55.1 | 52.4 | 91 of 100 |
| `w128-d2-f512-wd0.1-lr0.003` | 2 | 512 | 395,416 | 20,000 | 102.4 | 0.003 | 0.1 | 98.42% | 98.44% | 55.9 | 52.9 | 93 of 100 |
| `w128-d3-f128-wd0.1-lr0.003` | 3 | 128 | 297,120 | 20,000 | 102.4 | 0.003 | 0.1 | 98.95% | 98.90% | 55.3 | 52.5 | 95 of 100 |
| `w128-d3-f128-u30000-wd0.1-lr0.003` | 3 | 128 | 297,120 | 30,000 | 153.6 | 0.003 | 0.1 | 99.12% | 99.09% | 55.4 | 52.7 | 91 of 100 |
| `w128-d2-f128-u40000-wd0.1-lr0.003` | 2 | 128 | 198,808 | 40,000 | 204.8 | 0.003 | 0.1 | 98.66% | 98.64% | 55.8 | 52.8 | 91 of 100 |
| `python-depth3-feedforward128-updates30000` (PyTorch) | 3 | 128 | 297,120 | 30,000 | 153.6 | 0.003 | 0.1 | 98.97% | 99.05% | 55.2 | 52.6 | 91 of 100 |

All runs are of width 128 and 8 heads, batch 256, 2% of warmup and seed 17, the PyTorch run with PyTorch's generator
and its own shuffles. The width is the smallest the products
take: they run on tiles of 128 by 128, as do the feed-forward widths of 128 to 512, 1 to 4 times the width.

Checkpoints of `w128-u20000-lr0.003` copied during the run:

| update | validation | validation digit loss | image, nats | drawings read as asked |
|---|---|---|---|---|
| 7,000 | 98.09% | 0.062 | 57.3 | 95 of 100 |
| 11,000 | 98.47% | 0.054 | 56.2 | 92 of 100 |
| 20,000 | 99.13% | 0.035 | 55.9 | 91 of 100 |

The image columns are the validation split's cross-entropy of the 788 targets after IMAGE, in nats per digit: in the
recognition order, and in the drawing order after the digit. The last column is the 100 drawings at the end of a run,
sampled from the model's own distribution and read by the model that drew them.

Drawings of 100 of each digit, 1,000 at seed 17, each read by the model that drew them and by another: by
`w128-d4-f128-wd0.1-lr0.003` for those of `w128-u20000-lr0.003`, by `w128-d3-f128-u30000-wd0.1-lr0.003` for those of the
PyTorch run, and by `w128-u20000-lr0.003` for every other model's.

| drawer | parameters | temperature | guidance | read by itself | read by the other | mean log-probability, nats |
|---|---|---|---|---|---|---|
| `w128-u20000-lr0.003` | 788,648 | 1 | 1 | 925 | 929 | −48.95 |
| `w128-u20000-lr0.003` | 788,648 | 0.7 | 1 | 903 | | −38.29 |
| `w128-u20000-lr0.003` | 788,648 | 1 | 2 | 995 | 996 | −47.93 |
| `w128-u20000-lr0.003` | 788,648 | 1 | 3 | 995 | | −51.00 |
| `w128-d4-f128-wd0.1-lr0.003` | 395,432 | 1 | 1 | 948 | 945 | −51.03 |
| `w128-d4-f128-wd0.1-lr0.003` | 395,432 | 1 | 2 | 998 | 998 | −49.30 |
| `w128-d2-f512-wd0.1-lr0.003` | 395,416 | 1 | 2 | 999 | 998 | −51.24 |
| `w128-d3-f128-wd0.1-lr0.003` | 297,120 | 1 | 2 | 995 | 996 | −51.01 |
| `w128-d3-f128-u30000-wd0.1-lr0.003` | 297,120 | 1 | 2 | 994 | 996 | −49.01 |
| `w128-d2-f128-u40000-wd0.1-lr0.003` | 198,808 | 1 | 2 | 998 | 998 | −51.27 |
| `python-depth3-feedforward128-updates30000` | 297,120 | 1 | 2 | 998 | 997 | −49.50 |

The log-probability is that of the drawing under the drawing model after its digit, whatever the sampling.

## Findings

A random start predicts each row's own token. Ê's rows and the stream both have an RMS near 1, so a row's logit for
its own input token is near the width, 128, and the first update's digit loss is 120 nats. The rate of 0.003 takes the
model out of it within 100 updates. The probe's log, every 100 updates, shows one rise: at update 300 the digit loss
was 7.3 nats against 2.2 at update 200, and by update 400 it was back at 2.2.

In 2,000 updates, 1.5 minutes, the probe recognizes 96.4% of the validation digits. It draws digits a reader can read:
the model takes 79 of its 100 drawings for the digit asked, against 16 and 28 for the tiled Capri-Centi models, and
every digit comes out as asked at least 4 times of 10, the eights most rarely. Knowing the digit lowers the image's loss
by 3.7 nats.

In 20,000 updates, 102 epochs and 15 minutes, the same model recognizes 99.13% of the validation digits and 99.07% of
the test digits. Validation accuracy rose through the run: 98.09% at update 7,000, 98.47% at 11,000 and 99.13% at the
end, the last 2,000 updates of which bring the rate down along the cosine. The training batches' digit loss was between
0.005 and 0.09 from update 10,000 on, against 0.035 on validation at the end. The drawings read as asked 95, 92 and 91
times of 100 at updates 7,000, 11,000 and 20,000: differences within the binomial noise of 100 drawings, near 2.5 each.
The model grew surer of what it draws: −56.4, −51.1 and −48.0 nats per drawing.

A weight decay of 1.0, ten times Centi's, kept the digit at chance. The digit loss was 2.34 nats at update 1,000 and
2.34 at update 4,000, where ln 10 = 2.30. At update 4,000 the image loss was 84.7 nats, against 55.5 for the decay of
0.1. The run was stopped at update 4,300. Why is untested: most weights here feed an RMS normalization, which undoes
their scale, so the decay shrinks their norm and makes each step of the same rate larger against it.

A quarter of the feed-forward width, 128, halves the parameters to 395,432 and still recognizes 99.05% of the
validation digits and 99.09% of the test digits. Its image loss is lower than the first model's, 55.1 nats against
55.9.

Sampled from their own distributions, the two models' drawings are read as asked 925 and 948 times of 1,000. Most of
the first model's 75 misread are, to the eye, another digit drawn whole: asked for an 8, it drew 5s, 3s, 6s, a 0 and a
9; asked for a 9, 4s, 7s, 0s and 8s. It looks as if the digit asked loses its hold once the first strokes, at the top
of the snake, lean another way. A temperature of 0.7 without guidance did worse, 903, its log-probability higher, −38.3 nats.

Guidance of 2 brings both models past 99%. The first model's 1,000 drawings are read as asked by itself 995 times and
by the second model 996 times; the second model's 998 times by either. Wilson's 95% intervals are 98.98% to 99.84% for
996 of 1,000 and 99.26% to 99.94% for 998. The guided drawings are as probable under the model after the digit as its
own samples, −47.93 nats against −48.95, and look like handwriting of varied slant and stroke. The 5 guided drawings the first
model misread are malformed strokes, not another digit. Guidance of 3 reads the same, 995.

Guidance leans each pixel toward what tells the digit asked apart, which is what the model's own reading rewards, so
the second reader is the check: the two readers differ by at most 4 drawings of 1,000 at every setting. Both are
models of this experiment, though, trained on the same 50,000 digits; a reader of another kind could disagree with
both.

The smallest model found that recognizes 99% has 3 blocks of feed-forward width 128, 297,120 parameters, trained for
30,000 updates: 99.12% of validation and 99.09% of test. In 20,000 updates the same model reached 98.95% and 98.90%.
Two blocks fell short: 98.42% of validation with FFN 512 in 20,000 updates, and 98.66% with FFN 128 in 40,000. At the
same 395,000 parameters, 4 blocks of FFN 128 recognize 99.05% and 2 blocks of FFN 512 98.42%: depth counts for more
than feed-forward width. The image loss hardly moves with the size, 55.1 to 55.9 nats for every model.

Drawing does not need that depth. With guidance 2, every model's 1,000 drawings are read as asked at least 994 times
by itself and 996 times by the other reader; the 2-block model of 198,808 parameters, 998 times by both. Recognition,
not drawing, sets the smallest model.

The margins are thin. 99.12% of the 10,000 validation digits is 12 digits above the line, about 1.3 standard errors
of 0.09 points, and 996 of 1,000 drawings has a Wilson interval from 98.98% to 99.84%. Each size ran once, at seed 17.

The PyTorch port trained the same recipe from another random start, with PyTorch's generator and its own shuffles, for
30,000 updates in 15.1 minutes: 98.97% of validation and 99.05% of test, three validation digits short of the line and
five test digits past it. The Rust program reads its checkpoint as 98.97% and 99.06%, one test digit apart from FP16
rounding. Its 1,000 drawings at guidance 2 are read as asked 998 times by itself and 997 times by the Rust-trained
model. The second sample lands on the 99% line from both sides, as the first one's margin of 12 validation digits had
suggested it might: 3 blocks of FFN 128 are at the boundary of 99%, not safely past it.
