# Capri-Milli MNIST

**Question.** The Capri-Centi models read a digit through tiles and drew few digits that a reader takes for the one
asked: 16 and 28 of 100 in [`capri_centi_image_recognize`](../capri_centi_image_recognize). Does a small model that
reads every pixel as a token of its own, with nothing compressed, learn to recognize MNIST digits and to draw the digit
it is asked for?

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

Width 128, 4 blocks, 8 heads of 16 channels, feed-forward width 512: 788,648 parameters, of which 2,176 in Emb.

Recognition takes the most probable of the ten digit tokens at the TEXT row, from the softmax over the whole vocabulary.
`draw` asks for ten of each digit in the drawing order and samples each pixel once, in the snake's order, from the
softmax over BLACK and WHITE. The same model then reads each drawing in the recognition order; a drawing counts when it
reads the digit that was asked. The sheet puts the digits 0 to 9 in columns, a sample per row.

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
```

On the RTX 5070 Ti an update of 256 digits takes 0.043 s, 6,000 digits a second, at about 290 W and 2.7 GB: an epoch
in 8.3 s. Evaluating 10,000 digits takes 1.9 s, and drawing 100 digits 2.5 s.

## Runs

| run | blocks | FFN | parameters | updates | epochs | peak rate | weight decay | validation | test | image, nats | given the digit | drawings read as asked |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `probe-u2000-lr0.003` | 4 | 512 | 788,648 | 2,000 | 10.2 | 0.003 | 0.1 | 96.42% | 96.14% | 59.4 | 55.7 | 79 of 100 |
| `w128-u20000-lr0.003` | 4 | 512 | 788,648 | 20,000 | 102.4 | 0.003 | 0.1 | 99.13% | 99.07% | 55.9 | 53.3 | 91 of 100 |

All runs are of width 128 and 8 heads, batch 256, 2% of warmup and seed 17. The width is the smallest the products
take: they run on tiles of 128 by 128, as do the feed-forward widths of 128 to 512, 1 to 4 times the width.

Checkpoints of `w128-u20000-lr0.003` copied during the run:

| update | validation | validation digit loss | image, nats | drawings read as asked |
|---|---|---|---|---|
| 7,000 | 98.09% | 0.062 | 57.3 | 95 of 100 |
| 11,000 | 98.47% | 0.054 | 56.2 | 92 of 100 |
| 20,000 | 99.13% | 0.035 | 55.9 | 91 of 100 |

The image columns are the validation split's cross-entropy of the 788 targets after IMAGE, in nats per digit: in the
recognition order, and in the drawing order after the digit.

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
