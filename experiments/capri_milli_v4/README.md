# Capri-Milli v4: does a recurrent core that reads its own last pass follow more hops?

## Question

[Capri-Milli v3](../capri_milli_v3) runs two blocks R times over one residual stream. Half of its runs on
N-Hop Lookup stop at R − 1 = 4 hops for R = 5 passes, and some lose hops at 10 passes, which training
never ran. v4 has no such stream. Every pass starts from the same embedding and prelude, and what the last pass
made comes in only through gated messages. With the questions, the curriculum, the optimizer and the seeds of v3, does
it follow longer chains, and do passes beyond those of training add hops?

## The model

```text
E = rms(embedding)                       P = Prelude([E])
pass i:  A_i = CoreA([E, P];      memory A_(i-1), B_(i-1))
         B_i = CoreB([E, P, A_i]; memory A_(i-1), B_(i-1))
C = Coda([E, P, A_R, B_R])               logits = Classifier(rms(read([E, P, A_R, B_R, C])))
```

Each of the four blocks is one layer by default: causal attention, then the feed-forward network. The two of the
core have parameters of their own, and all passes share them.

- **A block's sum.** A block adds up its own writes only, from nothing, and returns the raw sum.
- **A read.** Every input of every layer, of Q, K, V and the feed-forward network, reads the outputs of the
  other blocks and its block's own sum: it normalizes each source, scores it by a learned query q,
  sᵢ = ⟨rms(sourceᵢ), q⟩ / √D, and takes the mean of the normalized sources under softmax(s). The queries start
  at 0, which weighs all sources alike.
- **A message.** From the second pass on, an input of the core also reads A and B of the last pass, by a second query. A gate
  of rank K = 64 mixes that message m into the read x: with z = Narrow [rms(x), rms(m)],

  ```text
  x ← (1 − tanh(Forget z)) · x + tanh(Gain z) · m.
  ```

  Forget and Gain start at 0, so an untrained model answers alike at any number of passes.
- Every input is RMS-normalized last. Nothing is scaled by the number of passes.
- The feed-forward network is Up, f(x) = c · tanh(x/c) · σ(x) with c = 6, Down. No layer has a bias. The matrices start
  Xavier-uniform, the table as in v3.

**What attention keeps from v3.** "The existing positional mechanism" is read as all that v3 does to Q and K: each head is
RMS-normalized and turned by LeRoPE, whose learned offsets all layers share, and the scores carry SSMax's factor,
gain · ln(t + e) / √(D/H), with a learned gain for each head.

**Precision.** The sums, every RMS norm, the reads, the gates' mixing, the scores of attention and the logits are in FP32. The
matrices and what they multiply are in BF16. `--fp32` makes everything FP32.

**Size.** v4 is not the size of v3: it has two more layers and eight gates.

| | Parameters | Thousands of multiply-adds a token, forward, at 1 / 3 / 5 / 10 passes |
|---|---|---|
| v3, 2 blocks, feed-forward 512 | 401,944 | 466 / 1,395 / 2,325 / 4,650 |
| v4, 1 + (1 + 1) + 1 layers, feed-forward 512, K = 64 | 1,061,152 | 930 / 2,385 / 3,839 / 7,474 |

These count the matrix products in windows of 140 tokens, not the reads and the norms.

## The task and the training

They are v3's, by its own code: `capri_milli_v4.cu` includes `capri_milli_v3.cu`. On the same seed both models see the same
windows in the same order at the same numbers of passes, 1 to 5 an update, and the loss is taken after the last one. The
bound on the hops rises by v3's rule, so how soon longer chains come depends on the model.

```sh
nvcc -O3 -std=c++20 -arch=native -o build/capri_milli_v4 capri_milli_v4.cu -lcublas
build/capri_milli_v4 train --windows 64 --updates 30000 --rate 1e-3 --decay 0.01 --seed 0 \
    --save runs/cohort/v4-seed0.f32 | tee runs/cohort/v4-seed0.log
build/capri_milli_v4 evaluate runs/cohort/v4-seed0.f32
build/capri_milli_v4 inspect runs/cohort/v4-seed0.f32 --passes 5
```

`inspect` runs one batch forward and backward and prints, for every pass, how A and B spread, the gradient of the loss by them, the
mean weight of every source in every read, and each gate's keep, gain and share of the message.

## The checks

`build/capri_milli_v4 check` tests, and all hold:

- f and f′ on 65,537 points: |f| ≤ 6, f(0) = 0, f′(0) = 1/2, the steepest slope 0.998160692, and f′ against differences of f;
- before training 1, 2 and 5 passes give the same logits, bit for bit;
- with the gates open, the first 2 passes of 10 are those of 2, bit for bit, and the second pass changes the logits;
- changing later tokens leaves the logits before them, bit for bit;
- logits and states are finite at 1 to 20 passes;
- the logits, the loss and every gradient against a float64 model written from the definition, with central differences for the
  gradient, at 1, 2, 3 and 5 passes and with two layers in the prelude and in core A. In FP32 the gradients agree to 4 · 10⁻⁴ at
  worst and about 10⁻⁵ at the median.

The gradients are compared with moderate gates, Forget and Gain N(0, 0.1²). At N(0, 0.5²) and 3 passes the differences at steps
10⁻⁵ and 10⁻⁶ are 6% apart from each other, so they cannot judge anything.

## The runs

All have 30,000 updates of 64 windows, rate 0.001, decay 0.01 and 1 to 5 passes an update. They differ in the model and the seed.
v3's runs are those of [its README](../capri_milli_v3), with bounded-silu at c = 6.0767; v4 has c = 6.

Right answers on the final test, 40,960 questions, 4,096 of each hop count from 1 to 10:

| Seed | v4, 5 passes | v4, 10 passes | v3, 5 passes | v3, 10 passes |
|---|---|---|---|---|
| 0 | 40,959 (99.998%) | 40,644 (99.2%) | 40,950 (99.98%) | 40,946 (99.97%) |
| 1 | 24,585 (60.0%) | 40,959 (99.998%) | 37,710 (92.1%) | 40,524 (98.9%) |
| 2 | 36,865 (90.0%) | 40,960 (100%) | 40,949 (99.97%) | 40,955 (99.99%) |
| 3 | 40,384 (98.6%) | 40,959 (99.998%) | 37,389 (91.3%) | 38,013 (92.8%) |
| 4 | 37,556 (91.7%) | 40,954 (99.99%) | 21,438 (52.3%) | 20,118 (49.1%) |
| all | 88.1% | 99.8% | 87.1% | 88.2% |

The update at which 5 passes first answered 90% of the longest chains drawn so far, by hops:

| Seed | v4: 1 / 4 / 6 / 9 hops | v3: 1 / 4 / 6 / 9 hops |
|---|---|---|
| 0 | 500 / 1,250 / 2,000 / 3,250 | 1,500 / 2,500 / 4,000 / 6,750 |
| 1 | 9,000 / 9,750 / never / never | 1,500 / 2,750 / 16,750 / 29,750 |
| 2 | 750 / 1,500 / 14,000 / never | 3,750 / 4,750 / 5,250 / 20,000 |
| 3 | 750 / 1,500 / 2,000 / 22,750 | 1,250 / 2,750 / 15,500 / never |
| 4 | 750 / 1,500 / 2,000 / 28,500 | 3,250 / 7,750 / never / never |

## What they found

- **Passes beyond those of training add hops.** No v4 run trained at more than 5 passes, yet all five answer at least 99.2% at
  10. Seed 1 shows it plainest: it follows one table a pass, so 1, 2, 3, 5 and 10 passes follow 1, 2, 3, 5 and 10 hops, and
  its training never drew more than 6. In v3 one or two more passes help and
  further ones do not: on 5,120 questions its seed 4 has 51%, 60%, 62% and 49% at 5, 6, 7 and 10 passes. With the write scale
  held at that of 5 passes it has 51%, 60%, 63% and 65%, and 64% at 20, so the scale explains the fall but not the stop.
- **At the 5 passes of training v4 is not better on every seed.** It leads on seeds 3 and 4, trails on 1 and 2, and ties on 0.
- **Most seeds learn short chains in fewer updates,** four of five reach 4 hops by update 1,500. Seed 1 is the exception: it
  followed no table at all until update 9,000.
- An update took about 68 ms against 17 ms of v3 on an RTX 3050 Laptop; v4's program has not been tuned for speed.

### Is it the size?

v4 has 2.6 times the parameters of the v3 runs above. v3 at width 208 and feed-forward 832 has 1,052,514, 0.8% fewer than v4, and takes
1.5 times v4's multiply-adds at 5 passes. Its runs have the same recipe and seeds, with c = 6:

```sh
../capri_milli_v3/build/capri_milli_v3 train --layers 2 --width 208 --feed-forward 832 --windows 64 --updates 30000 \
    --rate 1e-3 --decay 0.01 --seed 0 --save ../capri_milli_v3/runs/cohort/v3-wide208-decay0.01-seed0.f32
```

| Seed | Wide v3, 5 passes | Wide v3, 10 passes | Most hops passed in training |
|---|---|---|---|
| 0 | 21,295 (52.0%) | 19,353 (47.2%) | 4 |
| 1 | 21,304 (52.0%) | 21,308 (52.0%) | 4 |
| 2 | 21,255 (51.9%) | 27,467 (67.1%) | 4 |
| 3 | 21,273 (51.9%) | 15,260 (37.3%) | 4 |
| 4 | 40,960 (100%) | 40,947 (99.97%) | 9, the last at update 5,250 |
| all | 61.6% | 60.7% | |

**The size does not explain v4's result.** Runs above 99% at 10 passes: v4 five of five, v3 two of five, wide v3 one of five. The
four others end at R − 1 = 4 hops for R = 5 passes, as half of v3's runs do. A seed number means different initial weights at each
width, so the runs compare by how many succeed and not seed by seed.

**What this does not settle.**

- Which part of v4 helps. It differs from v3 in many at once: every pass starts from a clean input, gates admit the last pass, reads
  choose among the blocks, the classifier is its own, the matrices start Xavier-uniform. No run takes one of them away.
- Whether the wide v3 wants another rate. Only 0.001, the rate of all runs here, was tried.
- Five seeds are few for a rate of success.

## The second task, (a / b + c) mod 97

`divide` takes [v3's triples](../capri_milli_v3): the same halves, hidden pairs and draws on the same seed. With feed-forward 128 and one
pass v4 has as many layers of the same width as v3 has there, four, and its gates do nothing; its weights in use are v3's
kinds, a classifier of its own and the queries. Without `--passes` an update has 1 to 5 passes.

```sh
build/capri_milli_v4 divide --feed-forward 128 --windows 2048 --updates 100000 --rate 3e-3 --decay 0.01 \
    --hide-pairs 500 --passes 1 --seed 0
```

`check` compares this shape too, at 1 and 3 passes, with the float64 model: the gradients agree to 4 · 10⁻⁶ at worst.

All runs hide the same 500 pairs and have rate 0.003 and decay 0.01; v3's are those of [its README](../capri_milli_v3). The
shares are of whole sets after the last update, at 5 passes for the runs trained at 1 to 5, here and in the last column; a
guess gets 1 / 97 = 1.0%. The updates of the last column are the first at which the sample of 16,384 held-out triples,
scored every 1,000 updates, passed each share.

| Model | Seed | Updates | Trained on | Other held-out triples | Hidden pairs | Held-out 50% / 90% / 99% |
|---|---|---|---|---|---|---|
| v3 | 0 | 100,000 | 100% | 99.993% | 1.0% | 35,000 / 44,000 / 96,000 |
| v3 | 1 | 100,000 | 23.3% | 1.8% | 0.4% | never |
| v4, 1 pass | 0 | 100,000 | 100% | 99.913% | 9.3%, 4,473 of 48,000 | 19,000 / 28,000 / 93,000 |
| v4, 1 pass | 1 | 100,000 | 99.999% | 99.075% | 8.3%, 3,979 | 35,000 / 59,000 / 98,000 |
| v4, 1 to 5 passes | 0 | 100,000 | 100% | 99.984% | 0.8%, 377 | 16,000 / 22,000 / 31,000 |
| v4, 1 to 5 passes | 1 | 100,000 | 100% | 99.956% | 3.0%, 1,460 | 13,000 / 63,000 / 93,000 |
| v4, 1 pass | 0 | 500,000 | 38.6% | 2.5% | 0.015%, 7 | never |

- **Four v4 runs of four at 100,000 updates learn the held-out half; v3 learns it on one seed of two.** The two models start from
  different weights on one seed, so they compare by how many runs succeed.
- **At one pass v4 answers 8% to 9% of the pairs it never met, v3 a guess's share.** Both v4 runs were still rising at the end.
  On the samples seed 0 had 2.9% at update 50,000, 5.9% at 90,000 and 9.6% at 100,000; seed 1 had 1.4%, 4.2% and 8.2%. The rise
  quickens after update 90,000, where the rate starts to fall: seed 0 gained 3.0 points in the 40,000 updates before it and 3.7
  in the 10,000 after. This is not yet v3's long run, which answered 10% of them at update 172,000 and all of them at the end.
- **Training at 1 to 5 passes does not help with the hidden pairs:** 0.8% and 3.0%, at a loss of 23 and 25 nats a triple against
  12 at one pass, so the answers are wrong with confidence. Scoring at 1, 2, 3, 5 or 10 passes moves either share by 0.2
  points or less.
- **The run of 500,000 updates learned only a part of its training half,** as v3's seed 1 did. From update 50,000 to 450,000 it
  answered 18% to 22% of the training sample; in the last 50,000, where the rate falls, 39%, while the held-out loss on the
  sample rose from 5.15 to 6.28 nats. It has seed 0's weights and data, but its warmup takes 5,000 updates and not 1,000, and
  runs do not repeat in any case (below).
- An update took 16 ms at one pass, 47 ms at 1 to 5 passes and 7.7 ms in v3.

**Runs do not repeat.** v4's backward adds the gradients of its depth queries with `atomicAdd`, and v2's lookup backward, which
v3 and v4 both call, adds those of the table with it, so the order of the float additions changes from launch to launch. The run
at 1 to 5 passes on seed 0 was killed at update 82,000 and run again from the start: the two differ in the fourth decimal of the
loss at update 1,000, and at update 20,000 one answers 22% of the held-out sample and the other 85%. A seed fixes the initial
weights and the data, not the run. The N-Hop runs above come from the same program; none of them was run twice.

**What this does not settle.** Whether v4's share of hidden pairs goes on rising: the only longer run never learned the held-out
half. Two seeds a setting are few, and the runs that fail say as much about chance as about the models.

## What is left out

- The sampler with a KV cache for every layer and pass: this task reads one answer and generates nothing.
- VarianceNorm, the optional alternative to RMSNorm.
