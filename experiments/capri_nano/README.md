# CAPRI Nano

Does the exact-real AdamW trajectory of CAPRI Nano reach a perfect held-out
score on division modulo 97, and can Lean's kernel check it?

The certified CAPRI Nano configuration is
`Transformer.Grokking.FiniteRecovery.CapriNano.config`. It has width 32,
four square blocks, 7,200 weights, a tied table, and He variance `2/width`.
The split, initialization, and sampler use seed 421. Training uses batches of
512 rows and Fast AdamW (peak 0.1, β = (0.9, 0.98), ε = 1e-8, decay 1e-4)
with a budget of 20,000 updates. `runs/` holds the generated data and is not
committed. `fast` ends a run whose loss is above 2.5 at three quarters of `cap`.

## Runs

| Command | What it runs | What it found |
| --- | --- | --- |
| `fast from=1 to=1500 depth=2,3,4,6,8 cap=600` | binary64 runs of the bare Fast profile, split seed = training seed | 70 of 7,495 are perfect before update 600. By `updates² × (weights + 1000)` seed 421 with depth 4 is the cheapest: first perfect at update 467, margin 0.0263. Next is seed 392 with depth 8 (384 updates, 11,296 weights). |
| `fast from=1500 to=6000 depth=3,4 cap=480` | the same for more seeds at two depths | none of 9,000 is perfect before update 480 |
| `search` | random profiles (width, depth, schedule, peak, β, decay) | shorter runs exist, such as 317 updates at W32 × 6, but not with the Fast profile |
| `growth`, `radius`, `edge` | divergence of two binary64 runs; first-order growth of a provable radius; the least growth of any bound made update by update | the runs drift apart by `2^14.4` to update 460; the radius grows by 16.2 bits for each update and 7,561 bits to update 467, with one radius for each table row and matrix. Knowing the batch spectrum exactly at each update would still cost 332 bits, and assembling it from the rows 3.9 bits per update |
| `cert p=8200 until=520` | the grid trajectory and its certificate | first perfect at update 467 with margin 0.0263, as in binary64 |
| `wrong` | one wrong held-out row of each earlier state | 467 rows |

`cert` starts with 8,200 fractional bits and drops 17 to 24 for each update, so
that all radii stay near 2^64 ulps; 431 bits are left at update 467.

## CAPRI Nano v2

**The deadline fails in binary64 at GD step size 1.**
[Seed 839559434](#which-seed-missed-the-deadline) still had three
held-out errors at 100,000 updates. A replay from initialization verified
a strictly wrong answer at every one of the 100,001 states, including
an interval check around each state. The limit of the training gradient and the
trajectory in exact real arithmetic are separate questions.

Every block keeps its input and adds a normalized update,
`state += RMSNorm(bounded_silu(projection × state)) / √depth`.
At depth four the factor is ½. The backward pass adds the gradient
through the branch to the gradient through the identity path.
The training command rejects `residual=false`.

### Full-gradient addition without weight decay

How many epochs does Nano v2 need to solve all 9,409 sums modulo 97
without weight decay? We set `weight_decay=0` for both
the tied table and the four projection matrices. With the constant
learning rate 0.1, the multiplier on each weight changes from 0.99999
to 1. The `adamw` command then implements Adam.

We kept width 32, four residual blocks, normalization ε = 10⁻⁵,
β₁ = 0.9, β₂ = 0.98 and optimizer ε = 10⁻⁸. Each epoch uses one mean
gradient over the 4,704 training pairs. Seed 421 fixes the split and
initial weights for both decay settings.

| Optimizer | First perfect epoch at decay 0.0001 | First perfect epoch at decay 0 | Minimum held-out margin at decay 0 |
| --- | ---: | ---: | ---: |
| AdamW | 366 | 332 | 0.015549115 |
| AdamW with AMSGrad | 1,078 | 932 | 0.000641893 |

On this seed, removing decay saved 34 epochs for Adam and 146 for
AMSGrad. Both runs peaked at ‖∇L‖∞ = 0.524252487514 on the first update.
A separate scalar calculation verified every sum at both solutions.
Replays reproduced the weights, scores and logs byte for byte.

```sh
cargo build --release --locked
for optimizer in adamw amsgrad
do
  directory="runs/addition-without-weight-decay-${optimizer}-full-batch-residual-seed-421"
  mkdir -p "$directory"
  target/release/capri-nano compare version=v2 task=addition width=32 depth=4 classifier=tied seed=421 \
    schedule=constant learning_rate=0.1 weight_decay=0 batch=full stop=solution \
    optimizer="$optimizer" directory="$directory" > "$directory/scores.csv" 2> "$directory/training.log"
done
cargo test --release --locked -- --include-ignored residual_solutions_without_weight_decay
```

### Plain gradient descent on addition

How many epochs does the same network need if we remove Adam's adaptive
scaling and momentum? We changed only the optimizer to `optimizer=sgd`.
With `batch=full`, the update is deterministic gradient descent. Each
epoch sums gradients over the 4,704 training pairs at fixed weights,
then applies `weight -= 0.1 × (gradient_sum / 4704)` to each of the
7,200 parameters. Weight decay stays at zero.

| Epoch | Training correct out of 4,704 | Held-out correct out of 4,705 | Minimum held-out margin |
| ---: | ---: | ---: | ---: |
| 3,250 | 2,934 | 769 | −9.749133541 |
| 3,750 | 4,704 | 4,523 | −2.388076051 |
| 5,750 | 4,704 | 4,704 | −0.316385410 |
| 6,000 | 4,704 | 4,704 | −0.150520084 |
| 6,200 | 4,704 | 4,705 | 0.000763380 |

The first perfect table took 6,200 epochs, about 18.7 times the 332
epochs Adam needed on seed 421. The run checked for a solution after
every update. The peak ‖∇L‖∞ was 0.524252487514 at the first update.
An independent scalar readout checked all 9,409 sums and the smallest
margin at epoch 6,200.

```sh
cargo build --release --locked
directory=runs/addition-without-weight-decay-sgd-full-batch-residual-seed-421
mkdir -p "$directory"
target/release/capri-nano compare version=v2 task=addition width=32 depth=4 classifier=tied seed=421 \
  schedule=constant learning_rate=0.1 weight_decay=0 batch=full stop=solution \
  optimizer=sgd directory="$directory" > "$directory/scores.csv" 2> "$directory/training.log"
cargo test --release --locked -- --include-ignored gradient_descent
```

### First solution by epoch 100,000

For any seed, does one state get **all** 4,704 training and 4,705 held-out
answers strictly right by epoch 100,000? Count the initial state as epoch
zero. A tie fails. One wrong answer rules out the whole state. The loop
checks recent errors first and scores the whole table whenever that check
finds no error. A first hit ends the search, even if a later update could
lose a correct answer.

```sh
cargo build --release --locked
seed=3
directory=runs/addition-unit-rate-first-solution-100000/seed-$seed
mkdir -p "$directory"
target/release/capri-nano compare version=v2 task=addition width=32 depth=4 classifier=tied \
  schedule=constant learning_rate=1 weight_decay=0 batch=full stop=solution \
  budget=100000 optimizer=sgd history=true --kl0 seed="$seed" directory="$directory" \
  > "$directory/scores.csv" 2> "$directory/training.log"
```

The seed controls both the shuffle and the original variance 1/32
initialization. With `history=true`, `v2-<seed>-failures.csv` records the
pair, answer, rival and both scores for every state before the first hit,
including epoch 100,000 if the search fails. The gradients file contains
the pre-update loss, Euclidean norm of the full training gradient and
extremes of the 225 raw group norms. A hit at epoch N gives N gradient
records and N wrong answers at epochs 0 through N − 1. A missed deadline
gives 100,000 gradients and 100,001 wrong answers. The default budget of
`compare` stays at 20,000 for older experiments.

#### Which constant step should the all-seed experiment use?

Only seed 421 entered the rate comparison. We retained the original
split, variance 1/32, gradient descent (GD), zero decay, four residual blocks
and tied readout. The tuning cap was 1,000 epochs. In the preliminary
runs that went farther, only the first 1,000 epochs enter this comparison.
The 80 rates below all reached a first solution or were checked through
at least epoch 640. Runs stopped earlier than 1,000 without a solution
only establish a lower bound on their first hit.

| Constant rate | First perfect epoch on seed 421 | Result |
| ---: | ---: | --- |
| 2 | 582 | Fastest observed |
| 1.975 | 583 | Smallest observed within 10% |
| 6 | 633 | Also within 10% |
| 1 | 1,205 | Selected for the theory and the subsequent runs |
| 0.1 | 6,200 | Earlier baseline |

The fastest time sets the integer cutoff at ⌊11 × 582 / 10⌋ = 640.
This identifies the smallest qualifying rate on the tested list.
The list samples the real line, so it cannot give a continuous optimum.
The last two times come from the separate 100,000-epoch experiment.
**The reference rate is 1.** It gives the direct
update `weights ← weights − mean_gradient`. At epoch 1,000 the model still
missed four held-out pairs on seed 421. The longer run reproduced all
1,000 gradients and the wrong answers at epochs 0 through 1,000 exactly.
It passed KL0 on 4,704 × 1,205 = 5,668,320 training rows. The minimum
held-out margin at its first hit was 0.000551476.

To reproduce the selection, the loop below gives each candidate the
full tuning cap, including those originally stopped at a shorter cutoff.

```sh
rates="0.05 0.075 0.1 0.125 0.15 0.2 0.25 0.3 0.35 0.4 0.45 0.475 0.5 0.525
0.55 0.575 0.6 0.625 0.65 0.675 0.7 0.725 0.75 0.775 0.8 0.825 0.85 0.875
0.9 0.925 0.95 1 1.2 1.35 1.4 1.5 1.525 1.55 1.575 1.6 1.625 1.65 1.675
1.7 1.725 1.75 1.775 1.8 1.825 1.85 1.875 1.9 1.925 1.95 1.975 2 2.05
2.2 2.25 2.4 2.5 2.6 2.8 2.9 2.95 3 3.2 4 5 6 6.4 7 8 10 12 12.8
16 25.6 51.2 102.4"
for rate in $rates; do
  directory=runs/addition-rate-comparison-1000/step-$rate
  mkdir -p "$directory"
  target/release/capri-nano compare --kl0 version=v2 task=addition width=32 depth=4 classifier=tied \
    seed=421 schedule=constant learning_rate="$rate" weight_decay=0 optimizer=sgd batch=full \
    stop=solution budget=1000 history=true directory="$directory" \
    > "$directory/scores.csv" 2> "$directory/training.log" || exit 1
done
```

For the subsequent seed study use the same command with a fresh directory
per seed, `learning_rate=1` and `budget=100000`. The verifier takes
`learning_rate=1` as well.

#### Can the same seed solve at another constant rate?

For each seed, ask whether **one** constant rate gives a first hit by
100,000 updates. Each trial starts again with the same original split
and weights. The rate stays fixed throughout that trial. The budget is
per trial, so a sequence of retries can cost more than 100,000 updates.
The [asymptotic question](convergence.md) asks for eventual correctness
and a vanishing full gradient on the **same** trajectory. A finite
hit cannot establish either limit. [Lean proves stationarity](fixed_rate.md)
for every training list and every real initial point throughout a
common interval of sufficiently small steps. The [quantitative global
bounds](global_bounds.md) give an explicit sufficient interval
$0<\eta\le10^{-28}$ for every seeded split. Even the smallest global
gradient Lipschitz constant puts $2/L$ below $10^{-27}$, so this
argument cannot justify the four rates in the table.

| Seed | Rate 1 | Rate 0.5 | Rate 2 | Rate 0.1 |
| ---: | ---: | ---: | ---: | ---: |
| 521 | Miss | 2,324 | 1,630 | 2,730 |
| 571 | Miss | 1,077 | 7,099 | 6,367 |
| 839559434 | Miss | 1,429 | 849 | 5,544 |

These retries were selected because the reference runs missed or were
still incomplete late in training.
They establish existence of successful numerical runs for these seeds.
They give no estimate of a success probability. Interval checks at all
six saved endpoints for rates 0.5 and 0.1 give 9,409 unique correct
winners each. On seed 521 at rate 0.1 the update from 2,729 to 2,730
increases training loss from 0.170565 to 0.171007 and fixes the last
error on $73+96=72$ modulo 97 against rival 70.

The [joint audit](src/comparison/rates.rs) checks each recorded trial
with the same witness count, scalar checkpoint evaluation and terminal
KL0 checks as `verify-solutions` without replay. It also requires the
training log to record KL0 on exactly 4,704 rows per update. The audit
distinguishes `untested` from `miss`. An incomplete, repeated or mislabeled
trial is an error. The first solving rate follows the order of rate
arguments. The fastest rate uses the fewest updates, breaking ties in
argument order. Omit `seeds` to audit the union of all seed directories.

To reproduce the table, use the training command above for all three seeds
at each rate, replacing `learning_rate` and the output directory. The
reference directories below contain disjoint sets of seeds.

```sh
unit=runs/addition-unit-rate-first-solution-100000
continued=runs/addition-unit-rate-contiguous-100000
half=runs/addition-half-rate-first-solution-100000
double=runs/addition-double-rate-first-solution-100000
tenth=runs/addition-tenth-rate-first-solution-100000
target/release/capri-nano verify-rates rate=1:"$unit" rate=1:"$continued" \
  rate=0.5:"$half" rate=2:"$double" rate=0.1:"$tenth" seeds=521,571,839559434
for directory in "$half" "$tenth"
do
  target/release/capri-nano smoothness action=gaps directory="$directory" \
    seeds=521,571,839559434 epochs=terminal
done
target/release/capri-nano smoothness action=loss-levels directory="$tenth" \
  seeds=521,571,839559434 epochs=terminal
target/release/capri-nano additive-spectrum directory="$tenth" \
  seeds=521,571,839559434 epochs=terminal details=true
```

#### Which frequencies are present at comparable training losses?

On seed 521, rates 1 and 0.5 first drop below 0.2 at epochs 557
and 626. The actual losses are 0.19972 and 0.19840. The four leading
frequency pairs of the mean training profile are 48, 43, 12 and 29
at both crossings, with the last two switching order. Offset 16
has the smallest weighted cosine gap at both points. The two runs
have 315 and 332 total errors respectively. Only the second run
reaches a perfect table by the deadline.

At the first crossing below 0.2 all 12 training losses were between
0.1961 and 0.2000. The smallest rate had the fewest errors on two
of the three splits. The same seed fixes both split and initialization.

| Held-out errors | Rate 0.1 | Rate 0.5 | Rate 1 | Rate 2 |
| --- | ---: | ---: | ---: | ---: |
| 521 | 4 | 319 | 314 | 379 |
| 571 | 273 | 90 | 372 | 122 |
| 839559434 | 175 | 207 | 241 | 255 |

The [matching command](src/comparison/matching.rs) selects the first
**pre-update** state strictly below each requested loss. It rejects
missing levels. After checking the completed run it replays through
the last selected gradient, compares every gradient log record in
that prefix, and saves the selected weights. It measures the count,
sum and maximum of positive loss differences up to each crossing.
For the 225 [unit-ball coordinates](normalized_limit.md) it also
reports the sum of squared group displacements across the prefix and
the largest individual group displacement. The step starting at a
crossing is excluded from the path statistics at that crossing.

```sh
for trial in "1 $continued" "0.5 $half" "2 $double" "0.1 $tenth"
do
  directory=${trial#* }
  for seed in 521 571 839559434
  do
    folder="$directory"
    if [ "$directory" = "$continued" ] && [ "$seed" = 839559434 ]; then folder="$unit"; fi
    target/release/capri-nano match-loss learning_rate="${trial%% *}" directory="$folder" \
      seeds="$seed" levels=4,3,2,1,0.5,0.2 > "$folder/matched-$seed.csv"
    epochs=$(awk -F, 'NR>1{print $4}' "$folder/matched-$seed.csv" | paste -sd,)
    for quantity in scores loss-levels rivals
    do
      target/release/capri-nano additive-spectrum directory="$folder" seeds="$seed" \
        quantity="$quantity" epochs="$epochs" details=true
    done
  done
done
```

#### Is the training loss convex along the observed GD steps?

Convexity in the scores does not carry over to the raw weights.
Let $Z$ collect the training logits, let $F=\ell\circ Z$ be the
mean training loss and write $x,y$ for two parameter vectors.
Set $\Delta Z=Z(y)-Z(x)$. The tangent gap splits exactly as

$$
\begin{aligned}
F(y)-F(x)-\langle\nabla F(x),y-x\rangle
&=\big[F(y)-F(x)-\langle\nabla\ell(Z(x)),\Delta Z\rangle\big]\\
&\quad+\big[\langle\nabla\ell(Z(x)),\Delta Z\rangle
                     -\langle\nabla F(x),y-x\rangle\big].
\end{aligned}
$$

The first bracket is nonnegative. Substituting the log-sum-exp
formula cancels the label terms and leaves the mean relative entropy
of the first softmax distributions with respect to the second.
The second bracket measures the effect of nonlinear score changes.
The [interval calculation](src/smoothness/enclosure/convexity.rs)
uses the current training gradient for the last term. It checks both
the next saved state and $y=x-\nabla F(x)/10$ in real arithmetic
from the same saved $x$. For that real step the tangent gap equals
$F(y)-F(x)+\|\nabla F(x)\|^2/10$.

| Rate 0.1 | Start epoch | Score gap | Network term | Parameter gap |
| --- | ---: | ---: | ---: | ---: |
| 521 | 800 | +4.97510e−5 | −5.60142e−5 | −6.26328e−6 |
| 571 | 3,558 | +1.29231e−5 | −1.43874e−5 | −1.46433e−6 |
| 839559434 | 1,348 | +2.07265e−6 | −2.14846e−6 | −7.58098e−8 |

These real-step values are rounded. All six parameter gaps have
strictly negative upper endpoints. This violates the supporting
hyperplane inequality even on the indicated segments. An invertible
linear change to Fourier coordinates preserves the same inequality.
This test leaves open other parameterizations and the role of
[convex classifier-only directions](basis_growth.md#3-where-does-convexity-enter).
The epochs were chosen after inspecting the gradient logs.

```sh
directory=runs/addition-tenth-rate-first-solution-100000
for selection in "521 800 3.14,3.136" "571 3558 0.426,0.425" "839559434 1348 3.2076,3.2071"
do
  read -r seed epoch levels <<< "$selection"
  target/release/capri-nano match-loss directory="$directory" learning_rate=0.1 \
    seeds="$seed" levels="$levels"
  target/release/capri-nano smoothness action=convexity directory="$directory" \
    learning_rate=0.1 seeds="$seed" epochs="$epoch"
done
```

#### Which seed missed the deadline?

**839559434** came from the [initial group scan](#how-small-can-any-of-the-225-groups-start).
For group 150 it maximized the rounded product bound at 346,957,507.
Its smallest initial raw norm was 0.3375323814. The seed still sets
both the original split and the original weights. It entered after
rate selection. This targeted search cannot estimate a failure rate
for a uniformly drawn seed.

| Epoch | Training correct | Held-out correct | Smallest held-out margin |
| ---: | ---: | ---: | ---: |
| 600 | 4,703 | 4,510 | −2.213454 |
| 650 | 4,704 | 4,587 | −1.850108 |
| 24,500 | 4,704 | 4,704 | −0.974952 |
| 100,000 | 4,704 | 4,702 | −1.320751 |

These rows are scheduled scores. The failure log covers **all 100,001
states**, including both endpoints. KL0 passed on 470,400,000 training
examples. The [audit](#checking-the-first-hit) checked the sequence of
witness records and independently recomputed all terminal classifications
and the minimum margins with the scalar model.

A full replay reproduced all 100,000 loss, gradient norm and group
norm records and the terminal weights byte for byte. The independent
scalar calculation checked both witness logits at each epoch. The
outward-rounded integer calculation then showed that each rival wins
even if all 7,200 coordinates independently change by up to 2⁻⁵².
The smallest lower bound was
4,209,204,623,815,368,427,967,158 / 2⁹⁶ ≈ 0.00005312763 at epoch 14,302.
These boxes certify failures along the binary64 path. They do not
propagate the rounding error of real GD from one epoch to the next.

The [interval calculation](real_steps.md) resolved a unique winner on
every pair at the saved terminal weights. For each nonzero offset
`d = winner − answer` modulo 97, average the difference between the
answer logit and the logit at `answer + d` on the 4,704 training rows.
Call this the profile gap. All 96 profile gaps exceed 12.2958. Here are
all the errors with their own margin minus that average.

| Pair | Answer | Winner | Signed offset | Margin | Profile gap | Deviation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 19 + 36 | 55 | 48 | −7 | −1.320751 | 12.425724 | −13.746475 |
| 23 + 32 | 55 | 48 | −7 | −0.483200 | 12.425724 | −12.908924 |
| 33 + 36 | 69 | 24 | −45 | −0.070845 | 13.834510 | −13.905355 |

The profile learned the correct ordering. Deviations on specific
inputs were large enough to reverse it. From epochs 3,250 through
100,000 inclusive, the recorded rival was at distance 7 in 54,036
states and at distance 45 in the other 42,715. Each record describes
one failing pair, so it need not give the largest error.

The full training loss at the deadline was 0.00014818415, with
gradient norm 0.00003175255. Every one of the 99,297 updates starting
at epoch 703 or later passed the observed half-descent test. One exact
GD step from the terminal dyadic weights lowers the loss and leaves
three held-out errors. This local check does not link the checkpoint
to the exact-real initialization. The first-hit experiment ends at
100,000. No conclusion about eventual solution or the limiting gradient
follows from this miss.

Use the [training command](#first-solution-by-epoch-100000) with
`seed=839559434`, then run the checks below. The final command evaluates
a [limiting direction](compact_descent.md#can-a-bad-fixed-point-have-small-training-loss)
without changing the training loop.

```sh
directory=runs/addition-unit-rate-first-solution-100000
seed=839559434
target/release/capri-nano verify-solutions directory="$directory" seeds="$seed" learning_rate=1 \
  replay=true enclose_witnesses=true
target/release/capri-nano smoothness action=blocks directory="$directory" seeds="$seed" coefficient_power=7
target/release/capri-nano smoothness action=enclosure directory="$directory" seeds="$seed" epochs=terminal
target/release/capri-nano smoothness action=gaps directory="$directory" seeds="$seed" epochs=terminal
target/release/capri-nano smoothness action=gaps directory="$directory" seeds="$seed" epochs=terminal boundary=true
```

#### Did a better additive profile correct the last error?

At epoch 25,000 exactly one prediction was wrong. The network gave
48 for 23 + 32. By 27,999 it also gave 48 for 19 + 36. By 57,999
it gave 24 for 33 + 36 as well. The observed winner tables at 57,999
and 100,000 agree everywhere. The table compares **snapshots**.
“Top four” is the share of the mean centered logit profile's power in
its four largest conjugate Fourier pairs. The gap uses the training
profile. The rectangle count uses predictions only.

| Epoch | Training loss | Training profile gap | Top four | Inconsistent rectangles | Held-out errors |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3,250 | 0.00556765 | 7.9876 | 99.16% | 64,199 | 7 |
| 5,000 | 0.00237996 | 9.2982 | 98.88% | 119,139 | 13 |
| 12,500 | 0.00078096 | 10.7333 | 98.42% | 36,476 | 4 |
| 25,000 | 0.00041800 | 11.4297 | 98.20% | 9,216 | 1 |
| 27,999 | 0.00038054 | 11.5274 | 98.17% | 18,431 | 2 |
| 57,999 | 0.00021710 | 12.0766 | 98.01% | 27,550 | 3 |
| 100,000 | 0.00014818 | 12.2958 | 97.93% | 27,550 | 3 |

At the deadline the leading pair at frequency ±43 alone carries
70.43% of the profile energy. The target has a flat spectrum across
its nonconstant character slices. The **learned logit profile** can
be highly concentrated. Its mean gap rose while new local errors
appeared. This separates the average ordering of rivals from the
strict ordering on every input.

```sh
directory=runs/addition-unit-rate-first-solution-100000
epochs=100,467,500,699,700,750,1000,1200,1500,2000,3250,5000,7500,10000,12500,14052,14302,15000,16750,17500,20000,22250,24000,25000,27500,27999,28000,30000,32000,35000,38000,40000,41250,42500,45000,47500,50000,51000,52500,55000,57500,57999,58000,60000,62500,65000,67500,70000,71000,71500,72000,72500,75000,77500,80000,82500,85000,87500,90000,92500,93000,95000,97500,99999,100000
target/release/capri-nano verify-solutions directory="$directory" seeds=839559434 learning_rate=1 \
  replay=true enclose_witnesses=true snapshot_epochs="$epochs" \
  > "$directory/hard-replay.csv" 2> "$directory/hard-replay-enclosures.log"
target/release/capri-nano additive-spectrum directory="$directory" seeds=839559434 \
  epochs="$epochs" details=true > "$directory/hard-additive-samples.csv"
for quantity in rectangles gradient completion; do
  target/release/capri-nano additive-spectrum directory="$directory" seeds=839559434 \
    epochs="$epochs" quantity="$quantity" details=true > "$directory/hard-${quantity%s}-samples.csv"
done
```

#### What happened on seeds 0 through 255?

These 256 consecutive seeds exclude the tuning seed. With rate one,
all 256 reached a strict simultaneous solution in binary64. The median
of the two middle first-hit epochs, 1,212 and 1,216, was **1,214**.

| Statistic | First-hit epoch | Seed when applicable |
| --- | ---: | ---: |
| Minimum | 495 | 137 |
| 90th percentile, rank 231 | 3,559 | 109 |
| 99th percentile, rank 254 | 9,184 | 54 |
| Maximum | 19,240 | 41 |

The runs contain 483,719 updates with one logged failure per pre-hit
state. KL0 passed on 483,719 × 4,704 = 2,275,414,176 training examples.
The [verification](#checking-the-first-hit) checked every failure log
for consecutive epochs, then recomputed all 256 final tables and margins
with the scalar model. The smallest margin was about 1.47042 × 10⁻⁶
on seed 240. Full optimizer replay is a separate, optional check.
These results say nothing conclusive about seeds outside this range.

```sh
directory=runs/addition-unit-rate-first-solution-100000
for seed in $(seq 0 255); do
  folder="$directory/seed-$seed"
  mkdir -p "$folder"
  target/release/capri-nano compare --kl0 version=v2 task=addition width=32 depth=4 classifier=tied \
    seed="$seed" schedule=constant learning_rate=1 weight_decay=0 optimizer=sgd batch=full \
    stop=solution budget=100000 history=true directory="$folder" \
    > "$folder/scores.csv" 2> "$folder/training.log" || exit 1
done
seeds=$(seq -s, 0 255)
target/release/capri-nano verify-solutions directory="$directory" learning_rate=1 \
  seeds="$seeds" > "$directory/audit-sequential.csv"
target/release/capri-nano smoothness action=blocks directory="$directory" coefficient_power=7 \
  seeds="$seeds" save_boundaries=true > "$directory/blocks-sequential.csv"
```

#### Which of the 500 runs missed the deadline?

Include seeds 0–255, the tuning seed 421, the largest 32-bit seed,
the first-row radial witness, all 16 low-count splits selected from
the first million seeds and the 225 group witnesses. These are 500
distinct seeds. The selection deliberately includes extreme cases,
so the observed fraction is unsuitable for estimating a success
probability over random seeds.

* **499 runs solved the table.** Among those hits the median epoch
  was 1,229, the 90th percentile was 3,573 and the 99th was 15,244
  (ranks 250, 450 and 495). The range was 495 to 19,240. The only
  miss was [seed 839559434](#which-seed-missed-the-deadline).
* The scalar check recomputed 500 terminal tables and checked the
  structure and recorded gaps of 1,075,629 consecutive failure
  witnesses. The extra witness comes from the missed terminal state.
  KL0 passed on 1,075,628 × 4,704 = 5,059,754,112 training examples.
  The [full replay](#checking-the-first-hit) with interval verification
  of every witness was done separately for the miss.
* All 500 prefixes admit [descent blocks](#how-long-do-the-blocks-need-to-be-at-rate-one)
  at coefficient 1/128. The median smallest block limit was 178, the
  largest was 2,392 on seed 195. Every run increased its loss at least
  once, with 108,691 increases in total. On 270 runs some starting
  state had no qualifying end in the prefix. A valid partition
  skipped such states. The missed run needs a block limit of only 190.
* The four leading frequency pairs account for at least 99.35% of
  the aligned mean profile's energy at all 499 hits. Retaining only
  these pairs in each logit vector preserves all answers in 112 cases,
  and removing them preserves all answers in zero. At the missed
  endpoint their share was 97.93%. Its training profile gap of
  12.2958 exceeded even the largest first-hit gap of 11.6778 (seed 41).
  The stopping epochs differ. This comparison supplies no universal
  threshold. The [rectangle test](#can-the-winners-alone-expose-the-last-few-errors)
  identified the exact error count on all 500 terminal tables.

Generate the [split and radius](#which-seeds-should-stress-the-two-claims)
and [group](#how-small-can-any-of-the-225-groups-start) selections
first. In a fresh run directory use the same full-batch GD command
for every member. The last four commands select only this cohort if
other seeds are present.

```sh
selection=runs/addition-first-solution-100000
directory=runs/addition-unit-rate-first-solution-100000
seeds=$({
  seq 0 255
  printf '%s\n' 421 4294967295
  awk -F, 'FNR>1 {print $3}' "$selection/initial-radius.csv"
  awk -F, 'FNR>1 {print $1}' "$selection/selection.csv"
  awk -F, 'FNR>1 {print $5}' "$selection/initial-groups.csv"
} | sort -nu | paste -sd, -)
for seed in $(printf '%s\n' "$seeds" | tr ',' ' '); do
  folder="$directory/seed-$seed"
  mkdir -p "$folder"
  target/release/capri-nano compare --kl0 version=v2 task=addition width=32 depth=4 classifier=tied \
    seed="$seed" schedule=constant learning_rate=1 weight_decay=0 optimizer=sgd batch=full \
    stop=solution budget=100000 history=true directory="$folder" \
    > "$folder/scores.csv" 2> "$folder/training.log" || exit 1
done
target/release/capri-nano verify-solutions directory="$directory" seeds="$seeds" learning_rate=1 \
  > "$directory/audit-500.csv"
target/release/capri-nano smoothness action=blocks directory="$directory" seeds="$seeds" \
  coefficient_power=7 save_boundaries=true > "$directory/blocks-500.csv"
target/release/capri-nano additive-spectrum directory="$directory" seeds="$seeds" epochs=terminal \
  > "$directory/characters-500.csv"
target/release/capri-nano additive-spectrum directory="$directory" seeds="$seeds" epochs=terminal \
  quantity=rectangles > "$directory/rectangles-500.csv"
```

#### How long do the blocks need to be at rate one?

Let `F` denote the recorded mean training loss and `g` the recorded
Euclidean gradient norm. For the block condition in
[the convergence note](convergence.md), take the energy to be `F` and
the coefficient to be 1/128. A block from `t` to `s` pays for all its
updates exactly when

```text
F(t) − F(s) ≥ (g(t)² + … + g(s−1)²) / 128.
```

Adding the costs before `t` to both sides turns this into a comparison
of two numbers, the loss plus cumulative cost at each endpoint. A stack
finds the earliest later state that qualifies for each start. Separately,
we ask which endpoints are reachable from zero with every jump at most
`K`. It suffices to keep the greatest reachable value in the preceding
`K` epochs. A sliding queue drops expired entries and earlier entries
dominated by later ones. Binary search finds the smallest feasible `K`.
The checker sums each chosen block again directly.

| Seed | First solution | Starts without a qualifying end by the first hit | Smallest K for consecutive blocks | Failed 17-step windows¹ | Start of ½ descent² | First compatible restart³ |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 421 | 1,205 | 0 | 327 | 6 | 767 | 767 |
| 1 | 807 | 32 | 261 | 52 | 661 | 661 |
| 8 | 7,791 | 0 | 217 | 0 | 914 | 1,732 |
| 35 | 4,073 | 419 | 2,259 | 312 | 3,539 | 3,539 |

1. This column counts all 17-update windows in which the corrected
   energy `F − g²/4` failed to decrease strictly. It tests the earlier
   proposal at rate one.
2. From this epoch to the recorded endpoint, each update satisfies
   `F(t) − F(t+1) ≥ g(t)²/2`.
3. Start at an epoch `T` in that final stretch. Use zero as the loss
   lower bound and `b` equal to the smallest squared norm on the
   remaining witnessed errors. The first compatible restart is the
   earliest such `T` with `2 F(T) < (100001 − T) b`. This is a test of
   compatibility with the measurements. A proof would have to justify
   the bound on every possible failed state through the deadline and
   continued descent. No training state is reset.

For example, seed 421 admits boundaries 0, 42, 369, 696, 878 and 1,205.
Seed 35 needs only 0, 3, 2,262 and 4,073 with its larger limit. Neither
example gives a bound for later epochs or other seeds.

On seeds 0 through 255 all **256** trajectories admit a partition
at coefficient 1/128 up to their first solutions. Seed 195 needs the
largest block limit of 2,392. One optimal sequence of boundaries is
0, 737, 3,129, 5,110 and 7,502. Every run included a loss increase,
with 55,722 increases in total. On 193 seeds the corrected energy
failed at least one 17-update test. On 135 seeds some starting state
had no qualifying end by the first hit. The partitions work by
skipping such states as boundaries.

`constant_cost_excluded` uses a stronger version of the obstruction in
the note. Every budget from epoch zero has to cover the **sum** of the
squared norms through the last update before success. If it is at least
100,001 times the smallest squared norm on a recorded error, a constant
error cost cannot prove the deadline from zero.
This exclusion applies on all 256 consecutive seeds at rate one.

The [checker](src/smoothness/blocks.rs) uses exact nonnegative multiples
of 2⁻¹⁹² for these comparisons and rejects overflow or lost bits.
The loss and gradient norm are rounded binary64 inputs. The initial
values are checked against the seed and the final values recomputed from
the checkpoint. Use the first-solution command above for each named
seed before running these checks. The optional boundary files stay with
the local run. Set `coefficient_power` to `p` for block coefficient 2⁻ᵖ.

```sh
directory=runs/addition-unit-rate-first-solution-100000
target/release/capri-nano verify-solutions directory="$directory" learning_rate=1 seeds=421,1,8,35
target/release/capri-nano smoothness action=blocks directory="$directory" seeds=421,1,8,35 \
  coefficient_power=7 save_boundaries=true > "$directory/block-examples.csv"
cargo test --release --locked smoothness::blocks
```

#### Can the energy decrease during several consecutive loss increases?

Yes. For the [three-step energy](paired_chords.md) write `S` for
the squared gradient norm and define

```text
E(t) = F(t) + 4 F(t+1) + 4 F(t+2) − 1.5 S(t+1).
```

The test requires `E(t) − E(t+1) ≥ S(t)/4`. It uses losses and
norms only. The [Lean proof](../../src/Transformer/Rotate90/CapriNanoVersionTwo/PairedChords.lean)
explains the two longer chords behind the coefficients. A lower
bound on their cumulative signed surplus suffices for stationarity.

In the [500-run cohort](#which-of-the-500-runs-missed-the-deadline)
there are 1,074,628 eligible starts. The last two updates of each
run have too few successors. Of 108,675 loss increases, 1,094 passed
the test. Every run also contained failures, 273,612 in total.
A nonempty suffix passing at every start existed on 495 runs. On
12 of these runs the suffix included loss increases, 17 altogether.
Seed 3003371809 passed at every eligible start from 641 onwards,
including three consecutive increases at 675, 676 and 677.

| Seed continued to 100,000 | First hit | Passing suffix starts at | Comparisons left | Stronger sufficient surplus test starts at |
| ---: | ---: | ---: | ---: | ---: |
| 421 | 1,205 | 765 | 99,233 | 766 |
| 41 | 19,240 | 409 | 99,589 | 412 |
| 729157413 | 16,244 | 960 | 99,038 | 963 |
| 839559434 | None | 701 | 99,297 | 702 |

The miss also passed throughout a long suffix. The direct comparison
uses the recorded binary64 values exactly. The surplus interpretation
and the infinite theorem require the real GD relation.

How does raw loss do at the same scale? With `9 F(t)` in place of
`E(t)`, the suffix starts earlier on 405 of the 500 runs, at the same
epoch on 55 and later on 40, counting an empty suffix as the last
possible start. From zero through the last available energy, a
partition into paying blocks exists on 152 runs for `E` and 488 for
`9 F`. In every case where both exist the latter needs a smaller
maximum block length. This particular energy accommodates some
successive rises but gives a poor test of the entire early trajectory.

```sh
first=runs/addition-unit-rate-first-solution-100000
continued=runs/addition-unit-rate-gradient-100000
target/release/capri-nano smoothness action=blocks energy=paired directory="$first" \
  > "$first/paired-500.csv"
target/release/capri-nano smoothness action=blocks energy=paired directory="$continued" \
  seeds=421,41,729157413 > "$continued/paired-tail-3.csv"
cargo test --release --locked smoothness::blocks::paired
```

Can we certify the three rises in real arithmetic? Start with the
stored epoch-675 parameters of seed 3003371809 and carry one
[192-bit interval calculation](real_steps.md#how-can-we-follow-five-steps-without-resetting)
through five **real** GD steps. The table rounds each lower bound
down and each upper bound up. The last column subtracts the
[squared vector term](paired_chords.md#does-the-square-in-3-matter-on-a-real-trajectory)
from the excess over the required payment.

| Step from checkpoint | Loss increase above | Energy drop above | Excess over `S/4` above | Combined chord surplus below |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.00009344 | 0.02860 | 0.00748 | −0.00125 |
| 1 | 0.00030475 | 0.03190 | 0.00586 | −0.00546 |
| 2 | 0.00059982 | 0.03690 | 0.00547 | −0.00932 |

Each energy drop pays for the step even though the combined chord
surplus is negative. In a separate check starting at **seed 39's
original real initialization**, the first four updates give
`E(0) − E(1) > 107.49` and `E(1) − E(2) < −105.85`. Thus the direct
test fails as an every-step argument from initialization. Both
builds gave identical integer reports for both trajectories.

```sh
directory=runs/addition-unit-rate-first-solution-100000
target/release/capri-nano verify-solutions directory="$directory" learning_rate=1 \
  seeds=3003371809 replay=true snapshot_epochs=675
for build in target target/checked
do
  suffix=
  if [ "$build" = target/checked ]; then suffix=-checked; fi
  "$build/release/capri-nano" smoothness action=extended directory="$directory" \
    seeds=3003371809 epochs=675 steps=5 > "$directory/extended-675$suffix.csv"
  "$build/release/capri-nano" smoothness action=extended directory="$directory" \
    seeds=39 epochs=0 steps=4 > "$directory/extended-first$suffix.csv"
done
cmp "$directory/extended-675.csv" "$directory/extended-675-checked.csv"
cmp "$directory/extended-first.csv" "$directory/extended-first-checked.csv"
cargo test --release --locked smoothness::enclosure::network::extended
```

#### Can strict progress alone imply stationarity?

[The sliding-window proof](compact_descent.md) uses the minimum of
the current loss and the next `K − 1` losses. Suppose every moving state
at or below the starting ceiling has a strictly lower loss within the
next `K` updates. The size of the improvement may depend on the state.
On a compact space with a continuous update, that condition suffices
for the gradient to tend to zero if it is continuous and zero at fixed
points. For Nano the normalized coordinates extend the unit GD step
continuously to a compact product of closed balls.

[Lean also proves the conditional deadline](../../src/Transformer/Rotate90/CapriNanoVersionTwo/WindowDeadline.lean).
It needs a lower bound on the decrease between consecutive window
minima whenever the last state of the first window has a nonpositive
margin. The proof gives no numerical value for this bound. Moreover,
for any ceiling above log 97, a neighborhood of the stationary tied
family rules out the strict progress test on the entire sublevel.
Using this criterion requires control of a smaller region or a later
start.

How long do we wait for the first strictly lower loss? For each start,
a stack keeps the losses still waiting for a decrease. When a lower
loss arrives we remove every larger one at the top. An unresolved
start with `r` updates left excludes all window sizes through `r`.
The largest of the resolved waits and these lower bounds `r + 1` is
the least size consistent with all complete windows. A second pass
checks the rolling minima directly. Both passes compare the recorded
binary64 losses as exact dyadic numbers.

* Across seeds 0–255 the median such size was 26 and the largest was
  997 on seed 195. Size 17 failed on 185 seeds. Ten runs ended with
  68 starts in total still waiting for a decrease.
* On seed 421 through 100,000 updates the least size was 23. Every
  start before the endpoint saw a decrease. Among the 1,183 pairs
  of consecutive windows whose first window ended before the hit,
  the smallest drop in the minimum was 0.0006190633 at start 382.
  Charging this amount once per 23 steps gives too little to force
  the deadline from the initial window. From epoch 767 onward every
  step decreased the recorded loss. The smallest of the 438 pre-hit
  drops was 0.00005121325 at 1,204. This amount would suffice from
  767 if guaranteed on all future failures.

The budget check multiplies the smallest observed drop by the number
of disjoint windows left through 100,000 and compares it with the
first window minimum. Only 28 of 256 first-hit prefixes passed this
check at their respective least sizes. These are finite observations.
They give no lower bound for unobserved states.

```sh
directory=runs/addition-unit-rate-first-solution-100000
target/release/capri-nano smoothness action=windows directory="$directory" seeds="$(seq -s, 0 255)"
target/release/capri-nano smoothness action=windows directory="$directory" seeds="$(seq -s, 0 255)" window=17
directory=runs/addition-unit-rate-gradient-100000
target/release/capri-nano smoothness action=windows directory="$directory" seeds=421 start_epoch=767
```

#### Can a real GD step increase the loss?

Yes. The [integer interval calculation](real_steps.md) starts from the
original 24-bit draws and evaluates Box–Muller, all 4,704 training rows
and the full real gradient with outward rounding. It covers the first
two consecutive updates, including the gradient at the resulting state.

| Seed | Consequence in real arithmetic at rate one |
| ---: | --- |
| 39 | Loss rises by more than 0.3537 on the second update. The gradient Lipschitz constant on that step exceeds 2.017. |
| 54 | The first squared gradient norm exceeds twice the initial loss. No block length from zero permits ½ descent. |
| 2859140805 | Even with unlimited waiting, a partition into loss descent blocks from zero requires a coefficient below 0.118. The corrected energy at epoch one is below −23.28. |

In a separate calculation, include all points within 2⁻⁶⁰ in each
coordinate of seed 421's saved epoch-1,204 weights. Every such point has
exactly one wrong answer. One exact-real GD step gives 9,409 strictly
correct answers everywhere in the box with minimum margin above 0.000321.
At radius 2⁻⁵² this check leaves one sign unresolved. Reaching the
smaller box from the real initialization remains open.

For seed 41, one exact-real GD step at the saved epoch-19,239 weights
also fixes the last error. Its worst held margin increases from below
−0.0000974 to above 0.0000599.

What happens when we improve only the arithmetic of the first update?
The [first-step diagnostic](real_steps.md#how-sensitive-is-the-path-to-rounding-the-first-step)
uses the same seed, split, full mean gradient and unit step. After the
first update it continues both calculations with the binary64 kernels.
The second column bounds the actual reference error at epoch one by
integer intervals. The last two distances compare two numerical paths.

| Seed | First update error in maximum norm | Largest separation through 1,000 | Epoch | Separation at 1,000 |
| ---: | ---: | ---: | ---: | ---: |
| 839559434 | [4.0295, 4.0299] × 10⁻¹⁶ | 1.5050 × 10⁻¹⁰ | 703 | 5.5630 × 10⁻¹¹ |
| 421 | [9.8795, 9.8797] × 10⁻¹⁶ | 2.0980 × 10⁻⁴ | 757 | 5.2558 × 10⁻⁵ |
| 41 | [6.1427, 6.1429] × 10⁻¹⁶ | 2.4428 × 10⁻⁹ | 352 | 4.1772 × 10⁻¹⁰ |

The hard seed has the smallest peak separation of these three. Even
its first update error is greater than 2⁻⁵², so a sequence of
independent boxes of that radius misses the real trajectory already
at epoch one.

```sh
directory=runs/addition-unit-rate-first-solution-100000
target/release/capri-nano smoothness action=rounding directory="$directory" \
  seeds=839559434,421,41 through=1000 > "$directory/rounding-three.csv" 2> "$directory/rounding-three.log"
```

The hard seed's log contains 25 distinct failing pairs. The
[larger box test](real_steps.md#how-much-separation-can-a-failure-tolerate)
chooses a witness from those pairs separately at every epoch. It
uses outward integer bounds on the rival's lead throughout each box
and on the distance between the two numerical paths.

The replay passed at **all 100,001 epochs** for seed 839559434.
Every coordinate can vary independently by **2⁻²⁴** (about
5.96 × 10⁻⁸) at each state. Even on this larger box at least one
fixed rival at that epoch beats the correct answer by more than
0.00004909. The checker used 22 different operand pairs. Its
smallest certified lead occurred at epoch 1,772. The search first
selected the final radius at epoch 18,280.

The largest certified upper bound on separation from the diagnostic
path was 1.55613 × 10⁻¹⁰, rounded up, at epoch 100,000. The common
radius is more than **383 times** this maximum. Both numerical paths
therefore miss the deadline. The diagnostic path changes the rounding
of the first update only. We still lack a propagated enclosure for
the real trajectory over 100,000 steps.

```sh
directory=runs/addition-unit-rate-first-solution-100000
CARGO_PROFILE_RELEASE_OVERFLOW_CHECKS=true CARGO_TARGET_DIR=target/checked cargo build --release --locked
target/checked/release/capri-nano smoothness action=rounding failure_boxes=true \
  directory="$directory" seeds=839559434 through=100000 \
  > "$directory/hard-neighborhoods.csv" 2> "$directory/hard-neighborhoods.log"
```

Use the [replay command](#how-much-of-the-additive-signal-reaches-the-gd-step)
to generate the epoch-1,204 snapshot. Epoch zero requires only the seed.
The report gives lower and upper integer endpoints with a common
denominator 2⁹⁶. The two builds produced identical prefix and small-box
reports.

```sh
directory=runs/addition-unit-rate-first-solution-100000
mkdir -p "$directory"
cargo build --release --locked
CARGO_PROFILE_RELEASE_OVERFLOW_CHECKS=true CARGO_TARGET_DIR=target/checked cargo build --release --locked
for build in target target/checked
do
  suffix=
  if [ "$build" = target/checked ]; then suffix=-checked; fi
  "$build/release/capri-nano" smoothness action=enclosure directory="$directory" \
    seeds=39,54,2859140805,421,650495152 epochs=0 steps=2 > "$directory/real-prefix$suffix.csv"
  "$build/release/capri-nano" smoothness action=enclosure directory="$directory" \
    seeds=421 epochs=1204 radius_units=68719476736 > "$directory/real-robust$suffix.csv"
done
cmp "$directory/real-prefix.csv" "$directory/real-prefix-checked.csv"
cmp "$directory/real-robust.csv" "$directory/real-robust-checked.csv"
target/release/capri-nano smoothness action=enclosure directory="$directory" \
  seeds=421 epochs=1204,1205,467,767 > "$directory/real-solutions.csv"
target/release/capri-nano smoothness action=enclosure directory="$directory" \
  seeds=421 epochs=1204 radius_units=17592186044416 > "$directory/real-wider-box.csv"
target/release/capri-nano verify-solutions directory="$directory" seeds=41 learning_rate=1 \
  replay=true snapshot_epochs=19239
target/release/capri-nano smoothness action=enclosure directory="$directory" seeds=41 epochs=19239
directory=runs/addition-unit-rate-gradient-100000
target/release/capri-nano smoothness action=enclosure directory="$directory" seeds=421 epochs=100000
cargo test --release --locked smoothness::enclosure
```

#### Can a small endpoint change hide a steep step?

Yes. For seed 650495152 the endpoint gradient secant on the second
step is less than 1.041. Every valid gradient Lipschitz constant
for that segment exceeds 2.352. The loss still decreases by more
than 2.91. For seed 39 the loss rises on step two with an endpoint
secant below 1.892.

Use [both gradients and the change in loss](endpoint_bounds.md).
The first two steps here start at the original real initialization.
All 7,200 coordinates of the intermediate interval state pass into
step two. Each lower bound for the segment is the larger of (1)
and (2) in the note, rounded down. The last column uses (3) and
applies to a gradient bound on the **entire parameter space**.

| Seed | Update | Endpoint secant interval | Segment lower bound | Global lower bound |
| ---: | ---: | ---: | ---: | ---: |
| 39 | 2 | [1.8909, 1.8911] | 2.4682 | 3.0170 |
| 54 | 2 | [1.4777, 1.4782] | 1.6626 | 1.9817 |
| 2859140805 | 2 | [1.0515, 1.0516] | 2.3245 | 2.3660 |
| 421 | 2 | [1.4278, 1.4283] | 1.7929 | 2.1389 |
| 650495152 | 2 | [1.0400, 1.0401] | 2.3520 | 2.3788 |
| 839559434 | 2 | [1.5596, 1.5604] | 1.8355 | 2.2155 |
| 571 | 2 | [1.2920, 1.2926] | 2.0426 | 2.2523 |

The first step of seed 650495152 already requires a segment
constant above 2.724. On a separate local step from the saved
epoch-467 weights of seed 421 the secant is below 1.991 and the
segment constant exceeds 2.0073. These checks exclude descent
arguments that assume every constant is below two.
At epoch 1,204, the secant alone raises the lower bound for the
[first-solution step](#how-much-does-the-gradient-turn-inside-a-step)
to 0.0023505. All 18 endpoint calculations gave identical integer
enclosures with and without release overflow checks.

```sh
directory=runs/addition-unit-rate-first-solution-100000
for build in target target/checked
do
  suffix=
  if [ "$build" = target/checked ]; then suffix=-checked; fi
  "$build/release/capri-nano" smoothness action=endpoint-bounds directory="$directory" \
    seeds=39,54,2859140805,421,650495152,839559434,571 epochs=0 steps=2 \
    > "$directory/endpoint-prefix$suffix.csv"
  "$build/release/capri-nano" smoothness action=endpoint-bounds directory="$directory" \
    seeds=421 epochs=467,767,1204,1205 > "$directory/endpoint-checkpoints$suffix.csv"
done
cmp "$directory/endpoint-prefix.csv" "$directory/endpoint-prefix-checked.csv"
cmp "$directory/endpoint-checkpoints.csv" "$directory/endpoint-checkpoints-checked.csv"
```

#### How much does the gradient turn inside a step?

For seed 650495152 the gradient secant across the entire second
update is below 1.041. Zoom in on the fraction from $27/8192$ to
$28/8192$ of the same step. The secant there lies between **65.5930
and 65.5942**. This forces the gradient Lipschitz constant on the
whole step above 65.5930, even though the loss drops by more than
2.91. A global constant on that split exceeds 65.7196 by (3).

Here are lower bounds from [shorter chords](endpoint_bounds.md#where-inside-a-step-should-we-look)
of the first two real GD steps. We start from eight equal parts and
bisect the most informative part four times. For seed 650495152 we
also start with the whole step and bisect fourteen times. The table
keeps the strongest certified segment bound per step, rounded down.

| Seed | First update | Second update |
| ---: | ---: | ---: |
| 39 | 2.2114 | 42.4682 |
| 421 | 2.3471 | 6.4810 |
| 571 | 2.0738 | 15.5671 |
| 650495152 | 6.0101 | 65.5930 |
| 839559434 | 1.9924 | 5.2428 |
| 2859140805 | 11.7044 | 29.1746 |

For local steps from seed 421's stored states at epochs 467, 767
and 1,204, the same eight-part search gives lower bounds of 2.0955,
0.86631 and 0.0023519 respectively. All 298 chord records matched
byte for byte in the two builds.

```sh
directory=runs/addition-unit-rate-first-solution-100000
for build in target target/checked
do
  suffix=
  if [ "$build" = target/checked ]; then suffix=-checked; fi
  "$build/release/capri-nano" smoothness action=chords directory="$directory" \
    epochs=0 steps=2 subdivisions=8 refinements=4 seeds=650495152,39,2859140805 \
    > "$directory/chords-large$suffix.csv"
  "$build/release/capri-nano" smoothness action=chords directory="$directory" \
    epochs=0 steps=2 subdivisions=8 refinements=4 seeds=421,839559434,571 \
    > "$directory/chords-standard$suffix.csv"
  "$build/release/capri-nano" smoothness action=chords directory="$directory" \
    epochs=467,767,1204 steps=1 subdivisions=8 refinements=4 seeds=421 \
    > "$directory/chords-late$suffix.csv"
  "$build/release/capri-nano" smoothness action=chords directory="$directory" \
    epochs=0 steps=2 subdivisions=1 refinements=14 seeds=650495152 \
    > "$directory/chords-deep$suffix.csv"
done
for label in large standard late deep
do
  cmp "$directory/chords-$label.csv" "$directory/chords-$label-checked.csv" || exit 1
done
```

For each of three stored epoch-100,000 states, start an exact real
unit GD step. Bound the gradient Lipschitz constant on the **whole
segment**, including the interior. The [calculation](segment_curvature.md)
encloses the product of the real Hessian with the starting gradient
at every position on the line.

| Seed | Equal parts | Upper bound on the segment constant | Upper bound on the weighted curvature divided by squared gradient norm | Same ratio from endpoint losses |
| ---: | ---: | ---: | ---: | ---: |
| 421 | 1 | 1.513 | 0.613 | [0.000008192, 0.000008194] |
| 421 | 2 | 0.757 | 0.307 | [0.000008192, 0.000008194] |
| 41 | 1 | 0.240 | 0.104 | [0.000011448, 0.000011450] |
| 839559434 | 1 | 0.681 | 0.284 | [0.000008788, 0.000008790] |

All three segments have gradient Lipschitz constant below one.
Each step drops the mean training loss by at least half the squared
gradient norm, even on the seed that missed the deadline. The
independent endpoint calculation encloses the signed integral much
more tightly. It leaves the maximum gradient turn undetermined.
No row bounds a later step or implies convergence of an infinite run.

Use the `stop=budget` runs for seeds 421 and 41 and the
`stop=solution` run for 839559434. The two builds produced identical
integer bounds for all four rows.

```sh
missed=runs/addition-unit-rate-first-solution-100000
continued=runs/addition-unit-rate-gradient-100000
cargo build --release --locked
CARGO_PROFILE_RELEASE_OVERFLOW_CHECKS=true CARGO_TARGET_DIR=target/checked cargo build --release --locked
for build in target target/checked
do
  suffix=
  if [ "$build" = target/checked ]; then suffix=-checked; fi
  "$build/release/capri-nano" smoothness action=curvature directory="$missed" \
    seeds=839559434 > "$missed/curvature-missed$suffix.csv"
  "$build/release/capri-nano" smoothness action=curvature directory="$continued" \
    seeds=421,41 > "$continued/curvature-solved$suffix.csv"
  "$build/release/capri-nano" smoothness action=curvature directory="$continued" \
    seeds=421 subdivisions=2 > "$continued/curvature-solved-two$suffix.csv"
done
cmp "$missed/curvature-missed.csv" "$missed/curvature-missed-checked.csv"
cmp "$continued/curvature-solved.csv" "$continued/curvature-solved-checked.csv"
cmp "$continued/curvature-solved-two.csv" "$continued/curvature-solved-two-checked.csv"
target/release/capri-nano smoothness action=enclosure directory="$missed" seeds=839559434 epochs=terminal
target/release/capri-nano smoothness action=enclosure directory="$continued" seeds=421,41 epochs=terminal
```

For a tighter bound, carry the [third derivative of the gradient
along the line](segment_curvature.md#why-keep-the-next-two-derivatives)
as an interval. The table gives outward-rounded bounds for the least
Lipschitz constant between points on each step. At epoch 767 on
seed 421, 32 equal parts bring the upper bound below one. The
lower bound in this row uses the stronger result from the short
chord above. Epochs 1,204 and 19,239 immediately precede the
respective first solutions. Seed 729157413 is another continued
run with its first hit at epoch 16,244.

| Seed | Starting epoch | Parts | Lower bound | Upper bound |
| ---: | ---: | ---: | ---: | ---: |
| 421 | 767 | 32 | 0.86631 | 0.87562 |
| 421 | 1,204 | 4 | 0.00233971 | 0.00236361 |
| 41 | 19,239 | 1 | 0.000084363 | 0.000084447 |
| 421 | 100,000 | 1 | 0.000013695 | 0.000013716 |
| 41 | 100,000 | 1 | 0.000013295 | 0.000013299 |
| 729157413 | 100,000 | 1 | 0.000012584 | 0.000012594 |
| 839559434 | 100,000 | 1 | 0.000011421 | 0.000011429 |

The missed run has the **smallest** constant among the four steps
starting at 100,000. Local smoothness at that point says little about
which sums are correct. All seven calculations agree with the two-loss
identity for the weighted curvature. The two release builds return
identical integer endpoints.

```sh
first=runs/addition-unit-rate-first-solution-100000
continued=runs/addition-unit-rate-gradient-100000
for build in target target/checked
do
  suffix=
  if [ "$build" = target/checked ]; then suffix=-checked; fi
  "$build/release/capri-nano" smoothness action=curvature order=3 directory="$first" \
    seeds=421 epochs=767 subdivisions=32 > "$first/taylor-start-descent-refined$suffix.csv"
  "$build/release/capri-nano" smoothness action=curvature order=3 directory="$first" \
    seeds=421 epochs=1204 subdivisions=4 > "$first/taylor-hit-refined$suffix.csv"
  "$build/release/capri-nano" smoothness action=curvature order=3 directory="$first" \
    seeds=41 epochs=19239 > "$first/taylor-before-41$suffix.csv"
  "$build/release/capri-nano" smoothness action=curvature order=3 directory="$first" \
    seeds=839559434 > "$first/taylor-terminal-missed$suffix.csv"
  "$build/release/capri-nano" smoothness action=curvature order=3 directory="$continued" \
    seeds=421,41 > "$continued/taylor-terminal-solved$suffix.csv"
  "$build/release/capri-nano" smoothness action=curvature order=3 directory="$continued" \
    seeds=729157413 > "$continued/taylor-after-729157413$suffix.csv"
done
for file in "$first/taylor-start-descent-refined" "$first/taylor-hit-refined" \
  "$first/taylor-before-41" "$first/taylor-terminal-missed" \
  "$continued/taylor-terminal-solved" "$continued/taylor-after-729157413"
do
  cmp "$file.csv" "$file-checked.csv" || exit 1
done
target/release/capri-nano smoothness action=enclosure directory="$continued" seeds=729157413 epochs=terminal
```

The [cumulative condition](segment_curvature.md#what-if-a-few-segments-are-steep)
allows occasional steep steps. Lean proves that the gradients tend to
zero if the cumulative excess above a fixed threshold below two,
weighted by the squared gradient norms, stays bounded above. The
excess is signed. The required infinite bound remains open here.

#### Do the logits solve addition in the additive Fourier basis?

With rate 1 and seed 421, the energy fraction explained by a common
logit profile shifted by the sum rose from 0.000005969 at initialization
to 0.019308 at epoch 467 and 0.944969 at the first solution. At that
solution, three sine–cosine pairs account for **99.9972% of the aligned
profile's energy** and 95.54% of the centered embedding table's energy.
The [derivation and intervention](additive_spectrum.md) explain the
rank-one target for each mode and the constraint imposed by width 32.

At epoch 1,205, rank frequency pairs by the amplitude of the aligned
training profile. Keep only the first few pairs of each row's logits,
or remove them. Neither intervention changes the weights.

| Pairs included, in order | Aligned energy of newest pair | Coherence of newest pair | Correct when kept | Correct when removed |
| --- | ---: | ---: | ---: | ---: |
| 32 | 48.7710% | 95.89% | 1,878 | 6,737 |
| 32, 13 | 33.6057% | 95.25% | 7,521 | 614 |
| 32, 13, 11 | 17.6205% | 92.23% | 9,407 | 28 |
| 32, 13, 11, 26, 45, 33, 2 | 0.00015% | 0.90% | 9,409 | 47 |

The seven-pair prefix is the first perfect one in this order. The
three-pair margin is −0.18647, the seven-pair margin 0.07260 and the
unfiltered margin 0.00055148. Restoring another pair can reduce the
margin. On seed 0 the first three pairs, 33, 37 and 24, already preserve
all 9,409 predictions. Seed 1 needs seven pairs in its own order.

The two sufficient uniform margin bounds at seed 421's first hit are
−18.05 using residual ranges and −2.04 using even and odd parts.
At this point the direct score check succeeds while these bounds
remain inconclusive.

```sh
directory=runs/addition-unit-rate-first-solution-100000
target/release/capri-nano additive-spectrum directory="$directory" seeds=0,1,421 \
  epochs=0,467,first details=true > "$directory/additive-examples.csv"
cargo test --release --locked additive_spectrum
```

With `details=true`, the frequency ranking for each checkpoint is
written to `seed-<seed>/additive-spectrum-<epoch>.csv`. Use
`epochs=terminal` for the last saved state of a completed run.

To inspect intermediate states, request their weights during a full
replay. The verifier retains the selected states until all checks pass.
It compares existing checkpoints byte for byte and writes missing
states to separate `replay-<seed>-<epoch>.bin` files. Repeating a replay
checks earlier snapshots without overwriting them. The spectrum command
uses the original checkpoint when available.

```sh
epochs=100,250,400,467,500,600,700,767,800,900,1000,1100,1204,1205
target/release/capri-nano verify-solutions directory="$directory" learning_rate=1 seeds=421 \
  replay=true snapshot_epochs="$epochs"
target/release/capri-nano additive-spectrum directory="$directory" seeds=421 \
  epochs="0,$epochs" details=true > "$directory/character-growth.csv"
```

At epoch 100, seed 421 already ranks 32, 11 and 13 first, with just
76 correct held-out rows. The aligned fraction rises from 7.23% at
epoch 600 to 66.23% at 700 and 86.94% at 767. On seed 41 the four
leading pairs at epoch 100 are 36, 35, 33 and 15. At its first solution
at 19,240 the same set appears in the order 35, 36, 15 and 33.

#### Which part of GD builds the basis?

Inspect the normalized table before feeding any pairs to the model.
Take its centered Gram matrix and average along cyclic diagonals.
At a perfect fit each nonzero Fourier pair is a circle in a separate
two-dimensional plane. Width 32 then permits at most 16 such pairs.
The [derivation](basis_growth.md) gives the exact decomposition of
the error into distortions of the circles and overlap of their planes.

| Rate 1, initial group | Median fraction of Gram energy invariant under shifts | Median table energy in four leading pairs | Median effective pair count |
| --- | ---: | ---: | ---: |
| 500 initializations | 25.94% | 11.13% | 46.59 |
| Same seeds at epoch 467 | 95.46% | 82.91% | 3.96 |
| 499 first solutions | 98.98% | 96.69% | 3.06 |

Medians here use the lower middle value. The four largest powers
accounted for at least 90.93% of the centered table energy at these
499 first hits. The missed seed 839559434 reached 90.26% at the
deadline. A cutoff of 90.5% suggested by these endpoints fails in
both directions. Seed 386 first solves at 87.45%, and seed 199 at
epoch 467 already has 96.29% with seven held-out errors. At rate 0.1
seeds 521, 571 and 839559434 first solve with 96.41%, 97.43% and
96.85% respectively.

We can separate the effect of the two uses of the tied table on
the **actual** GD update. Select frequencies 32, 13 and 11 by their
energy in the final table of seed 421. Sum their powers in unit-ball
coordinates. For each update use the same two endpoint radii for
both terms of the [finite difference](basis_growth.md#2-what-changes-the-power-of-a-pair-in-one-update).

| Epochs at rate 1 | Initial power | Input contribution | Classifier contribution | Final power | Final invariant fraction |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0–100 | 0.074808 | +0.005237 | +0.022131 | 0.102176 | 0.199929 |
| 100–600 | 0.102176 | −0.190781 | +0.343727 | 0.255122 | 0.371708 |
| 600–800 | 0.255122 | +0.096294 | +0.506259 | 0.857675 | 0.978569 |
| 800–1,205 | 0.857675 | −0.024308 | +0.091012 | 0.924378 | 0.991014 |

The signs can disagree even within one step. On seed 521 with
rate 0.1, the last 230 updates end at epoch 2,730. For all 690
combinations of these updates and the eventual three leading pairs
(48, 43, 1), the classifier-only derivative favors increasing that
pair's amplitude. In 227 of the 690 cases the actual power decreases.
The classifier and input contributions have opposite signs 688 times.
The selection of the three pairs is retrospective.

Repeat the selection separately for 16 consecutive seeds at rate 1
and three harder cases at rate 0.1. The net gain in the eventual
three strongest pairs is positive in every run. The classifier term
accounts for **61.41% to 126.22%** of that gain on seeds 0–15.
Seven of these seeds have negative total input contributions. For
521, 571 and 839559434 at rate 0.1 the classifier shares are 76.58%,
87.11% and 73.98%. Each fraction uses all the updates to the first
solution, counting both signs.

Can we avoid choosing the frequencies in hindsight? At each state
take the largest sum over all selections of a prescribed size.
Lean proves [convexity of this absolute power](basis_growth.md#4-can-the-strongest-frequencies-change-when-the-surface-is-smoothed)
in the effective table, including changes of rank and finite averages
of fixed translations. Equation (10) splits a block's change into
linear work on the old leaders and two nonnegative terms. The sign
of the work along GD is a separate question.

```sh
unit=runs/addition-unit-rate-first-solution-100000
tenth=runs/addition-tenth-rate-first-solution-100000
target/release/capri-nano additive-spectrum quantity=basis directory="$unit" \
  epochs=0,467,terminal > "$unit/weight-basis.csv"
target/release/capri-nano additive-spectrum quantity=basis \
  directory=runs/addition-unit-rate-contiguous-100000 seeds=386 epochs=terminal
target/release/capri-nano additive-spectrum quantity=basis directory="$tenth" \
  seeds=521,571,839559434 epochs=0,467,terminal
target/release/capri-nano basis-growth directory="$unit" learning_rate=1 seeds=421 \
  epochs=100,600,800,1205 > "$unit/growth-intervals-421.csv"
target/release/capri-nano basis-growth directory="$tenth" learning_rate=0.1 \
  seeds=521 epochs=2500,terminal > "$tenth/growth-intervals-521.csv"
awk -F, '$5==32||$5==13||$5==11 {initial[$3]+=$7; input[$3]+=$9;
  classifier[$3]+=$10; final[$3]+=$8; fraction[$3]=$16}
  END{for (start in initial) print start,initial[start],input[start],classifier[start],final[start],fraction[start]}' \
  "$unit/growth-intervals-421.csv" | sort -n
awk -F, '$3==2500&&($5==48||$5==43||$5==1) {declines+=$12; negative+=$13; opposing+=$14}
  END{print declines,negative,opposing}' "$tenth/growth-intervals-521.csv"
target/release/capri-nano basis-growth directory="$unit" learning_rate=1 seeds="$(seq -s, 0 15)" \
  epochs=1,25,50,100,150,200,250,300,350,400,450,467,500,550,600,terminal > "$unit/growth-first-sixteen.csv"
target/release/capri-nano basis-growth directory="$tenth" learning_rate=0.1 seeds=521,571,839559434 \
  epochs=1,100,467,800,1000,1500,2000,2500,terminal > "$tenth/growth-tenth.csv"
awk -F, 'FNR>1 {
  input[$1,$5]+=$9; output[$1,$5]+=$10; leader[$1,$6]=$5; seeds[$1]=1
} END{for(seed in seeds){
  first=0; second=0
  for(rank=1; rank<=3; rank++){
    frequency=leader[seed,rank]
    first+=input[seed,frequency]; second+=output[seed,frequency]
  }
  print seed,first,second,second/(first+second)
}}' "$unit/growth-first-sixteen.csv" "$tenth/growth-tenth.csv" | sort -n
```

#### Does the absolute power grow over a block?

Choose four leading pairs **at the start of each window**. Compute
their linear work and the power of their displacement. Reselect the
four best at the end and add the gain from the exchange. This
[identity](basis_growth.md#4-can-the-strongest-frequencies-change-when-the-surface-is-smoothed)
holds for arbitrary window lengths. It uses neither labels nor a
choice of terminal frequencies.

| Seed and epochs at rate 1 | Length | Windows | Nonpositive linear work | Nonincreasing absolute power | Nonincreasing fraction | Different leader set |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 421, 0–1,205 | 1 | 1,205 | 131 | 106 | 51 | 39 |
| 421, 0–1,205 | 16 | 1,190 | 6 | 1 | 0 | 153 |
| 421, 0–1,205 | 32 | 1,174 | 5 | 0 | 0 | 253 |
| 1, 0–807 | 64 | 744 | 140 | 16 | 0 | 163 |
| 1, 0–807 | 256 | 552 | 73 | 0 | 0 | 263 |
| 1, 807–1,500 | 512 | 182 | 182 | 182 | 0 | 0 |

On seed 421, epochs 0–32 give linear work −0.052376, motion power
+0.033148 and a gain of +0.023246 from replacing three leaders.
The sum +0.004018 explains how power can grow against the initial
linear prediction. On seed 1 after the first solution, **all 182**
listed windows of length 512 lose absolute power while increasing
the fraction. For example from 807 to 1,319 the same four pairs go
from 0.936778 to 0.936120 while gaining 0.218 percentage points of
the centered energy. This rules out long-term monotone growth of
absolute power on these windows.

Use the [continued training](#can-gd-leave-the-set-of-correct-answers)
for seed 1 and the run stopped at the first solution for seed 421.

```sh
first=runs/addition-unit-rate-first-solution-100000
continued=runs/addition-unit-rate-gradient-100000
target/release/capri-nano verify-solutions directory="$first" seeds=421 learning_rate=1 \
  replay=true snapshot_epochs="$(seq -s, 0 1205)"
target/release/capri-nano solution-set directory="$continued" seeds=1 learning_rate=1 \
  through=1500 snapshot_epochs="$(seq -s, 0 1500)" > "$continued/return-1.csv" 2> "$continued/return-1-windows.csv"
for choice in "$first 421 1205" "$continued 1 1500"; do
  read -r directory seed finish <<< "$choice"
  target/release/capri-nano additive-spectrum quantity=basis-windows directory="$directory" \
    seeds="$seed" start=0 through="$finish" pairs=1,3,4,8,16,48 windows=1,2,4,8,16,32,64,128,256,512,1024 \
    > "$directory/power-$seed.csv"
  awk -F, '$5==4 {phase=($1==1&&$2>=807 ? "continuation" : "approach")
    if ($1==1&&$2<807&&$3>807) next
    key=phase " " $4; count[key]++; work[key]+=($8<=0); decline[key]+=($7<=$6)
    share[key]+=($12<=0); changes[key]+=($10>0)}
    END{for (key in count) print key,count[key],work[key],decline[key],share[key],changes[key]}' \
    "$directory/power-$seed.csv" | sort -k1,1 -k2,2n
done
```

#### Can GD leave the set of correct answers?

Yes, even after 220 successive correct states. At rate 1 on seed 1 the
first perfect epoch is 807. Every state up to and including 1,026
remains correct. There are errors at **each of 24 consecutive states**
from 1,027 to 1,050. Training continues through them without any change
of rule. The scheduled evaluations at 1,000 and 1,250 both miss the
excursion.

| Epoch | Training errors | Held-out errors | Worst signed margin | Energy in four leading table pairs | Aligned fraction of centered scores |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,026 | 0 | 0 | +0.15885 | 97.390% | 94.95% |
| 1,027 | 0 | 2 | −0.35993 | 97.389% | 94.89% |
| 1,032 | 3,708 | 3,724 | −25.63833 | 96.949% | 68.68% |
| 1,050 | 0 | 1 | −0.02635 | 97.316% | 94.03% |
| 1,051 | 0 | 0 | +0.02789 | 97.319% | 94.08% |

The four leaders are 2, 44, 9 and 4, in that order at all five
checkpoints. The last wrong row is (67, 39) with rival 7 and correct
answer 9. Fixed-point intervals with 96 fractional bits resolve the
individual classifications at these saved weights. The separate
aggregate loss test at 1,050 is inconclusive. This check does not
enclose the accumulated rounding error of GD.

Measure the distance to [all score tables with margin at least one](solution_set.md).
The squared distance sums over all 9,409 rows. Below 1/2 every answer
must be correct at that state. At epoch 1,001 on seed 1 this distance
already falls below the cutoff. The later excursion shows why this
pointwise certificate cannot guarantee future correctness. Even
entering the closed set with margin one at 1,907 permits a drop below
one at 2,061, this time with all answers still correct.

| Seed | Epochs | Window length | Windows | Loss increases | Squared distance increases | Top-four fraction declines |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 421 | 0–1,205 | 1 | 1,205 | 232 | 344 | 51 |
| 421 | 0–1,205 | 16 | 1,190 | 65 | 420 | 0 |
| 421 | 0–1,205 | 64 | 1,142 | 0 | 438 | 0 |
| 1 | 807–1,500 | 1 | 693 | 13 | 19 | 9 |
| 1 | 807–1,500 | 256 | 438 | 15 | 7 | 45 |
| 1 | 807–1,500 | 512 | 182 | 0 | 0 | 0 |

Every possible starting epoch in the stated range is included if its
endpoint is also in range. For seed 1, before the first solution,
2 of 744 chords of length 64 have negative curvature after [uniform
line averaging](solution_set.md#3-how-much-does-a-multistep-chord-smooth-the-training-loss).
In contrast, from 807 to 1,500 every nonzero chord at every listed
length has positive averaged curvature despite the excursion.

On seed 421 the distance falls to 0.9692 at the first correct state
(1,205), below $\sqrt{1/2}$ at 1,271 and to zero at 2,239. At the
last of these epochs the gradient norm is 0.002298 and the raw
weights are still 14.35 Euclidean units from the weights at epoch
100,000. That endpoint is a diagnostic reference chosen after training.
Neither distance enters the updates.

```sh
continued=runs/addition-unit-rate-gradient-100000
for seed in 1 421; do
  folder="$continued/seed-$seed"
  mkdir -p "$folder"
  target/release/capri-nano compare --kl0 version=v2 task=addition width=32 depth=4 classifier=tied \
    seed="$seed" schedule=constant learning_rate=1 weight_decay=0 optimizer=sgd batch=full \
    stop=budget budget=100000 history=true directory="$folder" \
    > "$folder/scores.csv" 2> "$folder/training.log" || exit 1
done
epochs=1026,1027,1032,1050,1051
target/release/capri-nano solution-set directory="$continued" seeds=1 margin=1 learning_rate=1 \
  through=1500 snapshot_epochs="$epochs" > "$continued/return-1.csv" 2> "$continued/return-1-windows.csv"
target/release/capri-nano solution-set directory="$continued" seeds=421 margin=1 learning_rate=1 \
  through=2239 > "$continued/approach-421.csv" 2> "$continued/approach-421-windows.csv"
target/release/capri-nano solution-set directory="$continued" seeds=1 margin=1 learning_rate=1 \
  through=2061 > "$continued/robust-1.csv" 2> "$continued/robust-1-windows.csv"
target/release/capri-nano additive-spectrum quantity=basis directory="$continued" seeds=1 epochs="$epochs"
target/release/capri-nano additive-spectrum directory="$continued" seeds=1 epochs="$epochs"
target/release/capri-nano smoothness action=loss-levels directory="$continued" seeds=1 epochs="$epochs"
```

The [replay](src/comparison/solution_set.rs) checks the logged loss,
gradient statistics and group sizes, compares available first-hit,
epoch 467 and terminal weights on reaching them and evaluates the
full table at every step. Standard output has one row per state.
The window summaries on standard error split the chords into approach,
crossing and continuation. Omit `through` to reach the recorded terminal
epoch.

#### Do averaged scores stay correct through this excursion?

On seed 1 use all 694 consecutive states from 807 through 1,500.
For every row and fixed rival average the signed score difference
over each window. Only then take the minimum over rivals. Taking
the minimum at each state before averaging gives a lower bound
because that operation is free to change the rival at each epoch.

| States per mean | Overlapping windows | Means with errors | Largest error count | Smallest mean-score margin | Windows with inconclusive lower bound |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 694 | 24 | 7,432 | −27.26741 | 24 |
| 8 | 687 | 24 | 729 | −2.71316 | 26 |
| 16 | 679 | 24 | 134 | −1.10477 | 29 |
| 32 | 663 | 19 | 11 | −0.26456 | 41 |
| 48 | 647 | 0 | 0 | +0.01555 | 54 |
| 64 | 631 | 0 | 0 | +0.09975 | 65 |
| 128 | 567 | 0 | 0 | +0.21384 | 4 |
| 192 | 503 | 0 | 0 | +0.31611 | 0 |

For windows failing the lower-bound test, the mean itself can be
right or wrong. At 48 states all 647 means are correct. The window
1,030–1,077 is the tightest, on input (33, 28). Shorten it to
1,030–1,075 and this held-out row fails with margin −0.011649.
Restoring epoch 1,076 gives +0.002156. The shorter scan below covers
every 47-state window that meets the 24 erroneous states. All other
47-state windows consist entirely of correct states.

The [calculation](src/additive_spectrum/mean_scores.rs) uses binary64
prefix sums separately for each batch. The single-state classifications
agree with all 694 checks from the full GD replay. The largest change
in the reported minimum margin is below $2.3\cdot10^{-13}$. The
experiment averages outputs for analysis and never feeds an average
back into the optimizer.

```sh
continued=runs/addition-unit-rate-gradient-100000
# Use the consecutive seed-1 snapshots from the power-window experiment.
target/release/capri-nano additive-spectrum quantity=mean-scores directory="$continued" \
  seeds=1 start=807 through=1500 windows=1,2,4,8,16,24,32,48,64,96,128,192,256,384,512 > "$continued/mean-1.csv"
target/release/capri-nano additive-spectrum quantity=mean-scores directory="$continued" \
  seeds=1 start=977 through=1100 windows=1,32,40,41,42,43,44,45,46,47,48,49,50 > "$continued/boundary-1.csv"
awk -F, 'NR>1 {size=$4; errors=$5+$6; count[size]++; missed[size]+=(errors>0)
  if(errors>peak[size]) peak[size]=errors
  if(count[size]==1||$7<minimum[size]) minimum[size]=$7
  uncertain[size]+=($9>0)}
  END{for(size in count) print size,count[size],missed[size],peak[size]+0,minimum[size],uncertain[size]}' \
  "$continued/mean-1.csv" | sort -n
```

#### How can all longer averages be checked at once?

Take one input and one rival. At each saved state enclose their
signed margin in integer units of $2^{-96}$. Subtract the proposed
reserve. Let $S_j$ be the sum of the first $j$ **lower** endpoints,
starting at zero. For an end index $j$ and minimum length $h$, the
worst lower bound on a sum is

$$
S_j-\max_{0\le i\le j-h}S_i.
$$

The prefix maximum gains only one candidate as $j$ increases.
A positive minimum over all endpoints, inputs and rivals proves
the requested reserve for every mean of length at least $h$ in the
scanned interval. The [integer check](src/smoothness/enclosure/window_reserve.rs)
also searches length $h-1$ using **upper** endpoints to exhibit a
failure when possible. A negative upper bound after restoring the
subtracted reserve certifies that failure. The minimum sum and the
minimum average need not occur at the same window length.

For a small check take the last wrong state of the seed-1 excursion
and its successor. Give each raw coordinate at **each** checkpoint an
independent radius $2^{-52}$. The minimum margin of the two-state
mean exceeds 0.00076790 for all weights in these boxes. State 1,050
alone has margin below −0.02635. Both witnesses use (67, 39), correct
class 9 and rival 7. The bounds apply to real forward passes in the
specified boxes. They do not assert that exact GD from the original
random draw stays in those boxes.

```sh
continued=runs/addition-unit-rate-gradient-100000
CARGO_PROFILE_RELEASE_OVERFLOW_CHECKS=true CARGO_TARGET_DIR=target/checked cargo build --release --locked
target/checked/release/capri-nano smoothness action=window-reserve directory="$continued" \
  seeds=1 start=1050 through=1051 states=2 reserve_units=0 radius_units=17592186044416
# Use the consecutive seed-1 snapshots for the full test. The proposed reserve is 1/512.
target/checked/release/capri-nano smoothness action=window-reserve directory="$continued" \
  seeds=1 start=807 through=1500 states=47 reserve_units=154742504910672534362390528 \
  radius_units=17592186044416 > "$continued/window-reserve-1.csv" 2> "$continued/window-reserve-1.log"
```

#### Can a window solve the task even if every state fails?

Yes. Seed 571 at rate 0.1 first solves at 6,367. At epochs
6,138–6,145 the full-table error counts are respectively **1, 1, 1,
1, 4, 514, 2,279 and 5,830**. The mean scores over these eight states
already solve every pair. With seven states (6,138–6,144) the held-out
input (1, 17) loses to class 20 by more than 0.20228. Including the
eighth state, the same input is the tightest one, now against class 16.

At state $t$ write $H_t$ for the array of last hidden vectors and
$E_t$ for the normalized, rescaled tied classifier table. Each logit
array is $H_t E_t^\top$. Put a bar over a quantity to denote the mean
over these eight epochs. Compare averaging before and after different
parts of the calculation.

| Diagnostic on 6,138–6,145 | Training errors | Held-out errors | Minimum training margin | Minimum held-out margin |
| --- | ---: | ---: | ---: | ---: |
| $\overline{H_t E_t^\top}$ | 0 | 0 | +0.577811 | +0.073524 |
| $\bar H\bar E^\top$ | 0 | 0 | +0.550189 | +0.069281 |
| $\bar H E_{6138}^\top$ | 0 | 0 | +0.558559 | +0.101100 |
| $\bar H E_{6145}^\top$ | 0 | 1 | +0.517385 | −0.166954 |
| Single forward pass at $\bar w$ | 98 | 134 | −1.960371 | −2.601974 |

The mean scores differ from the product of the two means by
$\overline{(H_t-\bar H)(E_t-\bar E)^\top}$, by expanding and using
linearity of averaging. Here the first classifier can already read
the mean representation correctly without this covariance. The
last classifier misses one held-out row on the same representation.
The averaged raw weights yield 232 errors. All combinations are
post-training diagnostics. The experiment keeps the original tied
classifier in every training step.

The [interval forward passes](src/smoothness/enclosure/network/mean.rs)
resolve all ten split and method combinations, allowing independent
coordinate perturbations up to $2^{-52}$ around each saved weight.
Margins above are rounded. For example the minimum eight-state mean
margin lies between 0.07352372 and 0.07352374. The single-epoch counts
use separate intervals at the exact saved weights. The window was
found in a scan of epochs 5,800–6,367. Only one of 561 eight-state
windows there solved all inputs. None of the 57 means of length 512
did. Each of those 57 missed only (1, 17). This example shows how a
time average can cross the classification boundary early. It does
not give a late reserve on every window as required by the
[window theorem](solution_set.md#4-can-time-averages-settle-the-original-predictions).

```sh
directory=runs/addition-tenth-rate-first-solution-100000
CARGO_PROFILE_RELEASE_OVERFLOW_CHECKS=true CARGO_TARGET_DIR=target/checked cargo build --release --locked
binary=target/checked/release/capri-nano
"$binary" solution-set directory="$directory" learning_rate=0.1 seeds=571 \
  snapshot_epochs="$(seq -s, 1 6367)" > "$directory/checked-distance-571.csv" 2> "$directory/checked-distance-571-windows.csv"
target/release/capri-nano additive-spectrum quantity=mean-scores directory="$directory" seeds=571 \
  start=5800 through=6367 windows=1,2,4,8,16,32,47,64,128,192,256,384,512 > "$directory/mean-571.csv"
"$binary" smoothness action=loss-levels directory="$directory" seeds=571 epochs="$(seq -s, 6138 6145)"
"$binary" smoothness action=window-reserve directory="$directory" seeds=571 start=6138 through=6145 \
  states=8 reserve_units=4951760157141521099596496896 radius_units=17592186044416
"$binary" smoothness action=mean-forward directory="$directory" seeds=571 \
  start=6138 through=6145 radius_units=17592186044416
```

#### Can the exact architecture solve addition using one frequency pair?

Yes. The [explicit construction](character_construction.md) uses the
first block to approximate the four products in the sine and cosine
addition formulas. The three remaining writes cancel the input in the
readout plane and add the result. Extra channels keep the RMS denominator
nearly constant. The analytic margin exceeds 0.029 for every ordered pair
and every nonzero frequency modulo 97.

The [test](src/additive_spectrum/construction.rs) evaluated all 96 ×
9,409 = 903,264 cases with the Kernite and independent scalar forward
passes. The largest projected error was 0.00129810 and the smallest
margin was 0.04697233. The specified weights exist only in the test.
No training run uses them.

```sh
cargo test --release --locked additive_spectrum::construction -- --nocapture
```

#### When must more than one frequency contribute?

The [loss bound](cosine_capacity.md) uses the split, the tied readout
and the four bounded residual writes. It puts an upper bound on the
sum of the positive cosine coefficients of the mean aligned training
profile. On seeds 0 through 255 the computed upper bounds range from
73.8 to 74.4. On seed 421 the bound is 74.1.

| Positive cosine pairs allowed | Conservative training loss floor on split 421 | First recorded loss below it at rate 1 |
| ---: | ---: | ---: |
| At most one | 0.922351598 | 714 |
| At most two | 0.000654593 | 51,319 |

The first strict solution at epoch 1,205 already had three large pairs.
By epoch 100,000 the loss of 0.00037369 would require at least 0.2969
positive cosine weight outside any two pairs. The measured sum outside
32 and 13 was 8.97155, including 8.00127 at frequency 11. These are
coefficients of the training profile, twice the real Fourier coefficients
in the per-frequency files. The proof allows arbitrary sine terms.
The floors are real-arithmetic inequalities and the observed crossings
use binary64 training records.

Seed 41 gives the same two-pair floor. Its loss first crossed below
it at epoch 14,052. For all 5,188 states from then through 19,239 the
loss stayed below that threshold while the pair (20, 87) still gave
rival 29 a higher score than answer 10. The loss bound forces some
positive weight in a third pair without guaranteeing every prediction.

```sh
target/release/capri-nano additive-spectrum quantity=capacity seeds=41,421
target/release/capri-nano additive-spectrum quantity=capacity seeds="$(seq -s, 0 255)"
cargo test --release --locked additive_spectrum::capacity
```

For the longer trajectory, continue the same GD update after the first
hit. This command also reproduces the training records used above.

```sh
directory=runs/addition-unit-rate-gradient-100000
folder="$directory/seed-421"
mkdir -p "$folder"
target/release/capri-nano compare --kl0 version=v2 task=addition width=32 depth=4 classifier=tied \
  schedule=constant learning_rate=1 weight_decay=0 batch=full stop=budget budget=100000 \
  optimizer=sgd history=true seed=421 directory="$folder" > "$folder/scores.csv" 2> "$folder/training.log"
target/release/capri-nano additive-spectrum quantity=gradient seeds=421 directory="$directory" epochs=first,terminal
target/release/capri-nano additive-spectrum seeds=421 directory="$directory" epochs=first,terminal details=true
```

The capacity checker needs no checkpoint. It evaluates the signed mask moments
and all 47 frequency ratios with integers. The tests also check all
1,128 choices of two distinct conjugate pairs before reducing by symmetry.

#### How early can we identify the eventual frequencies?

For each seed choose four pairs by the training profile at initialization,
epoch 100 or the first strict solution. Apply each fixed choice to the
**first solution's** logits. The [forecast comparison](src/additive_spectrum/forecast.rs)
checks the two training configurations, KL0 totals and byte equality
of the early score, gradient and failure logs with their longer prefixes.
It uses held-out scores only for evaluation.

Across seeds 0 through 127, the network itself was still at 8,461
correct held-out predictions out of 128 × 4,705 at epoch 100. Each
intervention below scores 128 × 9,409 = 1,204,352 rows. The energy
column averages the share of the full aligned profile across seeds.
The leader is the strongest training frequency pair at the first hit.

| Selection time | Seeds including the leader | Mean aligned energy | Correct when kept | Correct when removed | Seeds still perfect when kept |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initialization | 10 | 9.45% | 78,111 | 1,085,706 | 0 |
| Epoch 100 | 117 | 89.98% | 1,069,780 | 113,780 | 10 |
| First solution | 128 | 99.98% | 1,203,697 | 14,482 | 30 |

On seeds 128 through 255, the epoch-100 network itself had 8,316 correct
held-out predictions. The same selection at epoch 100 found the eventual
leader on **112 of 128** seeds. These four pairs accounted for 85.40% of
the aligned energy on average. Keeping them at the first solution
preserved 1,039,874 of 1,204,352 predictions, including 13 entire
tables. Removing them left 129,845 correct. Across the two groups the
early choices found the leader on 229 of 256 seeds.

Early concentration is a tendency. Seed 22's four early choices cover
only 5.55% of the aligned energy at its first solution. Even knowing
the leading four pairs at the solution does not generally preserve
every prediction.

```sh
directory=runs/addition-unit-rate-first-solution-100000
early=runs/addition-unit-rate-early-100
for seed in $(seq 0 255); do
  prefix="$early/seed-$seed"
  mkdir -p "$prefix"
  target/release/capri-nano compare --kl0 version=v2 task=addition width=32 depth=4 classifier=tied \
    seed="$seed" schedule=constant learning_rate=1 weight_decay=0 optimizer=sgd batch=full \
    stop=solution budget=100 history=true directory="$prefix" \
    > "$prefix/scores.csv" 2> "$prefix/training.log" || exit 1
done
target/release/capri-nano additive-spectrum quantity=forecast seeds="$(seq -s, 0 255)" \
  directory="$directory" early_directory="$early" > "$early/forecast-sequential.csv"
```

#### Which rival survives the longest?

At a fixed checkpoint rank the 48 pairs by training profile power.
For each unsigned offset from 1 through 48, sum the four leading
cosine gaps weighted by the positive parts of twice their real
coefficients. The [forecast](src/additive_spectrum/rivals.rs) orders
offsets by this sum, smallest first. It abstains if all four weights
vanish. The comparison with the full profile uses the even gap from
all 48 pairs, including signed coefficients.

The outcome is the unsigned circular distance between the correct
answer and its rival in the **last recorded failure before the first
solution**. There can be multiple errors at that epoch. The log stores
one witness. The last column counts matches across all recorded
witnesses from epoch 1,000 onward. A slow seed contributes more rows
to that column, while the other columns give each seed equal weight.

| Seeds | Forecast epoch | First choice correct | In the first three | Full profile first choice correct | Later witness matches |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0–127 | 0 | 3/128 | 13/128 | 5/128 | 89/130,564 |
| 0–127 | 100 | 33/128 | 66/128 | 23/128 | 32,203/130,564 |
| 0–127 | 467 | 66/128 | 95/128 | 64/128 | 59,642/130,564 |
| 128–255 | 0 | 1/128 | 9/128 | 5/128 | 33/116,194 |
| 128–255 | 100 | 31/128 | 61/128 | 24/128 | 19,488/116,194 |
| 128–255 | 467 | 62/128 | 101/128 | 58/128 | 53,619/116,194 |
| 256–319 | 0 | 3/64 | 6/64 | 1/64 | 1,101/67,077 |
| 256–319 | 467 | 32/64 | 48/64 | 31/64 | 23,980/67,077 |

The most frequent final offset occurs five, seven and five times in
these three groups respectively. At initialization there were eight,
seven and two abstentions, counted as misses. There were none at
epoch 467. Across the first 256 seeds, the first-choice counts were
4 at initialization, 64 at epoch 100 and 128 at epoch 467.
The rule was motivated by seed 839559434, outside all three groups.
At epoch 467 it selected frequencies 41, 43, 42 and 28 and gave
offset 7 the smallest weighted gap. The rival in the recorded witness
had distance 7 at epochs 3,250–11,357 and 12,072–57,999. At epochs
11,358–12,071 and 58,000–100,000 it had distance 45.
Predicting the offset leaves the duration open.

```sh
directory=runs/addition-unit-rate-first-solution-100000
early=runs/addition-unit-rate-early-100
additional=runs/addition-unit-rate-contiguous-100000
target/release/capri-nano additive-spectrum quantity=rivals directory="$directory" \
  seeds="$(seq -s, 0 255)" epochs=0,467 witness_directory="$directory" > "$directory/rivals-sequential.csv"
target/release/capri-nano additive-spectrum quantity=rivals directory="$early" \
  seeds="$(seq -s, 0 255)" epochs=100 witness_directory="$directory" > "$early/rivals-sequential-early.csv"
target/release/capri-nano additive-spectrum quantity=rivals directory="$additional" \
  seeds="$(seq -s, 256 319)" epochs=0,467 witness_directory="$additional" > "$additional/rivals-256-319.csv"
target/release/capri-nano additive-spectrum quantity=rivals directory="$directory" seeds=839559434 epochs=467
cargo test --release --locked additive_spectrum::rivals
```

Omit `witness_directory` to predict from a checkpoint without reading
later errors. An external epoch-100 prefix is checked against the longer
run before scoring it. The command reports rank zero for an abstention.

#### Which training updates repair a held-out margin?

At rate 2 on seed 839559434 the pair $85+12=0$ modulo 97 was
the only error from epoch 814 through epoch 848. The winning class
was 85. A real GD step **from the saved epoch 848 weights** moves the
margin against 85 from −0.0015507501 to +0.0056851193. Interval
evaluation resolves every row before and after the step. The other
9,408 remain correct. The decimals here are rounded. The CSV gives
integer enclosures in units of $2^{-96}$.

For a fixed rival $c$ and answer $y$, write $m=z_y-z_c$ and
$v=-\eta\nabla F(w)$ for the full training update. The
[directional calculation](src/smoothness/enclosure/margin_step.rs)
evaluates $m(w)$, $Dm(w)[v]$ and $m(w+v)$ separately with interval
arithmetic. Subtract the first two from the last to bound the complete
nonlinear remainder. Here the derivative gives +0.0072322315 of a
gain of +0.0072358694. The remainder is +0.0000036379. For frequency
pair $k,97-k$, apply the same linear functional to each of the three
logit vectors $z$,

$$
\frac{2}{97}\sum_{j=0}^{96}z_j
\left[\cos\left(\frac{2\pi k(j-y)}{97}\right)
-\cos\left(\frac{2\pi k(j-c)}{97}\right)\right].
$$

Summing over $1\le k\le48$ gives the entire margin by Fourier inversion.
The constant term cancels. The largest two positive contributions to
the derivative here come from frequencies 1 and 34, +0.00189639 and
+0.00158068. The cosine enclosures use the same integer series bounds
as the [original initialization](real_steps.md).

At rate 1 the last three errors on this seed all have **positive**
one-step changes at the deadline. The fixed rival can still lead by
far more than that change. The profile column averages the margin for
the same relative rival over the training pairs.

| Input | Answer | Rival | Training profile | Margin at 100,000 | Linear change | Remainder |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 19 + 36 | 55 | 48 | 12.42572 | −1.32075 | +0.0000226398 | +1.27 × 10⁻¹⁰ |
| 23 + 32 | 55 | 48 | 12.42572 | −0.48320 | +0.0000213952 | +8.44 × 10⁻¹¹ |
| 33 + 36 | 69 | 24 | 13.83451 | −0.07085 | +0.0000129931 | +2.23 × 10⁻¹⁰ |

For $19+36$ the contributions to the **margin** from frequencies 48
and 43 are −5.38005 and +4.53070. The first of these contributes
+0.0000163549 to the **derivative**. Earlier the same margin was
+7.30762 at 5,000, −0.68276 at 35,000 and −1.69112 at 70,000.
Its changes can reverse sign over long intervals. These calculations
give no guarantee of a future crossing. Each real step begins at the
specified binary64 state. Rounding errors from preceding updates are
outside these enclosures.

```sh
unit=runs/addition-unit-rate-first-solution-100000
double=runs/addition-double-rate-first-solution-100000
seed=839559434
probes=85+12=85,19+36=48,23+32=48,33+36=24
target/release/capri-nano verify-solutions directory="$double" seeds=$seed \
  learning_rate=2 replay=true winner_history=true enclose_witnesses=true snapshot_epochs=848
target/release/capri-nano smoothness action=margin-step directory="$double" \
  seeds=$seed epochs=848 learning_rate=2 probes=$probes details=true check_table=true
target/release/capri-nano verify-solutions directory="$unit" seeds=$seed \
  learning_rate=1 replay=true snapshot_epochs=5000,35000,70000
target/release/capri-nano smoothness action=margin-step directory="$unit" \
  seeds=$seed epochs=5000,35000,70000,100000 learning_rate=1 probes=$probes details=true
```

On seed 571 at rate 1, all 37 remaining errors at the deadline have
offset +2 (20 cases) or −2 (17). The even training gap at distance
two was 0.968 at epoch 467, the smallest of the 48 distances. It had
grown to 9.649 by the deadline. Frequency 15 contributes +4.309 to
the training gaps averaged with those 20 and 17 weights. Its mean
contribution on the 37 errors is **−1.606**. One real unit step from
the saved weights improves 17 of those margins and worsens 20. Their
sum decreases by 0.00029422. The sum for these fixed rivals can be
checked without assuming that the winners will stay fixed.

At rate 0.5 the same frequency 15 has 96.3% coherence at the first
solution, compared with 36.6% at the rate 1 deadline. Rate 2 also
solves, with a different leading set of frequencies. Thus a large
mean additive gap can coexist with the wrong phase on specific rows.

```sh
directory=runs/addition-unit-rate-contiguous-100000
target/release/capri-nano smoothness action=gaps directory="$directory" seeds=571 \
  epochs=terminal > "$directory/gaps-571.csv"
probes=$(awk -F, 'NR>1{print $6 "+" $7 "=" $9}' "$directory/gaps-571.csv" | paste -sd,)
target/release/capri-nano smoothness action=margin-step directory="$directory" \
  seeds=571 epochs=terminal learning_rate=1 probes="$probes" details=true
for directory in "$directory" runs/addition-half-rate-first-solution-100000 \
  runs/addition-double-rate-first-solution-100000
do
  target/release/capri-nano additive-spectrum directory="$directory" \
    seeds=571 epochs=467,terminal details=true
done
```

#### Which pair repairs the last error at rate 0.1?

For each previous miss the replay verified every stored failure
in a box of radius $2^{-52}$ and the terminal weights byte for byte.
The three runs contain 2,730 + 6,367 + 5,544 = 14,641 failed states.
For each last one, evaluate one **real** GD step at rate $1/10$.
The interval calculation verifies 9,408 strict winners before it and
9,409 afterward. It encloses the change in the margin against the
specified rival and the contribution of each pair of frequencies.

| Seed | Last wrong row | Rival | Before | After | Largest absolute contribution | Leading frequency in the final table |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| 521 | 73 + 96 = 72 | 70 | −0.179401 | +0.006307 | 43 at +0.181209 | 48 |
| 571 | 1 + 17 = 18 | 16 | −0.001686 | +0.001522 | 25 at +0.001547 | 46 |
| 839559434 | 17 + 90 = 10 | 93 | −0.000268 | +0.000950 | 1 at +0.000970 | 28 |

In all three cases the largest contribution comes from a different
frequency than the largest power in the final table. The two rate
columns `rate_units` and `rate_upper_units` enclose the rational rate
in units of $2^{-96}$. Each real step starts from its own saved
binary64 point. These checks do not enclose the preceding trajectory
from the exact real initialization.

```sh
directory=runs/addition-tenth-rate-first-solution-100000
for selection in "521 2729 73+96=70" "571 6366 1+17=16,1+17=20" "839559434 5543 17+90=93"
do
  read -r seed epoch probes <<< "$selection"
  target/release/capri-nano verify-solutions directory="$directory" learning_rate=0.1 \
    seeds="$seed" replay=true winner_history=true enclose_witnesses=true snapshot_epochs="$epoch"
  target/release/capri-nano smoothness action=margin-step directory="$directory" \
    seeds="$seed" epochs="$epoch" probes="$probes" learning_rate=0.1 details=true check_table=true
done
```

#### How low must the held-out loss be?

The fixed sufficient cutoff for the mean is $\log(2)/4705$.
The [exact cutoff from the unlabeled scores](loss_threshold.md) is
the mean loss with the predicted classes as labels plus the smallest
top-two lead divided by 4,705. A strict comparison with this second
cutoff is necessary and sufficient. Both tests apply separately to
the training rows and to the full table with their own row counts.

At rate 1, seed 421 has just one error at epoch 1,204.
Its excess loss $E$ equals the smallest lead $\delta$. One update
later, $E=0$ while the lead is positive. The fixed test still fails.
The same pattern occurs at quite different losses on seed 41.

| Seed | Epoch | Held-out errors | Mean held-out loss | Total excess | Smallest lead |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 421 | 1,204 | 1 | 0.04222071 | 0.00296367 | 0.00296367 |
| 421 | 1,205 | 0 | 0.04213708 | 0 | 0.00055148 |
| 41 | 19,239 | 1 | 0.00216352 | 0.00009742 | 0.00009742 |
| 41 | 19,240 | 0 | 0.00216341 | 0 | 0.00005993 |
| 839559434 | 20,000 | 4 | 0.00421073 | 2.36947 | 0.20500 |
| 839559434 | 70,000 | 3 | 0.00171835 | 3.01934 | 0.22318 |

In the last two rows, even the number of errors falls while the
total excess rises. The [binary64 check](src/additive_spectrum/levels.rs)
computes the predictions before reading the answers. It sums the
score differences directly to avoid subtracting two nearly equal
losses. At every epoch from 0 through 1,205 on seed 421 the strict
test agrees with the direct margin count on all three tables.

```sh
directory=runs/addition-unit-rate-first-solution-100000
for selection in "421 $(seq -s, 0 1205)" "41 19239,19240" "839559434 20000,70000"
do
  seed=${selection%% *}
  epochs=${selection#* }
  target/release/capri-nano verify-solutions directory="$directory" seeds="$seed" \
    learning_rate=1 replay=true snapshot_epochs="$epochs"
  target/release/capri-nano additive-spectrum quantity=loss-levels \
    directory="$directory" seeds="$seed" epochs="$epochs"
done
```

#### Can a training loss below 0.0001 force every answer?

No, if only the architecture is specified. Consider seed 41 at
epoch 100,000 and rate 1. Every answer is correct. The smallest
held-out margin $m$ is 1.25632 on $45+82=30$ modulo 97 against class
3. Use the margin gradient at this checkpoint to specify a second
point in the **same** parameter space,

$$
w^*=w-\frac{5m(w)}{4\|\nabla m(w)\|^2}\nabla m(w).
$$

The linear prediction is $m(w)-5m(w)/4=-m(w)/4$. The
[interval check](src/smoothness/enclosure/loss_levels.rs) evaluates
the actual nonlinear network at both points. It includes both uses
of the tied embedding rows when differentiating. It never saves the
constructed weights or uses them for training.

| Seed 41 | Training mean loss | Held-out mean loss | Worst training margin | Worst held-out margin |
| --- | ---: | ---: | ---: | ---: |
| Recorded weights | 0.00005292071 | 0.00026515925 | 8.59722 | 1.25632 |
| Distance 0.01035 away | 0.00005307084 | 0.00039487675 | 8.50258 | −0.29769 |

The second point has one strict error on the held-out split and
none on the training split. The loss of the **mean aligned training
profile** even falls from 0.00000919510 to 0.00000918748. The test
refutes the proposed architectural implication at 0.0001. It leaves
open whether original seeded GD can reach a failure below that level.
The same calculation at the saved 100,000-step states of seeds 421
and 729157413 also produces one held-out error each.

For a recorded failure, seed 521 at 100,000 has training loss
0.00010183883 and one wrong pair. On $9+58=67$ the network predicts
83. The average training gap for this offset is +11.4916, while this
particular margin is −0.09128. Its one-step change is +0.00002304.

Does the **training** gradient repair the constructed held-out
errors? One unit step raises all three targeted margins, by 0.00432,
0.90165 and 0.08513 for seeds 41, 421 and 729157413 respectively.
All three remain negative. On the actual seed 571 checkpoint, the
worst held-out margin instead falls by 0.00006286 in one unit step.
These are local evaluations from the specified weights. No trajectory
has been restarted from a constructed point.

The interval report uses endpoints in units of $2^{-96}$. It
compares the total loss against the baseline total plus the smallest
lead. At equality these intervals overlap and `exact_test` reports
`unresolved`. The direct margin intervals still certify the error.

```sh
directory=runs/addition-unit-rate-gradient-100000
target/release/capri-nano smoothness action=loss-levels directory="$directory" \
  seeds=41,421,729157413 epochs=terminal challenge=true unit_response=true
directory=runs/addition-unit-rate-contiguous-100000
target/release/capri-nano smoothness action=loss-levels directory="$directory" \
  seeds=521,571 epochs=terminal unit_response=true
target/release/capri-nano smoothness action=margin-step directory="$directory" \
  seeds=521 epochs=terminal probes=9+58=83 learning_rate=1
```

#### How much of the additive signal reaches the GD step?

Each cosine centered on the answer would improve the loss if we
could add it directly to the logits. The [gradient probe](src/additive_spectrum/gradient.rs)
computes the parameter gradients for a common score derivative and the
remaining row-specific terms independently through the tied network.
It checks that their sum agrees with the training gradient. The common
profile is either flat in Fourier space or the actual mean aligned
score derivative. The [lower bound](additive_spectrum.md#what-survives-the-map-back-to-weights)
allows any nonnegative rescaling of the remainder.

| Seed and epoch | Gradient norm | Flat component cosine with remainder | Flat lower bound | Aligned component cosine with remainder | Aligned lower bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| 421 at 0 | 5.34004 | 0.03014 | 0.90321 | 0.03076 | 0.90319 |
| 421 at 1,205 | 0.00714583 | −0.99496 | 0.00685580 | −0.92467 | 0.00714508 |
| 41 at 19,240 | 0.0001740039 | −0.99708 | 0.0001739987 | −0.99140 | 0.0001740026 |

At seed 421's first solution the 48 negative cosine derivatives divided
by the mean wrong probability range from 0.20490 to 1.79095. Their sum
is 48.5, as the character identity predicts. The even and odd probability
bound drops from 1.001425 at epoch 1,204 to 0.999735 at 1,205, certifying
the strict hit in those scores. This test uses all rows. Only the
training rows enter the derivative calculation.

```sh
directory=runs/addition-unit-rate-first-solution-100000
target/release/capri-nano verify-solutions directory="$directory" seeds=41,421 learning_rate=1 \
  replay=true snapshot_epochs=100,467,600,700,767,1204
target/release/capri-nano additive-spectrum directory="$directory" seeds=41,421 \
  epochs=100,467,600,700,767,first details=true > "$directory/early-modes.csv"
target/release/capri-nano additive-spectrum directory="$directory" seeds=41,421 \
  epochs=0,100,467,600,700,767,1204,first quantity=gradient details=true \
  > "$directory/gradient-bounds.csv"
cargo test --release --locked additive_spectrum::gradient
```

The per-frequency files are named `cosine-forces-<epoch>.csv`. A
geometric lower bound evaluated at a checkpoint gives no uniform
guarantee at future epochs.

We also inspected **every** state on seed 421 through its first hit.
The recomputed losses and gradient norms matched all 1,205 pre-update
records. From epoch 767 through 1,204 the minimum of the aligned lower
bound divided by loss was 0.268616. The flat minimum was 0.257734.
The maximum ratio of the probability upper bound to mean training
wrong probability was 38.21565. All three extrema occurred at 1,204.
These are rounded measurements of the 438 remaining failed states.
The [reciprocal estimate](convergence.md#can-the-required-gradient-shrink-with-the-loss)
explains why a lower bound proportional to loss can help even when a
constant error cost from initialization fails.

```sh
epochs=$(seq -s, 1 1205)
target/release/capri-nano verify-solutions directory="$directory" seeds=421 learning_rate=1 \
  replay=true snapshot_epochs="$epochs"
target/release/capri-nano additive-spectrum directory="$directory" seeds=421 \
  epochs="0,$epochs" quantity=gradient > "$directory/forces-complete-421.csv"
```

#### Can the winners alone expose the last few errors?

On a connected training graph, strict winners solve addition exactly
when all training predictions agree and **no rectangle is inconsistent**.
A rectangle fails if its two diagonal sums of predicted classes differ
modulo 97. The [counting argument](winner_rectangles.md) shows that
one wrong answer breaks 9,216 rectangles, the smallest positive count.
It also identifies the count with the deficit in a fourth spectral
moment averaged over all 97 output characters.

Take a predicted row and column as an anchor. Reconstruct every class
from them by addition and subtraction. If this additive reconstruction
agrees with the training labels it is correct everywhere. The number
of inconsistent rectangles through that anchor counts the exact errors.
Whenever there are fewer than 97 errors, some anchor must pass. The
[checker](src/additive_spectrum/rectangles.rs) withholds the held-out
labels until after the decision. It requires unique winners and checks
connectivity separately for each split.

| Seed | Epoch | Inconsistent rectangles | Training errors | Total errors inferred |
| ---: | ---: | ---: | ---: | ---: |
| 421 | 767 | 3,825,114 | 27 | 459 |
| 421 | 1,000 | 36,858 | 0 | 4 |
| 421 | 1,204 | 9,216 | 0 | 1 |
| 421 | 1,205 | 0 | 0 | 0 |
| 41 | 10,000 | 9,216 | 0 | 1 |
| 41 | 12,000 | 18,431 | 0 | 2 |
| 41 | 19,239 | 9,216 | 0 | 1 |
| 41 | 19,240 | 0 | 0 | 0 |
| 839559434 | 100,000 | 27,550 | 0 | 3 |

All 256 first-hit tables on seeds 0–255 had zero violations. Of the
1,206 states through seed 421's first hit, 446 admitted an anchor.
Every estimate agreed with the subsequent labeled check. From 767
onward every epoch admitted an anchor, and neither the rectangle count
nor the total error count increased. Yet **45 individual transitions
from right to wrong** occurred on 44 different pairs through epoch 790.
From 1,135 through 1,204 there was exactly one error at every epoch.

On seed 41 even the count rose. From 10,000 to 12,000 the loss fell
from 0.00102528 to 0.00080808. The pair 20 + 87 changed from a correct
10 to an incorrect 29, while 62 + 38 was wrong at both endpoints.
Consequently a decreasing training loss cannot guarantee monotonicity
of this discrete spectral test on the recorded trajectories.

For seed 839559434, the anchor at (0, 0) recovered precisely the
[three errors](#which-seed-missed-the-deadline) found by the independent
integer logit check. The 27,550 count is also visible directly. The
three errors each touch 9,216 rectangles. The two in column 36 share
96 rectangles. Each other pair shares one. No rectangle contains all
three errors, and the two-error offsets never cancel. The common-column
offsets differ, and neither diagonal pair sums to zero. Hence the count
is 3 × 9,216 − 96 − 1 − 1.

Can we deduce the three **from the count alone**? For this split the
minimum graph degree is 36 and the squared correlation sum is 928,272.
The [15-erasure test](split_robustness.md) therefore applies. With
perfect training accuracy the [fourth moment argument](winner_rectangles.md#what-does-the-fourth-moment-alone-say-about-the-number-of-errors)
gives the total number of errors as ⌈27,550 / 9,216⌉ = 3. No anchor
positions or held-out labels enter that inference.

The last four columns report the minimum degree, squared correlation
sum and lower and upper bounds on the number of mistakes. The bounds
use the mask, training error count and the number of violated rectangles.
Empty bounds mean the test is inconclusive. On seed 421 the bounds
first applied at epoch 876 and gave an exact count from 893 through
1,205 inclusive. On the [65 saved states of seed 839559434](#did-a-better-additive-profile-correct-the-last-error)
they applied 55 times. Of those, 54 gave the exact count. At 5,000
the range was 13–15 and there were 13 errors. All returned intervals
in both runs contained the subsequent labeled count. On a separate
mask of minimum degree 16, the test suite constructs two prediction
tables with perfect training accuracy, the same 124,416 violations
and respectively 16 and 81 errors. This shows why a cutoff is needed.

Use the preceding replay to save the seed-421 weights. For the count of
newly wrong pairs, read the error files in epoch order and record when
each pair last appeared.

```sh
directory=runs/addition-unit-rate-first-solution-100000
target/release/capri-nano additive-spectrum directory="$directory" quantity=rectangles \
  seeds="$(seq -s, 0 255)" epochs=terminal > "$directory/rectangles-first-256.csv"
target/release/capri-nano additive-spectrum directory="$directory" quantity=rectangles \
  seeds=421 epochs="$(seq -s, 0 1205)" details=true > "$directory/rectangles-421-history.csv"
target/release/capri-nano verify-solutions directory="$directory" learning_rate=1 \
  seeds=41 replay=true snapshot_epochs=10000,12000,19239
target/release/capri-nano additive-spectrum directory="$directory" quantity=rectangles \
  seeds=41 epochs=10000,12000,19239,19240 details=true
target/release/capri-nano additive-spectrum directory="$directory" quantity=rectangles \
  seeds=839559434 epochs=terminal details=true
awk -F, 'FNR==1 {epoch=767+files++; next}
  {pair=$1 "," $2
   if (epoch>767 && previous[pair]!=epoch-1) {changes++; affected[pair]++; last=epoch}
   previous[pair]=epoch}
  END {print changes,length(affected),last}' "$directory"/seed-421/rectangle-errors-{767..1205}.csv
cargo test --release --locked additive_spectrum::rectangles
```

#### Can we certify the table without checking held-out answers?

Use the network's predictions for every input, with the answer field
set to zero. Convert them to integer masses summing to 2³⁶ per row.
Check without labels that any class with more than half the mass has
the unique highest logit. The [completion bound](probability_completion.md)
uses the training answers and a nuclear norm bound obtained from the
unlabeled predictions. Addition makes each character of the correct
class a product of two unit phases. This lets the proof use a norm
that is unchanged by aligning the two operands.

| Seed 421 at rate 1 | Nuclear norm upper bound | Uniform wrong mass upper bound | Largest held-out wrong mass checked afterward |
| --- | ---: | ---: | ---: |
| First hit at epoch 1,205 | 118.70087 | 34.43773 | 0.5189832 |
| Epoch 100,000 | 97.22519 | 0.372082 | 0.0056468 |

At the first hit the largest logit suffices, while a majority of the
probability can still belong to the rivals combined. At epoch 100,000
the integer upper bound is **25,569,276,550 / 68,719,476,736 < 1/2**.
It certifies strict classification for the evaluated binary64 logits.
The held-out answers enter a separate check after the decision. The
certificate covers this checkpoint. A proof that the exact-real GD
trajectory reaches such a state for every seed remains open.

Lean proves [the uniform implication](../../src/Transformer/Rotate90/CapriNanoVersionTwo/ProbabilityCompletion.lean)
from a real factorization with bounded cost, a mask inequality and
observed partner means. A three-token example in the same file checks
the hypotheses with every diagonal pair missing. The
[factor formulation](probability_completion.md#factor-formulation)
connects this theorem to the separate integer computation.

Use the continuation command under [the loss floor](#when-must-more-than-one-frequency-contribute)
to produce the checkpoints. The two commands below use ordinary and
overflow-checked arithmetic for the same test.

```sh
directory=runs/addition-unit-rate-gradient-100000
cargo build --release --locked
target/release/capri-nano additive-spectrum quantity=completion directory="$directory" \
  seeds=421 epochs=terminal,first,467,0 details=true > "$directory/verified-completion-421.csv"
CARGO_PROFILE_RELEASE_OVERFLOW_CHECKS=true CARGO_TARGET_DIR=target/checked cargo build --release --locked
target/checked/release/capri-nano additive-spectrum quantity=completion directory="$directory" \
  seeds=421 epochs=terminal,first,467,0 > "$directory/independent-completion.csv"
cmp "$directory/verified-completion-421.csv" "$directory/independent-completion.csv"
cargo test --release --locked additive_spectrum::completion
```

#### Do training and inference give identical distributions?

[KL0](../capri_milli_v7/README.md#kl0-and-reproducible-training) compares
the supervised trainer and inference at the same weights. For Nano v2,
inference receives the operands with the answer removed and each row
shifted one batch position. The check compares all 97 binary64 logits
and all 97 softmax probabilities, bit for bit. Training saves the correct
class probability before subtracting one for backpropagation, since
adding one back can lose bits. The other probabilities remain intact.

The standalone command runs the gradient and inference paths on the whole
table without an optimizer step. With no checkpoint it uses the original
initialization. It defaults to addition, width 32, depth four and a tied
classifier. Raw checkpoints hold weights only, so specify the matching
task, shape and classifier for any other experiment.

```sh
runner=target/release/capri-nano
"$runner" kl0 task=addition seed=421
"$runner" kl0 runs/addition-first-solution-100000/seed-421/addition-v2-sgd-full-421-6200.bin task=addition seed=421
directory=runs/addition-first-solution-100000/verified/seed-421
mkdir -p "$directory"
"$runner" compare --kl0 version=v2 task=addition width=32 depth=4 classifier=tied seed=421 \
  schedule=constant learning_rate=0.1 weight_decay=0 batch=full stop=solution \
  budget=100000 optimizer=sgd history=true directory="$directory" \
  > "$directory/scores.csv" 2> "$directory/training.log"
```

With `compare --kl0` (equivalently `kl0=true`), every training row
is checked before each optimizer step. A single different bit or a
nonfinite value stops the run before any change to the weights or
optimizer moments. The full gradient keeps its original fixed order of
nine 512-row chunks and the final 96. The held-out labels remain outside
the optimizer. Training and inference use the same kernels, so KL0
checks agreement. A separate scalar implementation checks the logits
independently.

Seed 421 passed KL0 on 4,704 × 6,200 = **29,164,800 training rows**
through its first solution. Both raw checkpoints, the scores and the
gradient and failure histories matched the unchecked run byte for byte.
The standalone audit passed on all 9,409 pairs at initialization and at
the first-solution checkpoints of seeds 421 and 8.

#### Checking the first hit

`verify-solutions` expects the 100,000-epoch addition configuration
above. Specify `learning_rate=1` for the unit-rate runs. The commands
below use the earlier rate 0.1, which remains the default.
It checks a consecutive sequence of finite failing scores with
correct modular labels, rejects an unfinished run, runs KL0 on the final
table and recomputes both splits with a [scalar model](src/model/scalar.rs).
Agreement requires the same number correct and an absolute difference
of at most 10⁻⁸ in each minimum margin. The score file rounds margins
to nine decimal places.

This checks the structure of the failure log and the actual terminal
weights. For a check of the intermediate states, `replay=true` also
restarts the original optimizer at the given seed. At every recorded
failure the scalar model must agree on both logits to within 10⁻⁸
and the answer must lose or tie. Replay also checks every pre-update
loss, Euclidean gradient norm and pair of raw group norm extremes
against the saved gradient records. The final 7,200 weights must match
the saved bytes exactly.

Adding `enclose_witnesses=true` to a replay runs the
[integer forward pass](real_steps.md) at each logged failure. Each of
the 7,200 coordinates can vary independently by up to 2⁻⁵² in absolute
value around the replayed weight. The verifier requires a strictly
positive lower bound on the rival logit minus the answer logit in every
box. It prints the smallest lower bound in units of 2⁻⁹⁶ and the epoch
where it was attained. The boxes are independent. They certify the
classification of the replayed states without propagating the real GD
update from one box to the next.

For a continued run (`stop=budget`), the first hit and final state can
differ. The verifier checks both checkpoints with the scalar model and
KL0, and replay compares their bytes. The output column `solved` refers
to the final state. The last column, `first_solution`, gives the first
strict hit or stays empty if the deadline expired. The optimizer and
its gradient kernels are shared across both runs. This checks the
binary64 computation on the same platform. It does not enclose the
exact-real trajectory.

#### When does a prediction change?

With `winner_history=true`, [replay](src/additive_spectrum/rectangles/history.rs)
also evaluates all 9,409 inputs at **every** state. It rejects ties
and nonfinite scores. The output `winner-history-<seed>.csv` in the
seed directory has one row for each maximal interval of constant
winning classes. Both endpoints are included. A change from one wrong
class to another ends an interval even if accuracy stays fixed.

`changed` counts cells that switched at the start of the interval
(zero at initialization). `minimum_lead` is the smallest winning
logit minus the runner-up over all inputs and epochs in that interval.
The winning class may be wrong. `closest_epoch` gives its first
attainment. For fewer than 97 mistakes, `sparse_errors` lists every
wrong pair as `left+right=prediction`. The replay checks the rectangle
certificate at every change and compares the earliest perfect table
with the recorded first hit. This is a binary64 test of every winner.
The more expensive interval check still covers one witness per
pre-solution state.

On seed 137 the 496 states through the first solution formed 431
intervals. From 482 through 494 the only error was 29 + 50, predicted
as 23. The rival still led by 0.00045534 at epoch 494. At 495 the
answer 79 won and all 9,409 predictions were correct.

```sh
directory=runs/addition-unit-rate-first-solution-100000
for seed in 137 839559434; do
  target/release/capri-nano verify-solutions directory="$directory" seeds="$seed" \
    learning_rate=1 replay=true winner_history=true
done
```

#### Replay examples

```sh
directory=runs/addition-first-solution-100000
target/release/capri-nano verify-solutions directory="$directory" seeds=0,1,2,8,421
target/release/capri-nano verify-solutions directory="$directory" seeds=421 replay=true
# Omit seeds to require every seed directory to be complete.
target/release/capri-nano verify-solutions directory="$directory" > "$directory/audit.csv"
```

#### Which seeds should stress the two claims?

The first claim concerns a perfect table before the deadline. The second
concerns the limit of the full training gradient if we keep updating
forever. The following two scans choose seeds before looking at any train
or held-out scores. They leave the initialization and update rule intact.

| Command | Domain | Selection |
| --- | --- | --- |
| `rare-splits` | Seeds 0 through 1,048,575 | The 16 splits with the smallest sum of training counts for a held-out pair's left operand, right operand and answer in their respective roles. Seed 269221 has counts 23, 33, 37 for (11, 92, 6). |
| `initial-radius` | All 4,294,967,296 seeds | The smallest sum of the first embedding row's 16 radial numerators is 27,951,410 at seed 1084097949. |

For the second scan, each pair of Box–Muller coordinates uses
`u = numerator / 2²⁴` from the first word, followed by the angle from the
second. The sum of squares of the pair in exact arithmetic is
`−log(1−u)/16`, since the variance is 1/32 and the squared sine and cosine
sum to one. All 16 numerators are nonnegative, so the integer scan can
skip the remaining words once a prefix reaches the best sum so far.
By convexity of `−log(1−u)`, the first row's squared norm is at least

```text
−log(1 − mean(u)) ≥ −log(1 − 27951410 / 268435456) > 0.33159².
```

This checks one property of every initialization. It rules out an
initially zero tied table. The bound applies to the first row at epoch
zero only. The minimizing seed for the integer sum need not minimize
the actual norm.

```sh
directory=runs/addition-first-solution-100000
mkdir -p "$directory"
target/release/capri-nano rare-splits from=0 to=1048575 count=16 > "$directory/selection.csv"
target/release/capri-nano initial-radius > "$directory/initial-radius.csv"
```

#### Does any seeded split omit a token in a given role?

For each split we count the occurrences of every residue as left operand,
right operand and answer. The question is whether any residue is absent or
very rare in any of those roles. The [checked GPU kernel](src/coverage/device.rs)
recovers training membership without storing 9,409 triples per seed.

The last 4,703 swaps of the shuffle only permute the first 4,704 rows.
Mark those positions with ones and the others with zeros. Reverse the
preceding 4,705 swaps, starting at position 4,704 and ending at 9,408.
Before a position is processed its bit is zero, because all earlier
reversed swaps involved smaller indices. Transferring the selected bit
into that position and clearing its source implements the swap, including
a self-swap. The final ones mark the original training pairs.

We can read generator words in reverse if all 4,705 draws used one word
each. The rejection threshold for any draw is below 9,409. If any of
these candidate words is smaller than 9,409 the program recomputes the
entire split on the CPU with the rejection loop. This conservative check
also catches the first rejection, before the word positions can differ.

A row of 97 bits gives the left count. Adding rows in seven binary planes
counts each right operand. For answers, rotate the previous counts one
place before adding each row, so counter `b` on row `a` represents the
residue `a+b`. Every residue occurs 97 times in each role across the
full table. Thus the smallest held-out count is 97 minus the largest
training count for that role.

The program checks the six extrema against the original CPU shuffle for
643 test seeds, the first seed of each launch and every reported witness.
`count` selects the lowest per-seed counts per split and role, breaking
ties by seed. The last column counts all seeds at that frequency even if
only some witnesses fit in the output.

| Seed range | Lowest training left / right / answer | Lowest held-out left / right / answer |
| --- | --- | --- |
| 0 to 1,048,575 | 21 / 22 / 21 | 21 / 21 / 22 |
| 0 to 4,294,967,295 | 16 / 16 / 15 | 16 / 16 / 16 |

Across all 32-bit seeds each operand occurs 16 to 81 times in training
in each role. Six seeds attain 16 on the left and two on the right.
Training answer counts range from 15 to 81. Only seed 3,377,250,565
attains 15, for answer 50. The held-out minima occur on two, one and
two seeds respectively. The frequency scan and the scan with graph
checks returned byte-identical tables of 384 distinct witnesses, 64 per
split and role. Neither scan needed a rejection fallback. These counts
describe which examples GD sees. They give no deadline for learning them.

#### Can the observed pairs determine every additive character?

View a training pair as an edge between a left and a right token.
The [additive kernel theorem](../../src/Transformer/Grokking/FlatSpectrum/ConnectedRecovery.lean)
relates unique minimum-nuclear-norm recovery of each character to two
tests on this graph. Is it connected? Can we choose 97 training pairs
that use each left and each right token exactly once?

The kernel checks that every row shares a column with row zero. This
joins all left tokens. A perfect matching then joins all right tokens
too. To find one, give each row its first unused neighboring column.
Keep up to eight unmatched rows. Replay the same greedy edges once.
When an unmatched row can take the column of a matched row that has
another, unused neighbor, give it that column and move the matched row
to its unused neighbor. Each change uses a distinct original edge and
a distinct unused column, so it adds one match without losing any.

If either test is inconclusive, or a draw could need rejection, the
[host](src/coverage/graph.rs) regenerates the split, checks reachability
and uses a full augmenting path search. It stops on any counterexample.
The host also checks the device's greedy deficit and flags on the 643
validation seeds and at every launch boundary. A unit test compares
matching against all 24 permutations for each of the 65,536 binary
4-by-4 patterns.

| Seed range | Connected with a perfect matching | Greedy alone | Reassigned | Full search needed | Largest greedy deficit |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 to 1,048,575 | 1,048,576 | 302,973 | 745,603 | 0 | 4 |
| 0 to 4,294,967,295 | 4,294,967,296 | 1,239,859,520 | 3,055,107,776 | 0 | 5 |

This is exhaustive computational evidence for the graph hypotheses.
The Lean theorem applies to each qualifying pattern. Its proof does
not check the GPU computation. The [Fourier analysis](additive_spectrum.md)
separates this recovery problem from the training dynamics of GD.

```sh
directory=runs/addition-first-solution-100000/coverage
mkdir -p "$directory"
cargo build --release --locked
cargo test --release --locked coverage
target/release/capri-nano split-coverage from=0 to=1048575 count=3 \
  > "$directory/graph-final-pilot.csv" 2> "$directory/graph-final-pilot.log"
target/release/capri-nano split-coverage from=0 to=4294967295 count=64 \
  > "$directory/all-graphs.csv" 2> "$directory/all-graphs.log"
```

#### What if 15 training pairs were erased?

The [rectangle bound](split_robustness.md) gives a sufficient test for
connectivity and a perfect matching after **any** 15 edge deletions.
In addition to the degree bound, it needs the off-diagonal squared
Gram norm of the sign mask to be at most 1,210,000. The complete scan
gave **1,028,368** at most. Together with the degree scan, this gives
unique recovery of each additive character by minimum nuclear norm after
any 15 erasures for every seeded split. An isolated token is possible
after 16 deletions, so the uniform erasure count is sharp. GD always
trains on the original split.

| Seed range | Largest off-diagonal squared norm | Seed attaining it | CPU comparisons |
| --- | ---: | ---: | --- |
| 0 to 8,191 | 972,224 | 1,423 | Every seed |
| 4,294,959,104 to 4,294,967,295 | 981,072 | 4,294,960,410 | Every seed |
| 0 to 1,048,575 | 1,005,712 | 1,033,136 | Validation set, launch boundaries and extrema |
| 0 to 4,294,967,295 | 1,028,368 | 204,110,947 | Validation set, launch boundaries and 64 extrema |

```sh
directory=runs/addition-first-solution-100000/coverage
mkdir -p "$directory"
cargo build --release --locked
cargo test --release --locked coverage
target/release/capri-nano split-correlation from=0 to=8191 count=4 verify_all=true
target/release/capri-nano split-correlation from=4294959104 to=4294967295 count=4 verify_all=true
target/release/capri-nano split-correlation from=0 to=1048575 count=8
target/release/capri-nano split-correlation from=0 to=4294967295 count=64 \
  > "$directory/all-correlations.csv" 2> "$directory/all-correlations.log"
```

#### How small can any of the 225 groups start?

The CUDA command below checks the 97 raw embedding rows and 128 raw
projection columns for **every** 32-bit seed. These are 225 × 2³² =
966,367,641,600 groups. The calculation uses integer arithmetic until
the final conversion to a norm, with no logarithms in the search.

For one group, let `P` be the product of its 16 factors `1−u`. The raw
squared norm is `−log(P)/16` in exact arithmetic. Starting at `B = 2³¹`,
the kernel updates

```text
B ← B − floor(B × numerator / 2²⁴) = ceil(B × (1 − u)).
```

Rounding up at each factor preserves `P ≤ B / 2³¹` by induction. Each
factor is in (0,1], so the total rounding slack is below 16/2³¹.
A prefix below the cutoff cannot yield a larger product later. If all
seeds in a range fall below the cutoff, the program repeats that range
without pruning. The maximum uses the smallest seed to break ties.
The CPU checks small complete ranges at both ends of the seed space,
a launch boundary and every winning seed with the training generator.

| Group type | Largest final B | Zero-based group in storage | Seed | Exact-real initial norm exceeds |
| --- | ---: | ---: | ---: | ---: |
| Embedding rows | 517,767,874 | 3 | 1909105261 | 0.2981741 |
| Projection columns | 693,395,747 | 146 | 3243721017 | 0.2658066 |

The lower bounds are `sqrt(−log(B / 2³¹) / 16)` rounded down. This is a
finite exhaustive computation for initialization only. It makes no
claim about later weights. The checked Kernite 0.11.0 kernel reproduced
all 225 integer maxima and seeds of the initial scan.

```sh
directory=runs/addition-first-solution-100000
mkdir -p "$directory"
target/release/capri-nano initial-groups > "$directory/initial-groups.csv"
```

#### What do these bounds prove about training?

[The convergence analysis](convergence.md) separates first solution from
stationarity. For any seed the raw parameter norm grows at most as
O(t¹ᐟ⁴). The norm of the average gradient therefore tends to zero.
The individual gradients could still cancel in this average. We derive
two sufficient conditions for their norms to tend to zero and show why
bounded group norms alone cannot give uniform progress in a bounded
number of steps. The obstruction holds for every split of size 4,704
and every constant rate at least 0.1. It concerns arbitrary weights
within those norm bounds. It does not identify a failing seed.

The [Lean proof](../../src/Transformer/Rotate90/CapriNanoVersionTwo/VariableBlocks.lean)
establishes the variable-block implication for an arbitrary sequence and
the extra error cost that suffices for a first solution by a deadline.
It also gives a test excluding a constant error cost. Seed 421 at rate
one fails that test for a proof starting at epoch zero, even though the
network solves the table. The condition on continued descent and the
relation between errors and gradient cost remain open for the original
seeds.

The [normalized limit theorem](normalized_limit.md) gives a necessary
condition if the effective parameters converge. For each group the
limiting effective derivative must vanish in the interior or be a
nonpositive multiple of the unit direction on the boundary. This rules
out convergence to the particular bad boundary point constructed from
seed 839559434. It leaves open convergence of the effective parameters.

The [angular stationarity argument](angular_stationarity.md) allows
many accumulation points. With any sufficiently small constant rate
the training loss gap to its limit is $O(t^{-1/2})$, and the gradient
multiplied group by group by the corresponding radius is $O(t^{-1/8})$.
Consequently even a subsequence cannot approach that bad boundary
point. The argument also works under sufficient decrease on a tail of
blocks of bounded length. It uses analytic curve selection. The
[window theorem](solution_set.md#4-can-time-averages-settle-the-original-predictions)
in Lean allows different favorable times for each comparison if the
gradient vanishes. Neither argument shows that the original seeds
reach only components with correct answers.

From the repository root, check the statements and their dependencies with

```sh
export LAKE_ARTIFACT_CACHE=false
lake build Transformer.Rotate90.CapriNanoVersionTwo.CosineForces
lake build Transformer.Rotate90.CapriNanoVersionTwo.EndpointMoment
lake build Transformer.Rotate90.CapriNanoVersionTwo.GradientVariation
lake build Transformer.Rotate90.CapriNanoVersionTwo.PairedChords
lake build Transformer.Rotate90.CapriNanoVersionTwo.ProbabilityCompletion
lake build Transformer.Rotate90.CapriNanoVersionTwo.ProfileCapacity
lake build Transformer.Rotate90.CapriNanoVersionTwo.ProfileDescent
lake build Transformer.Rotate90.CapriNanoVersionTwo.RivalOffsets
lake build Transformer.Rotate90.CapriNanoVersionTwo.SegmentCurvature
lake build Transformer.Rotate90.CapriNanoVersionTwo.VariableBlocks
lake build Transformer.Rotate90.CapriNanoVersionTwo.WindowDeadline
lake env lean scripts/Axioms.lean
```

### Gradient Lipschitz constant on the recorded states

The training loss rose on **619 of 6,200 updates** before gradient descent
solved the addition table. How large did the gradient changes get?
We replayed the run above, including the initial state and the gradient
at the solution. The weights at epochs 467 and 6,200 matched the saved
checkpoints byte for byte. Write `F` for mean training cross-entropy,
`g = ∇F` and `η = 0.1`. All norms below are Euclidean in the 7,200 raw
parameters. At each step `θₜ₊₁ = θₜ − ηgₜ`.

| Measurement | Largest value | Epochs |
| --- | ---: | --- |
| ‖gᵢ − gⱼ‖ / ‖θᵢ − θⱼ‖ over adjacent states | 25.55735331 | 97 and 98 |
| Same ratio over all nonadjacent states | 22.00377785 | 1,254 and 1,257 |
| Estimated Hessian operator norm at 300 sampled states | 36.736591 | 100 |

The maximum ratio over all 19,223,100 pairs gives the Lipschitz constant
on the **finite set** of 6,201 states, up to binary64 error. To exclude
pairs that cannot raise the maximum, we bound their numerator by the sum
of the two gradient norms and their denominator below by the distance
in a subset of coordinates. The threshold `2/η = 20` was exceeded on
655 adjacent pairs. A uniform smoothness bound below 20 would imply
descent at every step by the descent lemma.

Other directions can be sharper. At every 25th epoch we estimated both
ends of the Hessian spectrum with 24 Lanczos iterations, using
`(g(θ + hv) − g(θ − hv)) / (2h)` for a unit vector `v` and `h = 10⁻⁵`.
We repeated selected epochs and filled in epochs 75–125 with 48 iterations,
another starting vector and `h = 10⁻⁶`. The two estimates at epoch 100
were 36.73659137 and 36.73659130. At epoch 6,200 the refined estimate
was 8.379576. These samples give no upper bound between states or over
the whole parameter space.

### A multistep Lyapunov candidate

Can an energy decrease over a fixed number of updates even when a single
update raises the loss? For the raw loss the shortest such horizon was
174. Over 173 updates there was still one increase, from epoch 1,088
to 1,261.

Consider `E = F − cη‖g‖²`. A quadratic loss suggests `c = 1/4`.
Its gradient varies linearly on a step, so the trapezoid rule gives
`Fₜ − Fₜ₊₁ = η⟨gₜ + gₜ₊₁, gₜ⟩/2`. Subtracting
`η(‖gₜ‖² − ‖gₜ₊₁‖²)/4` leaves exactly `η‖gₜ + gₜ₊₁‖²/4`.
For Nano v2 the loss is nonlinear. We tested this correction on every
overlapping window of the same trajectory.

| Horizon k | Windows | Failures of Fₜ > Fₜ₊ₖ | Failures of Eₜ > Eₜ₊ₖ at c = 1/4 |
| ---: | ---: | ---: | ---: |
| 1 | 6,200 | 619 | 520 |
| 16 | 6,185 | 449 | 1 |
| 17 | 6,184 | 435 | 0 |
| 174 | 6,027 | 0 | 0 |

Each window requires `Fₜ − Fₜ₊ₖ > cη(‖gₜ‖² − ‖gₜ₊ₖ‖²)`. Intersecting these
linear constraints gave an empty interval for every horizon below 17.
At 16 the lower and upper limits were 0.25020281 and 0.25013315.
At 17 the feasible interval was approximately (0.24862883, 0.25997251).

With `c = 1/4`, define `Vₜ = (Eₜ + … + Eₜ₊₁₆) / 17`. Then
`Vₜ − Vₜ₊₁ = (Eₜ − Eₜ₊₁₇) / 17`. The smallest observed drop in the
numerator was 0.00016837187. The smallest ratio
`(Eₜ − Eₜ₊₁₇) / (η ∑ⱼ₌₀¹⁶ ‖gₜ₊ⱼ‖²)` was 0.00029024824 at epoch 2,693.

The bounded gradient and nonnegative loss give a lower bound on E.
If the ratio inequality with a fixed positive constant held indefinitely,
summing it on disjoint 17-step blocks would give `∑ₜ ‖gₜ‖² < ∞` and
`‖gₜ‖ → 0`. This is a conditional implication. The numerical check covers
only seed 421 through the first perfect table.

To reproduce the measurements, first generate the solution checkpoints
above. The replay writes a 714,404,808-byte trace under `runs/`.

```sh
cargo build --release --locked
directory=runs/addition-gradient-smoothness-seed-421
mkdir -p "$directory"
target/release/capri-nano smoothness action=replay > "$directory/steps.csv"
target/release/capri-nano smoothness action=secants > "$directory/secants.log"
target/release/capri-nano smoothness action=lyapunov > "$directory/lyapunov.csv"
target/release/capri-nano smoothness action=spectrum > "$directory/spectrum.csv"
epochs="0,$(seq -s, 75 125),1250,1255,1261,2450,3486,3500,3750,6200"
target/release/capri-nano smoothness action=spectrum iterations=48 radius=0.000001 \
  start_seed=8867 at="$epochs" > "$directory/refinement.csv"
cargo test --release --locked -- --include-ignored smoothness
```

### Bounded derivatives for projection columns

What happens to a gradient when a raw projection column shrinks to zero?
In [Nano v2](src/model/version_two.rs) every projection column now uses
`u = w / r`, where `r = √(sum(w²) + ε)` and ε = 10⁻⁵. The sum is over
the outgoing weights of one input channel. RMSNorm still uses a mean
of squares, and the optimizer keeps its own ε = 10⁻⁸.

Differentiating the quotient gives `J = (I − u uᵀ) / r`. A perpendicular
perturbation is scaled by `1/r` and a parallel one by
`(1 − ‖u‖²)/r = ε/r³`. Both factors are at most `1/√ε ≈ 316.23`.
At zero, `J = I/√ε`, so a zero column can receive a gradient.

This bounds the Euclidean operator norm of **one column normalization**.
For row RMSNorm the same calculation uses `r = √(mean(w²) + ε)` and
`J = (I − u uᵀ/width) / r`, giving the same bound. In real arithmetic
the effective columns and embedding rows lie in closed balls of radii
1 and √width. For fixed network dimensions, the mean cross-entropy is
a smooth function of these effective weights on their compact product.
Its gradient is therefore bounded there. Applying the bounded normalization
Jacobians gives a finite uniform bound on the raw loss gradient, including
its infinity norm. The measured peaks below are specific to the runs.

In fact the gradient is [globally Lipschitz](global_smoothness.md)
in the raw Euclidean parameter space. Lean proves this for the
[actual tied width-32 depth-four addition loss](global_smoothness.md#4-does-the-actual-tied-addition-objective-qualify).
One set of constants works simultaneously for all raw weights and
all lists of 4,704 pairs, hence for every seeded split.
The proof represents all translated objectives with one additional
bounded scalar per group, the reciprocal radius. It gives a finite
bound with no assumption on the raw weights.

### How large is the global constant?

For every seeded addition split, the [quantitative bounds](global_bounds.md)
on the least constants in the raw Euclidean norm are

| Map | Lower bound | Upper bound |
| --- | ---: | ---: |
| Mean training loss | $3.3\cdot10^{13}$ | $1.84\cdot10^{14}$ |
| Full training gradient | $2\cdot10^{27}$ | $10^{28}$ |

Both inequalities are strict. A [short chord on an actual update](#how-much-does-the-gradient-turn-inside-a-step)
forced a constant above 65.593 on one step. The global lower bound uses
constructed weights where a change of norm $10^{-15}$ in the first
matrix passes through four branches near zero. Lean verifies the
inequalities relating three losses to any proposed constants. Rust
encloses those losses for all eight combinations of operand and target
types and checks the arithmetic of the analytic upper bound. Run from
this directory with

```sh
cargo test --release --locked --offline global_smoothness -- --nocapture --test-threads=1
```

### What happens to the gradient at a fixed rate?

For the actual unit GD trajectory, [Lean checks a stronger
coordinate estimate](gradient_average.md). The gradient of any
coordinate times the radius of its group stays bounded. Consequently
the full gradient tends to zero **if and only if** successive gradient
differences tend to zero. This excludes every nonzero gradient limit.
It leaves open the possibility of persistent oscillation.

We used seed 421 for addition modulo 97, width 32, four residual blocks
and a tied table. Each update uses the mean gradient over all 4,704
training pairs, so one update is one epoch. Both optimizers use constant
learning rate 0.1, β₁ = 0.9, β₂ = 0.98 and decoupled weight decay 0.0001.

| Optimizer | First full solution before ε | First full solution with ε | Minimum held-out margin with ε | Peak ‖∇L‖∞ with ε |
| --- | ---: | ---: | ---: | ---: |
| AdamW | 377 | 366 | 0.005572052 | 0.524252487514 |
| AdamW with AMSGrad | 1,007 | 1,078 | 0.001716658 | 0.524252487514 |

Both peaks occurred on the first update. We checked every coordinate
of the mean loss gradient before adaptive scaling at every update through
the first full solution. The scalar readout verified all 9,409 sums from
each solution checkpoint. Repeating the two runs reproduced the weights,
scores and logs byte for byte.

```sh
cargo build --release --locked
for optimizer in adamw amsgrad
do
  directory="runs/addition-column-epsilon-${optimizer}-full-batch-residual-seed-421"
  mkdir -p "$directory"
  target/release/capri-nano compare version=v2 task=addition width=32 depth=4 classifier=tied seed=421 \
    schedule=constant learning_rate=0.1 weight_decay=0.0001 batch=full stop=solution \
    optimizer="$optimizer" directory="$directory" > "$directory/scores.csv" 2> "$directory/training.log"
done
cargo test --release --locked -- --include-ignored column_epsilon each_block_adds cross_entropy_gradient normalized_columns
```

The archived ablation without residual connections used the same column
ε and write factor. AdamW solved the table at epoch 296 (minimum held-out
margin 0.004785021) and AMSGrad at epoch 463 (0.002368015). Both gradient
peaks were 0.454037624069 on update two. Commit `4646c2f1f` contains the
commands and scalar checks for those checkpoints.

### Earlier runs with unit projection columns

The remaining Nano v2 results below used exact unit column normalization.
Use commit `582ee1849` for their training commands. The scalar tests
retain the earlier normalization for those saved checkpoints.

Does Nano still recover the table with [Milli v7](../capri_milli_v7)'s
projection directions and bounded SiLU? Both versions use 7,200 parameters,
the same seed-421 split, Gaussian draws before scaling, shuffled batches and
Fast AdamW schedule. This binary64 comparison continues to update 20,000.

| Version | Initial variance | Block | First perfect held-out / full table | Held-out correct at 20,000 |
| --- | --- | --- | --- | --- |
| v1 | 2/32 | Original ReLU | 467 / 467 | 4,656 / 4,656 |
| v2 | 1/32 | Normalized writes and bounded SiLU | 636 / 636 | 4,656 / 4,656 |

In these runs the tied table uses row RMSNorm for both
operands and the classifier. Add the numerator and the quarter-turned
denominator, then divide by √2. Each block projects the current sum with
unit Euclidean columns, applies `6 tanh(value / 6) sigmoid(value)`, and adds
the RMS-normalized result divided by √depth to the sum. The factor is 1/2
for four blocks and 1 for a single block. The sum goes directly to the
next projection or classifier. RMSNorm uses ε = 10⁻⁵ throughout.

At 467, v2 answered 4,630 held-out pairs correctly. At 636 it solved all
9,312 pairs, then missed one held-out pair at 650. This single seed was
selected for v1. The comparison changes several features together and
the Lean certificates below apply only to v1.

From this directory, run the following commands. The CSV includes minimum
correct-class margins and the [coherent fraction](#discovery-from-initialization)
on all nonzero pairs. Until the first perfect held-out score, each update
is checked on 64 held-out pairs, prioritizing recent errors. After that
first hit, a training error also rules out a perfect full table. Every
surviving candidate and every scheduled report gets a full evaluation.
Saved weights at the first hits, step 467
and the endpoint are raw little-endian binary64 values in initializer order.

```sh
cargo test --release --locked
cargo build --release --locked
mkdir -p runs/version-two-seed-421
target/release/capri-nano compare task=division seed=421 directory=runs/version-two-seed-421 > runs/version-two-seed-421/scores.csv
```

### Addition modulo 97

How soon does each version solve `(left + right) mod 97`? Both inputs range
from 0 to 96. The second embedding still turns by 90°. We shuffle all
97 × 97 = 9,409 ordered pairs with seed 421, train on the first 4,704 and
hold out the other 4,705. A pair and its reverse can fall in different
halves. Each epoch has nine batches of 512 and one of 96. We keep the
division run's initialization and optimizer settings for each version.

| Model | Held-out correct at 467 | First perfect held-out | First perfect full table |
| --- | ---: | ---: | ---: |
| v1 | 911 / 4,705 | 6,930 | 6,930 |
| v2 | 4,651 / 4,705 | 747 | 747 |

On this seed, v1 took 6,930 / 747 ≈ 9.28 times as many updates as v2
to the first perfect score. At 750, v2 missed one held-out pair.
At 20,000, v1 solved all 9,409 pairs and v2 solved 9,408, with its
one error on the held-out half. The
coherent fraction uses all 97 classes and aligns the centered logit for
class `(answer + offset) mod 97` at each offset. The separate scalar
test checks all 9,409 predictions from the saved v2 weights at 747.

```sh
cargo build --release --locked
mkdir -p runs/addition-seed-421
target/release/capri-nano compare task=addition seed=421 directory=runs/addition-seed-421 > runs/addition-seed-421/scores.csv
cargo test --release --locked addition_checkpoint_solves_every_pair_with_scalar_readout -- --include-ignored
```

### Four blocks without warmup

How soon does Nano v2 solve every sum if AdamW starts at 0.1? We keep the
width-32, depth-4 tied model, seed 421, batch order, weight decay 0.0001,
β₁ = 0.9, β₂ = 0.98 and ε = 10⁻⁸. Only the first nine learning rates change.

| Learning rate | First perfect held-out and full table | Correct at update 20,000 |
| --- | ---: | ---: |
| Linear warmup to 0.1 over ten updates | 747 | 9,408 / 9,409 |
| Constant 0.1 from the first update | 582 | 9,409 / 9,409 |

The first full solution came 165 updates earlier on this seed, after 58
epochs and two batches. At update 582 the smallest correct-class margin
was 1.134832 on training pairs and 0.201777 on held-out pairs. Two held-out
errors returned at update 600. The scalar test checks all 9,409 sums at
updates 582 and 20,000 directly from the saved weights.

```sh
cargo build --release --locked
directory=runs/addition-width-32-depth-4-rate-0.1-decay-0.0001-seed-421
mkdir -p "$directory"
target/release/capri-nano compare version=v2 task=addition width=32 depth=4 classifier=tied seed=421 \
  schedule=constant learning_rate=0.1 weight_decay=0.0001 directory="$directory" > "$directory/scores.csv"
cargo test --release --locked addition_without_warmup -- --ignored
```

### Full gradient on addition

Does one AdamW update per epoch reduce the number of updates to the first
perfect table? We keep the tied Nano v2 with width 32, four blocks, seed
421, constant learning rate 0.1 and weight decay 0.0001 from the run above.
In full-batch mode we process the training split in fixed order. We sum
the gradients of nine groups of 512 and one of 96 at the same weights,
divide by 4,704 and update both moments and the weights once. The 4,705
held-out pairs only enter evaluation.

| Batch | First perfect held-out and full table | Epochs completed | Training examples processed |
| --- | ---: | --- | ---: |
| Minibatch | 582 | 58 plus two batches | 58 × 4,704 + 2 × 512 = 273,856 |
| Full | 377 | 377 | 377 × 4,704 = 1,773,408 |

On this seed the full gradient saved 205 optimizer updates (35.2%) and
processed 6.48 times as many examples. The smallest correct-class margins
at update 377 were 3.878008 on training and 0.003831 on held-out pairs.
The run stopped at the first full solution. An independent scalar forward
pass checked every sum from the saved weights.

```sh
cargo build --release --locked
directory=runs/addition-full-batch-width-32-depth-4-rate-0.1-decay-0.0001-seed-421
mkdir -p "$directory"
target/release/capri-nano compare version=v2 task=addition width=32 depth=4 classifier=tied seed=421 \
  schedule=constant learning_rate=0.1 weight_decay=0.0001 batch=full stop=solution \
  directory="$directory" > "$directory/scores.csv"
cargo test --release --locked full_batch -- --include-ignored
```

#### AMSGrad with the full gradient

Does keeping the largest second moment help Nano v2 solve the last few
sums? We change only the denominator in the full-batch run above. Each
weight keeps its usual second moment and a running maximum of that moment,
taken before bias correction. The denominator is
`√(maximum / (1 − β₂ᵗ)) + ε` at update `t`. Decoupled weight decay stays
at 0.0001, with constant learning rate 0.1, β₁ = 0.9, β₂ = 0.98 and ε = 10⁻⁸.

| Optimizer | First perfect held-out and full table | Minimum held-out margin then |
| --- | ---: | ---: |
| AdamW | 377 | 0.003831434 |
| AdamW with AMSGrad | 1,007 | 0.000002475 |

On seed 421, AMSGrad took 1,007 / 377 ≈ 2.67 times as many updates.
Every report from 700 through 1,000 showed one held-out error. At 1,007
the scalar readout verified all 9,409 answers and the small positive
margin. Replaying both runs reproduced the saved weights and scores
byte for byte. Both runs stopped at the first solution.

```sh
cargo build --release --locked
directory=runs/addition-amsgrad-full-batch-width-32-depth-4-rate-0.1-decay-0.0001-seed-421
mkdir -p "$directory"
target/release/capri-nano compare version=v2 task=addition width=32 depth=4 classifier=tied seed=421 \
  schedule=constant learning_rate=0.1 weight_decay=0.0001 batch=full stop=solution optimizer=amsgrad \
  directory="$directory" > "$directory/scores.csv"
cargo test --release --locked amsgrad -- --include-ignored
```

#### Archived runs without residual connections

Can the model recover all 9,409 sums if each block replaces its input?
In commit `582ee1849` each of the four blocks could instead compute
`state = RMSNorm(bounded_silu(projection × state)) / 2`.
The factor 1/√4 stayed in place. Backpropagation also dropped the identity
path. We kept all 7,200 parameters, the tied table, seed 421, the full
gradient, constant learning rate 0.1 and weight decay 0.0001.

| Optimizer | First solution with residuals | First solution without residuals | Minimum held-out margin without residuals |
| --- | ---: | ---: | ---: |
| AdamW | 377 | 296 | 0.048712443 |
| AdamW with AMSGrad | 1,007 | 448 | 0.010174285 |

One update is one epoch. Removing the residual connections saved 81
updates (21.5%) with AdamW and 559 (55.5%) with AMSGrad on this seed.
Both runs stopped at the first perfect table. A separate scalar calculation
verified every prediction and the minimum margin at both checkpoints.

### One wider block on addition

Can a single wider block solve all 9,409 sums? We keep the seed-421 split,
batch order and bounded SiLU of Nano v2. Initial weight variance is
`1 / width`. Each table has `97 × width` weights and each block adds
`width²` more. The two operands always share an input table. The classifier
can reuse that table (`classifier=tied`, the historical default) or have
its own independently trained rows (`classifier=separate`). Both tables
use row RMSNorm. The separate classifier follows the projection weights in
the initialization stream and checkpoint, preserving all earlier draws.

| Width × depth | Classifier | Weights | AdamW | Training correct at 20,000 | Held-out correct at 20,000 | First perfect table |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| 32 × 4 | Tied | 7,200 | Fast | 4,704 | 4,704 | 747 |
| 128 × 1 | Tied | 28,800 | Fast | 4,704 | 4,675 | None through 20,000 |
| 256 × 1 | Tied | 90,368 | Constant | 4,704 | 800 | None through 20,000 |
| 256 × 1 | Separate | 115,200 | Constant | Stopped early | Stopped early | None through 14,750 |

The separate run stopped after the report at update 14,750. At that same
update both width-256 models solved all 4,704 training pairs. The tied
classifier solved 743 of 4,705 held-out pairs (15.79%) and the separate
classifier solved 126 (2.68%). Untying reduced copying at initialization
but hurt generalization in this comparison.

Both AdamW settings use β₁ = 0.9, β₂ = 0.98 and ε = 10⁻⁸. Fast warms up
linearly to 0.1 over 10 updates and stays there with weight decay 10⁻⁴.
At width 256 the learning rate is 0.001 from the first update through the
last. Weight decay is 0.01 on every parameter. This multiplies each weight
by `1 − 0.001 × 0.01 = 0.99999` before the adaptive gradient term.
The two width-256 runs isolate the choice of classifier on one seed.
The change from width 128 to 256 also changes the optimizer settings.

#### Which sums does the model predict?

At initialization the tied model copies the first operand on all 9,409
pairs. With the normalized input row denoted by `embedding(left)`, the
skip connection alone contributes `‖embedding(left)‖² / √2` to the logit
for the first operand. At width 256 this term is about 181. Untying the
classifier replaces the squared norm with a dot product between independent
rows. The new model copies the first operand on 104 pairs at initialization.

The separate classifier still misses every held-out pair at update 467.
Consider a prediction for a held-out pair `(left, right)`. Was the predicted
sum seen in training with this left operand and also with this right operand?
The correct sum cannot pass either check. Given one operand and the sum,
subtraction modulo 97 uniquely recovers the other operand, so the training
example would have to be the held-out pair itself.

| Classifier at width 256 | Update | Correct of 4,705 held out | Copies of first operand | Predicted sum seen with both operands separately |
| --- | ---: | ---: | ---: | ---: |
| Tied | 0 | 47 | 4,705 | 1,258 |
| Separate | 0 | 45 | 51 | 1,197 |
| Tied | 467 | 44 | 583 | 3,484 |
| Separate | 467 | 0 | 60 | 4,191 |
| Tied | 20,000 | 800 | 697 | 2,224 |

The [scalar test](src/model/version_two/tests.rs) computes these counts
from the initial weights and saved checkpoints. Gradient checks use the
first 512 and final 96 examples of the first shuffled epoch. The commands
below run to 20,000 by default. For the separate classifier only the
reports through 14,750 were used. Its saved weights are from update 467.

```sh
cargo build --release --locked
directory=runs/addition-width-128-depth-1-seed-421
mkdir -p "$directory"
target/release/capri-nano compare version=v2 task=addition width=128 depth=1 seed=421 \
  directory="$directory" > "$directory/scores.csv"
directory=runs/addition-width-256-depth-1-rate-0.001-decay-0.01-seed-421
mkdir -p "$directory"
target/release/capri-nano compare version=v2 task=addition width=256 depth=1 seed=421 classifier=tied \
  schedule=constant learning_rate=0.001 weight_decay=0.01 directory="$directory" > "$directory/scores.csv"
directory=runs/addition-separate-width-256-depth-1-rate-0.001-decay-0.01-seed-421
mkdir -p "$directory"
target/release/capri-nano compare version=v2 task=addition width=256 depth=1 seed=421 classifier=separate \
  schedule=constant learning_rate=0.001 weight_decay=0.01 directory="$directory" > "$directory/scores.csv"
cargo test --release --locked -- --include-ignored wide_addition_endpoint constant_rate_addition --nocapture
```

#### Lower weight decay on the tied classifier

Does reducing AdamW weight decay tenfold improve addition on unseen pairs?
We repeat the tied width-256, depth-1 run with seed 421 and a constant
learning rate of 0.001. The only change is weight decay on the input table
and the projection. At 0.001, the multiplier on each weight before the
adaptive term is `1 − 0.001 × 0.001 = 0.999999` per update.

Each epoch has ten updates. The counts below cover the same 4,705 held-out
pairs in both runs.

| Epoch | Updates | Decay 0.01 | Decay 0.001 |
| ---: | ---: | ---: | ---: |
| 500 | 5,000 | 153 | 211 |
| 1,000 | 10,000 | 654 | 530 |
| 1,500 | 15,000 | 744 | 584 |
| 1,900 | 19,000 | 796 | 614 |

The last report before the lower-decay run was stopped was at update
19,000. Both settings solved all 4,704 training pairs there. On this seed
the lower decay led at epoch 500 and trailed by 182 held-out pairs at
epoch 1,900. The command below has a budget of 20,000 updates.

```sh
cargo build --release --locked
directory=runs/addition-width-256-depth-1-rate-0.001-decay-0.001-seed-421
mkdir -p "$directory"
target/release/capri-nano compare version=v2 task=addition width=256 depth=1 seed=421 classifier=tied \
  schedule=constant learning_rate=0.001 weight_decay=0.001 directory="$directory" > "$directory/scores.csv"
cargo test --release --locked reduced_decay_addition -- --ignored --nocapture
```

## The certificate

`src/Transformer/Rotate90/CapriNano` proves sound a program on natural
numbers; `scripts/CapriNanoGrid` loads the data of `runs/cert` into it. Each
state is a module with the digits and radii of the weights, moments and roots.
For each update the kernel evaluates:

* the sampler's order and the slots of the batch;
* the forward and backward pass of each row of the batch, with a Euclidean
  error radius for each channel vector, and the digits and radius of each
  chunk's gradient;
* the AdamW update of each weight, and the radii of each table row and matrix;
* a wrong answer on one held-out row of the state before the update.

The last state's 4,656 held-out rows are all answered with a margin above the
radii. `Final` states

```lean
theorem Transformer.Grokking.FiniteRecovery.CapriNano.firstPerfect_fast_four :
    FirstPerfect Transformer.Grokking.FiniteRecovery.CapriNano.config 467
```

about the exact-real run: update 467 is the first perfect state. The search,
the binary64 runs and the generator are not part of the proof.

The build of 2026-11-30, under the earlier name `CapriMiniGrid`, checked all of
it: 467 update modules, 467 wrong rows and 24 held-out modules, with `#print axioms` giving `propext`,
`Classical.choice` and `Quot.sound`. With 22 jobs it took 2 h 36 min, 56 hours
of summed module time. The memory in use on the machine, sampled during the
build and partly due to another one, was 86 GB at most. Its object files take 83 GB.

## Full-table certificate

`Transformer.Grokking.FiniteRecovery.CapriNano.firstFullTable_fast_four`
states that update 467 is the first exact-real state that satisfies
`SolvesDivision`. All 9,312 pairs modulo 97 with nonzero denominator are
included, among them the zero numerators. The extension uses the original
reached state and held-out checks, and runs forward checks on the 4,656
training pairs. The kernel verifies every slot is covered by combining
the slots' bit masks. Each earlier state is
excluded by its existing wrong held-out row.

The local check reused the compiled `CapriMiniGrid.Run.Final` under its
original names. The new theorem's axiom audit reported `propext`,
`Classical.choice` and `Quot.sound`. The local evidence is in
`runs/evidence/full-table/`.

With `CapriNanoGrid.Run.Final` and its dependencies already built, generate
and build the extension from the repository root.

```sh
LAKE_ARTIFACT_CACHE=false lake env lean --run scripts/CapriNanoGridModules.lean 467 --full-table
LAKE_ARTIFACT_CACHE=false LEAN_NUM_THREADS=4 lake build CapriNanoGrid.Run.FullTable
```

## Multiplicative character readout

The additive phase matrix of division, `exp(2πi(a/b)/97)`, has orthogonal
columns. Its 96 singular values are all `√97`, so a minimum-nuclear-norm
completion from this training half cannot recover that matrix. On the nonzero
residues, each multiplicative character instead gives an outer product
`χ(a/b) = χ(a) conj(χ(b))`. The two statements concern encodings of the same
division task. See the [flat division kernel](../../src/Transformer/Grokking/FlatSpectrum/TablePart/DivFlat.lean#L64)
and [character code](../../src/Transformer/Grokking/FlatSpectrum/FeatureCodes/PoweredDivision.lean#L39).

The forward-only probe takes the Fourier transform of each saved state's 96
nonzero-class logits, in the order of discrete logs to base 5 modulo 97.
It keeps the mean of these logits and the original zero-class logit. On the
training rows with nonzero answers, it fits one complex amplitude per harmonic
against the known quotient phase. The squared fitted amplitude, counting both
members of a conjugate pair, ranks the modes at the selection checkpoint.
At every evaluated checkpoint the probe reconstructs logits from prefixes of
this fixed order, and reports the fraction of nonconstant Fourier energy
retained and explained by the fitted quotient phases on held-out nonzero rows.
The phase amplitudes are used only for ranking and measuring alignment. The
reconstruction uses each row's actual Fourier coefficients. The probe checks
that the complete bank reconstructs the original logits and their score.

| Update | Raw held-out correct | Raw minimum margin | Four-mode held-out correct | Four-mode minimum margin |
| ---: | ---: | ---: | ---: | ---: |
| 465 | 4655 / 4656 | −0.261259 | 4656 / 4656 | 0.012848 |
| 466 | 4654 / 4656 | −0.458848 | 4656 / 4656 | 0.088710 |
| 467 | 4656 / 4656 | 0.026270 | 4656 / 4656 | 0.150226 |

The four frequencies, `31, 29, 14, 34`, are the top four in the training-only
rankings at both 465 and 466. The full scan of states 0 through 467 found 465
to be the first perfect held-out state for this fixed bank. At 465 the
projection retains 98.12% of the nonconstant held-out energy on nonzero
answers, and the fitted rank-one quotient patterns explain 89.41% of that
retained energy. The ranking from 467 swaps 34 and 28. Its top five first
give a perfect held-out score at 466.

Scanning all prefixes of the ranking from 467 gives an earlier isolated
perfect score at update 430 with 18 modes and minimum margin 0.067661. The
raw model gets 4637 of 4656 at that update. When ranked on the training rows
at 430 itself, every prefix misses at least one held-out row. The 430 result
uses the later ranking and a search across prefixes. These projections
are binary64 measurements on saved model outputs. The Lean certificate
establishes the first-perfect result for the raw exact-real trajectory.

For prime sampling at a fixed nonzero denominator, the same 96 characters
diagonalize the quotient-frequency weights. The normalized sample Gram has
eigenvalues `96 p_X(q)`, where `p_X(q)` is the fraction of eligible primes at
most `X` with quotient `q`. The vendored Dirichlet GRH proof bounds the deviation
from one by `O(log² X / √X)`. This bounds the conditioning of any retained
character subspace via restriction of the Gram quadratic form. It also
controls the change in mean squared alignment error under prime weighting
for a frozen checkpoint, since the squared residual at fixed denominator is
a nonnegative function of the quotient. The probe measures the original
shuffled residue split. See the [Gram theorem](../../src/Transformer/Grokking/FiniteRecovery/PrimeDivision/CharacterGram.lean#L100).

Run the probe from this folder with the saved states in `runs/cert`.

```sh
cargo build --locked --release
./target/release/capri-nano harmonics select=467 steps=466,467 > runs/harmonics.csv
./target/release/capri-nano harmonics select=466 steps="$(seq -s, 0 467)" > runs/harmonics-trajectory-select-466.csv
./target/release/capri-nano harmonics select=467 steps="$(seq -s, 0 467)" > runs/harmonics-trajectory.csv
./target/release/capri-nano harmonics select=465 steps=464,465,466,467 > runs/harmonics-select-465.csv
./target/release/capri-nano harmonics select=430 steps=429,430,431,466,467 > runs/harmonics-select-430.csv
```

## How the trained model combines the operands

Before the blocks, CAPRI Nano adds the numerator embedding and the rotated
denominator embedding. A linear readout of that sum gives one score term
per operand. RMS normalization at this site multiplies all class scores
by a common positive factor. Lean proves that strictly correct division
on the unit table is impossible with such additive scores. For distinct
answers `q` and `r`, the quotient diagonals `a=q b` and `a=r b` each
visit every numerator and denominator once. Summing the two classes'
score gaps over those diagonals would give opposite signs to the same
sum. See [the additive score obstruction](../../scripts/CapriNanoGrid/Mechanism.lean).

The probe applies the final tied readout to the normalized residual at
each block boundary. For each of the four frequencies from update 465,
it Fourier-transforms the nonzero class logits and fits one complex
amplitude on the training half. The fitted pattern for a mode is
`α conj(χ(a/b)) = α conj(χ(a)) χ(b)`, a product of a numerator phase and
a denominator phase. At update 467 these patterns explain the following
fractions of the four modes' held-out energy.

| Residual site | Input | After block 1 | After block 2 | After block 3 | After block 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Explained energy | 0.03% | 1.00% | 7.59% | 52.05% | 89.60% |

In the scan of all 468 saved states, the final residual first crossed 50%
explained energy at 281. With the readout directions fixed to update 467,
it crossed at 286. The complex amplitudes are fitted separately on the
training rows at each state in both cases. The raw classifier first passed
50% nonzero held-out accuracy at 328. At 281 the raw classifier had 880
correct training answers out of 4,656. The phase signal builds up in the
residual stream before training or held-out accuracy saturates.

To intervene on a block, the probe replaces `ReLU(y)` by its odd part
`y/2`. The change removes the even term `|y|/2` and retains the branch's
normalization, matrix, and residual path. In a separate intervention,
the probe subtracts the four modes from the final logits and keeps the
zero-class logit and the mean over nonzero classes.

| Update-467 forward pass | Nonzero held-out answers correct out of 4,608 |
| --- | ---: |
| Original | 4,608 |
| Keep only the four modes, with the mean and zero-class logit | 4,608 |
| Remove the four modes from the logits | 1 |
| Remove the even term in block 1 | 2,048 |
| Remove the even term in block 2 | 2,185 |
| Remove the even term in block 3 | 3,572 |
| Remove the even term in block 4 | 4,457 |
| Remove the even term in all four blocks | 57 |

The checkpoint interventions link the even terms in the nonlinear
branches to the quotient-phase signal and link that signal to the output
decisions. To probe training, we also measured the phase power for each
saved update from 240→241 through 300→301 with the readout directions fixed
at 467. Phase power is twice the sum of the squared fitted complex
amplitudes. It increased on all 61 updates, from 0.581 to 19.097.
Applying only the AdamW decay of each update produced negligible change.
Restoring one parameter group to its previous value while keeping the
other groups at their updated values reduced the measured growth most
for block 4 and the tied embedding, by 6.32 and 5.92 summed over the
61 comparisons, respectively.

The additive obstruction is exact. Stage measurements and interventions
use binary64 on the single certified seed. These measurements locate
amplification of the quotient signal along the realized updates. The
conditions under which AdamW discovers that signal from initialization
remain open.

Run the probe from this folder with the saved states in `runs/cert`.

```sh
./target/release/capri-nano mechanism > runs/mechanism.csv
./target/release/capri-nano mechanism controls=false steps="$(seq -s, 0 467)" > runs/mechanism-trajectory.csv
./target/release/capri-nano mechanism controls=false updates=true steps="$(seq -s, 240 300)" > runs/mechanism-updates.csv
```

Check the additive score theorem from the repository root.

```sh
LAKE_ARTIFACT_CACHE=false lake env lean scripts/CapriNanoGrid/Mechanism.lean
```

## Discovery from initialization

The discovery score uses every multiplicative frequency. For nonzero
operands and classes, center the logits over the 96 classes and reindex
them by the relative class `d = c / (a/b)`. Write the resulting table as
`Z(a,b,d)` and average it over the 9,216 operand pairs to get `m(d)`.
The aligned component has energy `C = Σ_d m(d)²`. Its residual has energy
`R = mean_(a,b) Σ_d (Z(a,b,d) − m(d))²`. Lean proves the energy split.
This is the coherent multiplicative spectrum with the constant mode
removed. The discovery predicate is `0 < C` and `R ≤ C`. Its definition
uses the arithmetic of the task and fixes the threshold before any
checkpoint is selected.

On the seed-421 saved states, the binary64 fraction `C/(C+R)` starts at
`8.99e-6`, reaches 48.28% at 284, and first reaches half at 285 with
50.74%. It reaches 88.28% at 467. The odds `C/R` fall on 90 updates
before the first crossing. Extrapolating the geometric growth measured
from 240 to 260 predicts the integer update 276. With the weights
linearized at initialization, applying the actual cumulative parameter
displacement to update 285 gives a fraction of only `2.89e-5`. The two
central-difference scales change that estimate by less than `8e-8`.

The optimizer probe splits the actual AdamW displacement into weight
decay, retained first moment, current uniform-minus-label gradient, and
current softmax-minus-uniform correction. The three adaptive terms all
use the saved next second-moment denominator. Lean checks the scalar
decomposition. The binary64 probe reconstructs the saved parameter
updates around the transition to within `6e-12` per coordinate. On the
71 updates from 230→231 through 300→301, the first-order contributions
to the change in log odds sum to +2.905 from retained momentum, +1.955
from the label term, and +3.288 from the softmax correction. The measured
remainder is −2.505 and the total change is +5.643. The correction
contributes positively on each of these 71 updates. The direction
estimates use central differences and report their scale sensitivity.

Splitting the softmax correction into its effects on `C` and `R`
identifies where its contribution comes from. The table sums the
directional changes of the two logarithms over updates 230 through 300.
The raw minibatch direction removes AdamW's diagonal preconditioner and
is rescaled to the same parameter-space norm at each step.

| Softmax correction direction | Sum of changes in log C | Sum of changes in log R | Updates with positive change in log odds |
| --- | ---: | ---: | ---: |
| AdamW preconditioned | −10.360 | −13.648 | 71 / 71 |
| Raw minibatch | −48.210 | −137.915 | 71 / 71 |

The contribution to the odds near discovery comes from stronger
proportional damping of the residual. The complete AdamW steps still
increase the residual on 48 of the 71 updates, from 69.35 at step 230
to 275.32 at 301. At initialization the AdamW
correction decreases the log odds by about 1.03 to first order, as it
damps the coherent component faster. Both the conditional 96-class
probabilities and the nonzero probabilities from the full 97-class
softmax have positive direct inner product with the residual at every
checkpoint measured in these two windows. In the later window the
conditional inner product divided by `R` ranges from 0.00494 to 0.01087.

Lean's `seeded_discovery_by` gives a deadline for the actual scheduled
AdamW dynamics. Start with an admissible region containing the seeded
state. At step `t`, it must be preserved by the scheduled update and
supply a coherent-energy multiplier lower bound `l(t)` and a
residual-energy multiplier upper bound `u(t)`. It suffices to obtain
`l(t)` from the linear part of the change of the aligned mean.
`coherentEnergy_step_of_forecast` converts a mean-logit prediction and
coordinatewise remainder bounds into that lower bound. The first
horizon at which `C(0) Π l(t) ≥ R(0) Π u(t)`, with a positive signal
floor, bounds the discovery time. The products may include contractions
during warmup.

For the conditional softmax `p` on the 96 relative classes, Lean proves
`⟨Z − m, p⟩ ≥ μ R`, with the inner product averaged over operand rows
and `μ = exp(−2K)/96` when the centered logits are bounded by `K`.
The finite-update lemma gives a residual multiplier
`1 − 2ημ + 2β + γ` for a logit increment `d` when the residual
pairing with `d + ηp` is at most `βR` and the residual energy of `d`
is at most `γR`. For the trained network, those budgets must cover the
97th class, batch sampling, the changing network Jacobian, AdamW's
moments and preconditioner, and the finite step.

As a diagnostic, insert the measured one-step linear factors
`1 + coherentTransfer(t,t+1)/C(t)` and residual ratios
`R(t+1)/R(t)` into the comparison. The numerical lower envelope at 285
is 72.23 against residual energy 238.85, and first overtakes the
residual at 319. This quantifies the loss from discarding the squared
mean-logit increment, even with the observed trajectory supplying the
rates.

The sharper comparison uses the radial factor
`f = ⟨m(t), m(t+1)⟩ / C(t)` and the perpendicular energy
`D = ‖m(t+1) − f m(t)‖²`. For this factor the decomposition
`C(t+1) = f² C(t) + D` is exact. Lean's
`seeded_discovery_by_affine_growth` propagates an affine lower bound
from initialization. It uses a nonnegative lower bound on the radial
factor, a lower bound on the offset energy for that factor, and a
residual upper bound. The forecast lemma takes coordinatewise error
intervals for the next mean, and even an initially zero mean can gain
signal from the offset term.

Using the measured radial factors alone yields a floor of 103.39 at
285, first overtaking the measured residual at 305. The resulting
log-energy deficit at 285 is 0.867. The first 20 updates contribute
0.701 of this deficit, about 81%. With the measured energy at 20 as
the starting value and the subsequent measured radial factors, the
numerical deadline is 287. The signed projection on the centered
correct-class direction chosen before training accounts for 12.52 of
the 246.05 coherent energy at 285 and never reaches the residual in
the saved run. The forecast needs directions across the full mean
profile.

The first update admits a direct numerical test from the seed. With
both moments and the AdamW clock initialized to zero, the coordinate
displacement is `−η(decay w + g/(|g| + ε))` for the actual first
minibatch gradient `g`. The Lean scalar first-step identity already
checks this reduction. The tangent along this displacement forecasts
an orthogonal contribution of `2.305e-5` against the full trial step's
`2.377e-5`. The maximum coordinate error in the next mean is
`1.683e-4`. The trial step agrees with the saved first mean to about
`1e-14` per coordinate. The measured error, used as a uniform budget
in the forecast inequality, would retain a positive driving term of
`1.502e-5`. This one-step experiment measures how tight a useful
error bound must be.

Using the common first-step denominator, the uniform-minus-label and
softmax-minus-uniform terms each put about `0.0275` energy into the
perpendicular component of the mean tangent. They point in almost
opposite directions. Their joint perpendicular energy is
`2.31e-5`. The estimate uses the two smaller central-difference
scales reported by the probe. Forecasting the first-step source
requires preserving this signed cancellation through the
preconditioner and network.

An independent affine forecast starts at seed 421 and uses the same
minibatches, learning rate and AdamW moments. Between refreshes it
uses the logit Jacobian at its own latest anchor and trains on its
own affine logits. Each refresh takes place at the forecast's own
parameters. Saved checkpoints only contribute to error measurements.

| Updates between Jacobian refreshes | Coherent energy at 20 | Residual energy at 20 | First half-energy crossing |
| ---: | ---: | ---: | --- |
| Saved nonlinear trajectory | 0.001690 | 77.08 | 285 |
| 2 | 0.001718 | 74.66 | 262 |
| 5 | 0.001290 | 81.38 | Beyond 340 if it crosses |
| 20 | 0.07504 | 205.88 | Warmup only |

With refreshes every two updates, the true nonlinear forward pass
over the forecast's own parameters also first crosses at 262.
At that point its amplitude gap is 0.295 and the affine gap is
0.470. The saved run's gap is −6.757. Close logit fits at the
forecast parameters can accompany substantial trajectory drift.
At step 20, the coherent error amplitude is 0.00758, about 18% of
the saved coherent amplitude, even though the energies are close.

Lean's `discovered_of_forecast_gap` requires a predicted gap
`√C − √R` greater than the sum of `√C` and `√R` for the forecast
error table. The measured sum is 22.23 at the refresh-2 crossing
and 39.90 at step 285, when the forecast gap is 15.21. The
sufficient condition also fails at the later validated checkpoints
300, 320 and 340. `nextVarianceRoot_error` gives a one-step
root-variance bound from the old root-variance error and the current
gradient error. `scalar_adamw_surrogate_error` bounds parameter
error using the signed difference between the momentum error and
the adaptive-denominator error times the reference direction. These
estimates specify what a tighter forecast would need to verify.

Changing one part of the forecast at a time separates logit error
from pullback error. Each row below counts the first crossing in the
nonlinear logits evaluated at that forecast's own weights.

| Approximation in the training update | Refresh every 2 updates | Refresh every 5 updates |
| --- | ---: | ---: |
| Affine logits and anchored pullback | 262 | None through 340 |
| Affine logits with current pullback | 276 | 279 |
| Current logits with fully anchored pullback | 290 | None through 340 |
| Current logits and smooth pullback with anchored ReLU masks | 264 | 259 |
| Current logits and ReLU masks with anchored smooth pullback | 253 | 333 |

At a five-update refresh, the stale masks and the stale smooth
terms shift the crossing in opposite directions when tested
separately. Their combined effect delays discovery past the
measurement window. The smooth part uses the anchored weights,
normalized activations and RMS derivatives. The mask part uses
only the signs of the selected preactivations. Lean's
`lossPullback_error` separates the change in softmax probabilities
from the probability-weighted change in target-relative tangents.
`batchGradient_forecast_error` transfers row budgets to the actual
minibatch gradient. The contribution of mask switches is supported
on preactivations whose interval reaches zero and is weighted
by the incoming tangent or cotangent.

A signed projection retains more information than the full
amplitude error bound. Take the unit direction of the forecast's
aligned mean at the measurement step. For the two-update
anchored-mask forecast at 300, the projection of the saved mean
onto that direction is 22.20, and the saved residual amplitude is
16.08. The full amplitude-error comparison at 300 has a margin
of −13.52. Lean's `discovered_of_signed_projection` gives a
sufficient criterion using only a positive lower bound on the
signed projection and an upper bound on the residual energy.
The signed projection and residual values here come from the
saved state. Their roles in a prediction from seed 421 would
require bounds derived from the training dynamics.

The forward-only check needs just two statistics. Let `v` be a
nonzero quotient witness, `L` a positive lower bound on its
mean-logit pairing, and `S` an upper bound on the total aligned
energy `C + R`. By Cauchy–Schwarz, `S ‖v‖² ≤ 2L²` implies
discovery. `discovered_of_row_intervals` proves this criterion
with a signed lower contribution and a squared upper contribution
for each row. It needs no estimate of the exact aligned mean.

The Rust integer check starts with the archived step-300 state.
It generates its witness independently with the seed-421
two-update anchored-mask forecast and rounds it to multiples of
`1/256`. The check truncates the archived weights to a 64-bit
fractional grid and expands their Euclidean error radii. After the
forward pass, the 16-bit fractional logit digits have a radius of
at most two output grid units before centering. Summing the integer
budgets over all 9,216 rows gives a normalized projection lower
bound of 22.1990 and a total energy upper bound of 819.2491. The
resulting margin in `2(L/‖v‖)² − S` is at least 166.34.
At 285 the same method gives 14.4764 and 484.9199, respectively,
so its sufficient criterion misses the first observed crossing.

Lean proves `discovered_fast_four_300` in
`CapriNanoGrid.DiscoveryFinal300`. It states that the exact-real
seed-421 state at 300 satisfies the discovery predicate. The
kernel verified the coarse weights against the archive, checked
the two integer statistics on all 9,216 rows, and gave the
reported sums and the final inequality. The 96 forward blocks
took 472 seconds on eight workers. Assembly applies only the
cached optimizer proofs through 300. The theorem's axiom audit
reports `propext`, `Classical.choice`, and `Quot.sound`.
The integer probe uses the saved endpoint. Its only optimizer
updates belong to the independent surrogate.

The normalized joint margin is `2P² − S`, where `P` is the
projection on the unit direction of the forecast mean. At 300,
the seed-only forecast gives a margin of 683.94, and the saved
state gives 166.44 in binary64 with the same direction. The
projection falls by 9.22 and total energy falls by 471.17 when
evaluated on the saved state. The lower energy partially offsets
the lost projection. Lean's `projectionMargin_step_eq` expresses
the exact finite change as a signed linear term plus a quadratic
term, so a dynamics estimate can track the joint margin through
the optimizer update.

### Transport of the signed margin

The fixed-direction probe uses the seed-generated direction at horizon
300 throughout. At each surrogate state it tries one AdamW update with
the full gradient, using that state's weights and moments and the same
scheduled minibatch. The trial recomputes both moment updates and the
adaptive denominator. Its result is discarded. The surrogate continues
with its two-update anchored masks. All margin measurements in this
probe use the nonlinear forward pass.

Write `Fₜ` for the surrogate's margin, `Hₜ` for the margin after the
full-gradient trial starting at its state at update `t`, and `Aₜ` for
the margin of the actual state. The local defect is `Hₜ − Fₜ₊₁`.
The transport remainder with unit multiplier is
`(Aₜ₊₁ − Hₜ) − (Aₜ − Fₜ)`. The seed-only calculation provides
`Fₜ` and the local defects. The checkpoint validation measures the
transport remainder.

| Update | Surrogate margin | After adding local defects | Saved margin |
| ---: | ---: | ---: | ---: |
| 230 | −79.42 | −78.24 | −69.05 |
| 266 | 6.14 | 11.11 | −124.77 |
| 285 | 335.09 | 344.25 | −16.56 |
| 286 | 359.18 | 368.84 | 3.75 |
| 300 | 661.88 | 677.14 | 166.44 |

The raw surrogate and both corrections first cross this fixed-direction
threshold at 266. The second correction sums the local changes in
projection and energy separately before forming the joint margin. The
saved run first crosses this witness threshold at 286 in binary64, one
update after its full coherent-energy criterion crosses. At 300 the local
defects add 15.26 to the forecast. Accumulated transport contributes
−510.70 to the saved margin relative to that corrected forecast.

Lean's `seeded_discovery_by_margin_drift` proves a conditional deadline
for the exact scheduled run. It propagates a lower margin-error bound
from zero at initialization, multiplying the old bound by a nonnegative
transport factor and adding the local defect minus a one-sided transport
allowance. A strictly positive resulting margin implies discovery. With
unit factors and no credit for favorable transport, the measured adverse
allowances through 300 sum to 580.49, leaving 96.65 of margin in the
binary64 comparison. Charging adverse transport separately in `2P²`
and `−S` costs 1,172.24 in total, which exceeds the corrected forecast
margin. To obtain a deadline from initialization, the local
trial floors and transport allowances still need exact bounds from an
independently verified invariant. The exact discovery certificate at
300 uses the saved endpoint.

### Transporting weights and moments

The secant probe propagates an estimated error in the weights, first
moment, and square root of the second moment. Write `x̂ₜ` for the
surrogate state, `eₜ` for its estimated error, and `Tₜ` for the scheduled
full-gradient AdamW map in those coordinates. Starting with `e₀ = 0`, the
probe uses a fraction `0 < θ < 1` and computes
`eₜ₊₁ = Tₜ(x̂ₜ) − x̂ₜ₊₁ + (Tₜ(x̂ₜ + θeₜ) − Tₜ(x̂ₜ)) / θ`.
Both trials start afresh at states generated by the surrogate and the
estimated error. Their outputs contribute to the estimate and neither
trial advances the surrogate. The probe evaluates discovery on the
full nonlinear logits at the corrected weights.

| Fraction θ | Largest absolute weight correction at 300 | Corrected margin at 300 |
| ---: | ---: | ---: |
| 0.001 | 6,089.75 | −1.11 × 10⁹ |
| 0.25 | 27.61 | −13,841.49 |
| 0.5 | 13.35 | −5,115.91 |
| 0.75 | 7.77 | −161.86 |
| 0.95 | 6.64 | −11.39 |

Every tested fraction leaves the predicted margin negative through
300, while the archived margin reaches 166.44. Shorter secants give
much larger corrections. The formula would transport the error
exactly for affine update maps. For this network, a deadline based
on it needs an independent bound on the extrapolation error across
the sequence of actual updates.

Run the probes from this folder with the saved states in `runs/cert`.

```sh
./target/release/capri-nano discovery > runs/discovery.csv
./target/release/capri-nano discovery pressure=true from=0 to=20 > runs/discovery-pressure-initial.csv
./target/release/capri-nano discovery pressure=true from=230 to=300 > runs/discovery-pressure.csv
./target/release/capri-nano discovery pressure=true damping=true from=0 to=20 > runs/discovery-damping-initial.csv
./target/release/capri-nano discovery pressure=true damping=true from=230 to=300 > runs/discovery-damping.csv
./target/release/capri-nano discovery tangent=true from=280 to=290 > runs/discovery-initial-tangent.csv
./target/release/capri-nano discovery growth=radial > runs/discovery-growth.csv
./target/release/capri-nano discovery growth=initial > runs/discovery-growth-initial.csv
./target/release/capri-nano discovery growth=grid to=285 > runs/discovery-grid-285.csv
./target/release/capri-nano discovery growth=grid to=300 > runs/discovery-grid-300.csv
./target/release/capri-nano discovery growth=margin > runs/discovery-margin-independent.csv
./target/release/capri-nano discovery growth=margin validate=true > runs/discovery-margin-validation.csv
cmp <(cut -d, -f1-11 runs/discovery-margin-independent.csv) \
    <(cut -d, -f1-11 runs/discovery-margin-validation.csv)
for fraction in 0.001 0.25 0.5 0.75 0.95
do
  ./target/release/capri-nano discovery growth=transport fraction="$fraction" \
    > "runs/discovery-transport-$fraction.csv"
done
./target/release/capri-nano discovery growth=affine refresh=20 > runs/discovery-affine-20-independent.csv
./target/release/capri-nano discovery growth=affine refresh=2 to=340 check=20,262,285,300,320,340 > runs/discovery-affine-2-validation.csv
./target/release/capri-nano discovery growth=affine refresh=5 to=340 check=20,262,285,340 > runs/discovery-affine-5-validation.csv
for approx in logits pullback masks smooth-pullback
do
  for refresh in 2 5
  do
    ./target/release/capri-nano discovery growth=affine approx="$approx" refresh="$refresh" \
      to=340 check=20,262,285,300,320,340 > "runs/discovery-affine-$approx-$refresh.csv"
  done
done
```

Build the conditional deadline from the repository root with
`LAKE_ARTIFACT_CACHE=false lake build CapriNanoGrid.MarginDrift`.

Check the comparison theorem from the repository root.

```sh
LAKE_ARTIFACT_CACHE=false lake build CapriNanoGrid.Config
LAKE_ARTIFACT_CACHE=false lake env lean scripts/CapriNanoGrid/Discovery.lean
LAKE_ARTIFACT_CACHE=false lake build CapriNanoGrid.Discovery
LAKE_ARTIFACT_CACHE=false lake env lean scripts/CapriNanoGrid/Residual.lean
LAKE_ARTIFACT_CACHE=false lake env lean scripts/CapriNanoGrid/CoherentGrowth.lean
LAKE_ARTIFACT_CACHE=false lake build CapriNanoGrid.CoherentGrowth
LAKE_ARTIFACT_CACHE=false lake env lean scripts/CapriNanoGrid/Surrogate.lean
LAKE_ARTIFACT_CACHE=false lake env lean scripts/CapriNanoGrid/GradientTransfer.lean
LAKE_ARTIFACT_CACHE=false lake env lean scripts/CapriNanoGrid/CheckpointBounds.lean
LAKE_ARTIFACT_CACHE=false lake build CapriNanoGrid.CheckpointForward
LAKE_ARTIFACT_CACHE=false lake env lean scripts/CapriNanoGrid/CheckpointRound.lean
LAKE_ARTIFACT_CACHE=false lake build CapriNanoGrid.CheckpointAggregate
```

To generate the forward-only certificate for step 300, start in the
repository root with the compiled `CapriNanoGrid.Run.Start` and
`Step0` through `Step299` available. `Step300` supplies the archived
grid digits to the header check.

```sh
export LAKE_ARTIFACT_CACHE=false
export CAPRI_FORWARD="$PWD/experiments/capri_nano/runs/evidence/discovery/checkpoint300"
mkdir -p "$CAPRI_FORWARD/source/CapriNanoGrid" "$CAPRI_FORWARD/objects/CapriNanoGrid"
for object in "$PWD"/.lake/build/lib/lean/CapriNanoGrid/*.olean
do
  ln -sfn "$object" "$CAPRI_FORWARD/objects/CapriNanoGrid/"
done
ln -sfn "$PWD/.lake/build/lib/lean/CapriNanoGrid/Run" "$CAPRI_FORWARD/objects/CapriNanoGrid/Run"
(cd experiments/capri_nano && ./target/release/capri-nano discovery growth=grid export=true) \
  > "$CAPRI_FORWARD/source/CapriNanoGrid/DiscoveryInput300.lean"
bash scripts/CapriNanoGridDiscovery300.sh "$CAPRI_FORWARD/source"
lake env bash -c '
  set -euo pipefail
  export LEAN_PATH="$CAPRI_FORWARD/objects:$LEAN_PATH"
  export CAPRI_FORWARD
  build_module() {
    lean -j 1 --root="$CAPRI_FORWARD/source" \
      -o "$CAPRI_FORWARD/objects/CapriNanoGrid/$1.olean" "$CAPRI_FORWARD/source/CapriNanoGrid/$1.lean"
  }
  export -f build_module
  build_module DiscoveryInput300
  build_module DiscoverySample300
  lean --run "$CAPRI_FORWARD/source/PackDiscovery300.lean" \
    > "$CAPRI_FORWARD/source/CapriNanoGrid/DiscoveryNet300.lean"
  build_module DiscoveryNet300
  seq 0 95 | xargs -P 8 -n 1 bash -c '\''build_module "DiscoveryQuotient300_$1" '\'' _
  build_module DiscoveryReach300
  build_module DiscoveryFinal300
'
```

The local archive keeps the original `CapriMiniGrid` and
`Transformer.Rotate90.CapriMini.Grid` namespaces. Its generated inputs,
ported checker sources, and build logs are in
`runs/evidence/discovery/aggregate300/`. The generator's `original`
argument selects those archive namespaces. The corresponding checker
imports must use the original grid namespace as well.

## What the precision of the certificate pays for

`cert` starts at 8,200 fractional bits because its radius bound grows by 16.2 bits
for each update. The run itself barely amplifies errors. Two binary64 runs whose
weights start `10⁻¹⁴` apart (`growth delta=1e-14`) are `2^14.4` times as far apart
at update 460, and reach `10⁻³` only at update 1,240. Nearly all of the 7,561 bits
are slack in the bound, not sensitivity of the dynamics.

`sensitivity at=…` takes the batch Hessian `G` of an update by central differences
and compares the factors by which one update can amplify a weight error. `radius`
prints the effective Lipschitz constant of the bound's gradient radii, the norm of
the mean-gradient radii over that of the weight radii. All entries are base-2
logarithms; the bound's growth is its bits per update.

| Update | `σ(G)` | Mean of the rows' `σ(H_r)` | Bound's Lipschitz | Least denominator | Grouped, exact `G` | Paired, exact `G` | Exact Jacobian of `w` | Bound's growth |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | −0.77 | 1.19 | 7.57 | −12.23 | 4.82 | −0.71 | 0.33 | 12.13 |
| 150 | −1.07 | | 8.73 | −13.25 | 5.54 | −0.39 | 0.50 | 14.46 |
| 250 | −0.81 | 2.33 | 12.42 | −13.65 | 6.19 | 1.52 | 1.20 | 18.33 |
| 300 | −0.29 | | 11.98 | −14.38 | 7.44 | 1.46 | 1.19 | 17.86 |
| 350 | −0.13 | | 12.64 | −14.85 | 8.07 | 1.71 | 1.40 | 18.74 |
| 420 | 0.03 | 3.49 | | −15.68 | 9.07 | 2.06 | 1.64 | |

“Grouped” is the update factor `ηk₁(1 − β₁)σ(G)/d_min` of `cert::drop`, with each
group's least AdamW denominator `d_min` but the exact `G`. “Paired” divides each
coordinate by its own denominator, `σ(ηk₁(1 − β₁)D⁻¹G)`. The bound loses about
2 to 3.5 bits per update to the triangle inequality over the 512 rows, mean
`σ(H_r)` against `σ(G)`. It loses 6 to 10 more inside each row's
forward and backward bound, its Lipschitz constant against the mean `σ(H_r)`. The
least denominators, near `2^−14`, cost the rest. Layer 0's radius sets the
growth at almost every update, with the table one to three bits behind
(`BINDING=1`). At update 466 the central differences cross a kink (symmetry error
1.2), so that update is left out.

The exact Hessian pairs well, because its rows are small where the denominators
are. A per-coordinate bound built from absolute values does not:
`radius pairing=coordinate` keeps one radius of `m` and `√v` for each coordinate.
It bounds each layer coordinate's gradient error by `r_n |t_j| + |n_i| r_t`, over
the rows where unit `j` is active, and still needs 15.94 bits per update, against
16.19. A per-update bound that the kernel can afford is therefore limited by
products of per-row norms. With per-row bounds as tight as the rows' exact Hessians and
each coordinate's own denominator, it would still need about 3.9 bits per update
(next section).

### What a bound made update by update can reach

A bound that follows the contraction must see that an AdamW update damps most
directions instead of amplifying them. `edge` asks how far a bound can get that
way, update by update. Linearize the update around the run, with the update's
denominators `D` held fixed and the response of `√v` left out. Scale the weight
error to `z = D^{1/2}δw` and the momentum error to `μ = ηk₁D^{−1/2}δm`. In each
eigendirection of `cS`, `S = D^{−1/2}GD^{−1/2}` and `c = ηk₁(1 − β₁)`, the pair
`(z, μ)` is multiplied by `[[1 − x, −β₁], [x, β₁]]`, where `x` is the eigenvalue.
For `0 < x < 2(1 + β₁) = 3.8` the pair shrinks by `√β₁` at each update, except
within 0.003 of either end. A small negative `x` makes it grow by about `1 + |x|/(1 − β₁)`:
momentum multiplies negative curvature by ten.

A bound for one update must certify at least the worst growth that its
information allows. It can certify no less than one, since flat directions keep
their errors. Lanczos on Hessian-vector products gives the ends of the batch
spectrum at every update. At eight updates, power iteration gives the mean over
the 512 rows of `‖cS_r‖`, the top end that a bound assembled row by row can
certify, even if it knew each row's Hessian exactly.

| Information at each update | Bits to update 467 | Bits per update |
| --- | ---: | ---: |
| Exact ends of the batch spectrum: spectral radius | 159 | 0.34 |
| The same, with one norm `P ⊗ I` for all directions | 242 | 0.52 |
| The same, with the move to the next update's `D` and `ηk₁` | 332 | 0.71 |
| Top end from the rows, exact for each row (mean of 8 updates) | about 1,810 | 3.88 |
| The radius bound of `cert` | 7,561 | 16.19 |
| Two binary64 runs `10⁻¹⁴` apart (the dynamics) | 14.4 | 0.03 |

The batch is not at its edge of stability. After update 1, `cλ_max` stays between
0.19 and 3.03, below 3.8, so the spectral-radius floor comes entirely from the
negative end, −0.008 to −2.7. One norm for every direction costs more once the
top end nears 3.8. After update 250 it exceeds the negative end's spectral radius
at 214 of 217 updates (126 bits against 51). The rows' top end is 9 to 25 times
the batch's (4.1 against 0.38 at update 50, 33.8 against 2.9 at update 420),
which puts it above 3.8 at every sampled update. A bound for one
update therefore needs the batch's spectrum, not the rows'. With it, Capri-Nano would need
about 330 bits instead of 7,561. The remaining factor of 23 to the dynamics
lies between updates: negative-curvature directions turn away before they grow.
A bound for one update cannot use that.

No certificate of the batch spectrum is known that the kernel can afford. Matrix-vector
products give Ritz values inside the spectrum, never an upper bound. A Gram or
factorization certificate needs thousands of Hessian-vector products for each
update, against the one gradient that the kernel now checks.

Central differences of norm `10⁻⁵` crossed ReLU kinks at 24 updates and inflated
their ends up to `−689` and `+301`. Norms `10⁻⁶` and `10⁻⁷` agree to 0.1 bits
except at update 409, where `10⁻⁶` crossed a kink; `edge` uses `10⁻⁷` (`EDGE_STEP`
overrides it). The per-row norms do not change between `10⁻⁵` and `10⁻⁷`.

The kernel's cost was measured on update 0, built alone with 8 threads
(`CHUNK_ROWS` overrides the rows in a chunk):

| Precision | Rows in a chunk | Kernel CPU time | Peak memory | `step_0.bin` | `Step0.olean` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 32 | 175 s | 6.1 GB | 15 MB | 34 MB |
| 8,200 | 10 | 601 s | 7.8 GB | 387 MB | 466 MB |
| 8,200 | 128 | 513 s | 39.9 GB | 30 MB | 64 MB |

At 8,200 bits the chunks' gradients are 95% of the data. Larger chunks shrink the
data and the object files, but the kernel's caches hold every reduced term of a
declaration: about 0.27 GB more memory for each further row at 8,200 bits. A
sampling profile (`perf`) of the 10-row build puts 34% of the time in GMP, 19% in
the kernel's expression caches, including 3.9% hashing large literals, 12% in
memory management and 6% in the interpreter running the generator's commands.

Most of that memory goes to the rows' forward and backward passes, not to the gradient
sums. A probe declaration that runs only the first rows of update 0's first chunk
(`rowsK` with a continuation that ignores them) shows this, set against the whole chunk
check. The table gives the growth of peak memory and kernel time for each further row,
built alone on one thread:

| Precision | Check | Memory per row | Time per row |
| ---: | --- | ---: | ---: |
| 1,000 | rows only | 0.052 GB | 0.25 s |
| 1,000 | whole chunk | 0.069 GB | 0.33 s |
| 8,200 | rows only | 0.227 GB | 0.88 s |
| 8,200 | whole chunk | 0.281 GB | 1.06 s |

A row's memory is about 39 MB plus 30 MB for every 1,000 bits; at 8,200 bits 81% of it
is in the forward and backward passes. With 128-row chunks, update 0 at 8,200 bits peaks at
39.9 GB on one thread as on eight, so the peak belongs to one declaration and not to
the threads. A full step file carries one gradient of `97·32 + 4·32·32 = 7,200` digits
for each chunk, about 7.4 MB at 8,200 bits. The precision of those digits cannot be
cut much: the state's radii stay within `2^64` grid units, so only the last 64 or so of
each digit's 8,210 bits fall inside its radius.

### States computed in the kernel (written, not yet checked)

Each state also costs 22 MB at 8,200 bits: the digits of the weights, the first moments
and the roots of the second moments. Every one of them is a function of the state before,
the chunks' gradients and the update's constants, which `momentK` and `weightK` already
check. `cert every=K` therefore writes the digits only after a multiple of `K` updates, and
for every state a skeleton `skel_t.bin` of 90 KB: the radii, the gain and bounds, and the
weights in binary64 for `wrong`. In Lean, `CapriNanoGrid.Next.nextS` defines each other
state as a term the kernel evaluates on demand, from the state before it. A row's update
check computes that row back to the last checkpoint and nothing else. The checks of the
packed net compute the whole state once, in one declaration. Since `updateK` verifies every
digit, the computed states need no proof. The elaborator computes the same digits
(`CapriNanoGrid.Replay`) for the literal of the packed net, whose table rows are now literal
too, so that the chunk checks never touch a computed state.

With `every=10`, twelve updates at 8,200 bits with 128-row chunks keep 368 MiB instead of
the 598 MiB of storing every state, and the object file of a computed state is 38 KB
against a literal of 22 MB. The loader builds, but the kernel has not yet checked an update with a computed
state: that build was interrupted. Until it runs, `every` defaults to 1, which stores every
state as before.

Lake's artifact cache keys a module by its text and imports, not by the files in
`runs/cert` that its commands read. After new data it can restore object files of
the old data; a generated module must change its text, or the cache must be
bypassed, before a rebuild.

## Reproduction

The crate pins Kernite to 0.11.0 and forbids handwritten unsafe code.
Kernite checks slice bounds in the exponential, digit arithmetic and
matrix kernels. The latter specialize the five model layouts at widths
32, 128 and 256. Other widths use the same fused multiply-adds in the
same order in Rust. The matrix tests compare every entry against a
scalar contraction, including the 96-row final training chunk.

From this folder run

```sh
cargo build --release --locked
cargo test --release --locked
```

From the root of the checkout (`cert` takes 40 minutes and 63 GB in `runs/cert`):

```sh
export LAKE_ARTIFACT_CACHE=false
lake build CapriNanoGrid
lake env lean --run scripts/CapriNanoGridInitial.lean 8200
(cd experiments/capri_nano && ./target/release/capri-nano cert p=8200 until=520)
(cd experiments/capri_nano && ./target/release/capri-nano wrong)
lake env lean --run scripts/CapriNanoGridModules.lean 467
systemd-run --user --scope -p MemoryMax=100G env LEAN_NUM_THREADS=22 lake build CapriNanoGrid.Run.Final
```

The modules are not a default target. Lake does not track the files in `runs/cert`:
after new data, remove `.lake/build/lib/lean/CapriNanoGrid/Run` and change the text of the
generated modules, since the artifact cache restores object files by text and imports.

The measurements of the precision section, from this folder (`sensitivity` takes
about 100 s for each update on 56 threads):

```sh
C="d=32 depth=4 seed=421 budget=20000 schedule=fast peak=0.1 b2=0.98 wd=1e-4 wde=1e-4"
./target/release/capri-nano growth $C delta=1e-14 every=10
./target/release/capri-nano radius $C every=50
./target/release/capri-nano radius $C every=50 pairing=coordinate
./target/release/capri-nano sensitivity $C at=10,50,150,250,300,350,420,466 > runs/sensitivity.csv
./target/release/capri-nano edge $C until=467 lanczos=40 rows=2,10,50,150,250,300,350,420 > runs/edge.csv
CHUNK_ROWS=128 ./target/release/capri-nano cert p=8200 until=1 dir=runs/prof-8200-c128
CHUNK_ROWS=128 ./target/release/capri-nano cert p=8200 until=12 every=10 dir=runs/ck-8200
```
