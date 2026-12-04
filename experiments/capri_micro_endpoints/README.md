# Capri-micro division endpoints in binary64

## Question

`src/Transformer/Rotate90/CapriMicro/DivisionAdamW.lean` states two conjectures about an
exact-real minibatch AdamW run of W16/D4/FFN16 mask-675 capri-micro (`CapriNorm`) on division
modulo 97. The spectral conjecture asks for one endpoint that meets three bounds together:

- the total squared code error on the observed half,
  `Σ_{(a,b) ∈ Ω} |X(a,b) − χ(a/b)|²`, is at most 1, where `X(a,b)` is the softmax expectation of
  the multiplicative character `χ` with `χ(5) = exp(2πi/96)`;
- the nuclear norm of `X` exceeds that of the best completion of its observed entries by at
  most 1;
- the correct logit beats every other one on every held-out equation by a uniform margin
  `γ > 0`.

The margin conjecture asks for the third bound alone at one named update.

The statements first named seed 17 under `anneal:20,200` (peak rate 0.2, decay 0.01, 2,000
updates), whose GPU run first answered every held-out division at epoch 152, and they asked
for an epoch from 152 through 200. A third statement, `division_fullGradient_nuclearGap` in
`DivisionNuclearGap.lean`, asked for the three bounds after some number of full-batch gradient
steps from the seed-17 initializer, with some positive step and decay. Do these runs meet the
bounds in binary64? If not, which seed and trial of the size search does?

On 2026-12-02, after the findings below, the user retargeted both AdamW statements to seed 11
under `anneal:40,400,0.02,0.03` and removed the full-gradient one.

## Method

`src/data.rs` is the seeded task of `Reference/FirstHit.lean`: the SplitMix64 split, the
sampler and the Box–Muller initializer of `CapriMini.Projected.initialWeights 8 16 4 seed`
(variance 2/16 everywhere). `src/model.rs` is the binary64 forward and backward pass of
`experiments/capri_micro_margin`. `adamw OUT SEED TRIAL` follows `divisionAdamWSeed11Run` update
by update for seed 11 and `anneal:40,400,0.02,0.03`, `divisionAdamWRun` for `anneal:20,200` and
its seed, and the same recurrence for any other seed and trial. `gd` runs full-batch gradient
descent from the seed-17 draw. The gradient is checked against central differences, the rate
against `divisionAdamWSeed11Rate`, and the batches against `scheduledBatch`
(`cargo test --release`).

`src/spectral.rs` computes `X` on all 97 × 96 cells, its singular values by one-sided complex
Jacobi, and bounds the nuclear excess. ADMM on `min ‖Y‖_* subject to Y = X on Ω` gives a feasible
completion, an upper bound on the minimum, and a multiplier supported on `Ω`. Scaled to operator
norm at most 1, the multiplier `W` gives the lower bound `Re⟨W, X⟩`, so
`‖X‖_* − Re⟨W, X⟩` bounds the excess from above. In every run below the two bounds on the
minimum agree to within 2·10⁻⁴. `excess` scores checkpoints on the split of seed 17, or of
`SPLIT`.

Three switches emulate the GPU trainer of `experiments/rotate90_analytic`: `START=f32` rounds
the initial weights to binary32, `STORE=f32` keeps the weights and both AdamW moments in binary32
after each update, and `FORWARD=bf16` rounds every factor of a matrix product to bfloat16 in the
training passes. The GPU trainer does this by default, as its forward test
`engine/projected/tests.rs` states. With bf16, the gradient passes straight through the
rounding. Every measurement uses the exact forward pass.

`search TABLE SEEDS TRIAL...` reruns the short search of “The smallest capri-micro that
divides modulo 97” in `experiments/rotate90_analytic/README.md` for this shape in binary64:
each seed draws its own split, order and weights, every epoch is scored, and a run stops at its
first epoch without a held-out mistake.

## Runs

Seed-17 AdamW, `anneal:20,200,0.2,0.01`, 2,000 updates, scored after every epoch:

| Run | Initial weights | Products | Stored state | Threads |
| --- | --- | --- | --- | ---: |
| `adamw` | binary64 | binary64 | binary64 | 16 |
| `adamw-serial` | binary64 | binary64 | binary64 | 1 |
| `adamw-jitter:0`, `adamw-jitter:2000` | entry 0 or 2,000 times `1 + 2⁻⁴⁰` | binary64 | binary64 | 8 |
| `adamw-f32` | binary32 | binary64 | binary64 | 8 |
| `adamw-store32` | binary32 | binary64 | binary32 | 16 |
| `adamw-bf16` | binary32 | bfloat16 factors | binary32 | 8 |
| `adamw-bf16-f64store` | binary64 | bfloat16 factors | binary64 | 8 |

The binary64 size search, `runs/search/w16-d4-ffn16-short.csv`: seeds 11, 17 and 23 under the
32 trials `anneal:W,E,LR,WD` of the GPU short search, with `(W, E)` one of `(5, 50)`,
`(10, 100)`, `(20, 200)`, `(40, 400)`, `LR` one of 0.02, 0.05, 0.1, 0.2 and `WD` 0.01 or 0.03;
96 runs, single-threaded.

The two passing pairs, replayed in full with 8 threads:

| Run | Seed | Trial | Updates |
| --- | ---: | --- | ---: |
| `adamw-s11` | 11 | `anneal:40,400,0.02,0.03` | 4,000 |
| `adamw-s23` | 23 | `anneal:40,400,0.1,0.01` | 4,000 |

Full-batch gradient descent `w ← w − η (∇L(w) + λ w)` on the mean cross-entropy of the 4,656
observed equations of seed 17, scored every 1,000 or 2,000 steps:

| Runs | Step η | Decay λ | Steps reached |
| --- | --- | --- | ---: |
| `gd-eta{3,10,30}-wd{0.0001,0.001,0.01}` | 3, 10, 30 | 10⁻⁴, 10⁻³, 10⁻² | 11,000–12,000; 30,000 for η 3, λ 10⁻⁴ |
| `gd-eta{1,2,3}-wd{1e-7,1e-6,1e-5}` | 1, 2, 3 | 10⁻⁷, 10⁻⁶, 10⁻⁵ | 18,000 for η 1 and for η 2, λ 10⁻⁷; 36,000 for the rest |
| `gd-eta1.5-wd0.000001`, `gd-eta4-wd0.0000001` | 1.5, 4 | 10⁻⁶, 10⁻⁷ | 26,000 |

Short probes of 300 steps at λ = 10⁻³ chose the range of η: η = 1 learns slowly, η = 10 fastest,
η = 100 and 1,000 do not train. The runs were stopped by hand once their trends were clear.

## Findings

**The seed-17 AdamW run does not learn the task in binary64.** Over all 200 epochs it answers
at most 2,553 of the 4,656 training equations and 1,381 of the held-out ones. From epoch 152
through 200 its code error lies between 3,640 and 3,746, its nuclear excess between 21.9 and
22.9, and its least held-out margin is at most −1.97. The serial run and both jittered runs
reproduce every reported digit of `adamw`, so this is not a threading or initial-rounding
accident. Binary32 initial weights or storage change little: at most 1,381 held-out answers.

**The GPU result at epoch 152 depends on bfloat16 products.** With bf16 factors the same seed
reaches 4,607 held-out answers with binary32 storage and 4,655 with binary64 storage, but never
4,656 by epoch 200, and its code error stays above 1,430 and 330. The GPU reported 4,656 at epoch
152; this emulation does not reproduce reduction order, so it does not reach that epoch exactly.

**In binary64 the size search passes on two of its 96 runs, and neither uses seed 17.** Seed 11
under `anneal:40,400,0.02,0.03` is first perfect at epoch 255; seed 23 under
`anneal:40,400,0.1,0.01` at epoch 321. Seed 17 peaks at 4,655 held-out answers, under
`anneal:40,400,0.2,0.01` at epoch 352. No trial of 200 epochs or fewer passes on any seed. The
GPU search's “Seeds solved: 1” for this shape was seed 17's epoch-152 run.

**The passing runs have a positive margin but fail both unit spectral bounds.** At its first
perfect epoch:

| Run | Epoch | Least held-out margin | Code error | `‖X‖_*` | Best completion | Excess bound |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| seed 11 | 255 | 0.042 | 385.6 | 121.41 | 101.744 | 19.67 |
| seed 23 | 321 | 0.010 | 306.6 | 124.56 | 105.637 | 18.92 |

The full seed-11 run, which `DivisionAdamW.lean` now names, loses up to 12 held-out answers in
23 of epochs 256 through 319. From epoch 320 through 400 every held-out margin is positive, and
the least one peaks at 0.55 at epoch 371. Over epochs 255 through 400 its code error stays above
331.8 (least at epoch 384) and its excess bound above 15.80 (least at epoch 370). The binary64
evidence therefore supports `division_adamW_epoch255_positiveMargin` and is against
`division_adamW_nuclearGap` by two orders of magnitude in the code error. The seed-23 run's code
error is least, 287.3, at epoch 379.

**Full-batch gradient descent reached no positive held-out margin at any scored step.** The best run,
η = 3 with λ = 10⁻⁴, answered 4,627 held-out equations; its margin was never above −0.71.
Large steps with small decay oscillate: from step 18,000 on, the η = 3 runs with λ from 10⁻⁷
to 10⁻⁵ swing between 3,093 and 4,600 held-out answers and between 133 and 1,854 in code error.
Decay λ ≥ 10⁻³ at any step, and η = 10 with λ = 10⁻⁴, stall below 1,200 answers. The least
code error of any scored step was 132.7 (η = 3, λ = 10⁻⁶).

| Runs | Best held-out answers | Best least margin | Least code error |
| --- | ---: | ---: | ---: |
| η 3, λ 10⁻⁷ … 10⁻⁴ | 4,564–4,627 | −0.71 | 132.7 |
| η 2, λ 10⁻⁶, 10⁻⁵ | 4,329, 4,600 | −0.69 | 965.0 |
| η 30, λ 10⁻⁴ | 4,444 | −0.92 | 2,063.9 |
| η 1, 1.5, 4 and the other η 2 | at most 3,945 | −1.49 | 1,825.4 |
| η ≥ 3 with λ ≥ 10⁻³, η 10 with λ 10⁻⁴ | at most 1,198 | −1.61 | 4,014.3 |


**The seed-11 run barely amplifies errors.** `growth 11 anneal:40,400,0.02,0.03 1e-14 100`
runs it twice, the second time with every weight moved by `±10⁻¹⁴`. The weights are at most
`2^14.0` times as far apart, near update 1,900, and `2^12.4` at update 4,000. A certified
replay needs that many bits for the dynamics, not the 25 bits for each update that the
radius bound spends (below; see also “What the precision of the certificate pays for” in
`experiments/capri_nano/README.md`).

**Certification is out of reach here.** A Lean proof or refutation of either AdamW statement
needs a certified exact-real replay of at least 2,550 updates. `radius 11
anneal:40,400,0.02,0.03 50 4000` ports the radius bound of the capri-nano certificate to this
block. It keeps one Euclidean radius for each embedding row and each `Up` and `Down` matrix,
and follows the bound's first-order growth along the run. A test moves the weights 20 times
at random within the radii; no group's gradient moves further than its bound, and the largest
move reaches 0.5% of it. The bound grows by 17.5 to 20.3 bits per update to update 500, and
by 23.9 to 26.7 between updates 1,000 and 2,550. That is 65,204 bits to update 2,550, or 25.6 per update, and 99,482 to update
4,000. Capri-nano's grows by 16.2 per update.

| Update | Bits at this update | Bits so far | Least denominator |
| ---: | ---: | ---: | ---: |
| 50 | 18.9 | 942 | `3.5·10⁻³` |
| 500 | 20.0 | 9,393 | `2.3·10⁻⁴` |
| 1,000 | 25.3 | 20,948 | `1.5·10⁻⁵` |
| 2,000 | 24.9 | 50,587 | `2.3·10⁻⁷` |
| 2,550 | 25.0 | 65,204 | `1.2·10⁻⁷` |
| 4,000 | 0 (rate 0) | 99,482 | `7.5·10⁻⁸` |

The denominators are not what costs. The least of them falls to `1.2·10⁻⁷` by update 2,550,
near `ε = 10⁻⁸`, as the run trains long past zero loss, but in groups whose radii do not bind.
At each of the 51 updates sampled every 50 to 2,550, the binding group is layer 0's `Up`
(`BINDING=1`). Its least denominator stays between `1.6·10⁻³` and `8.6·10⁻³`. Its gradient
radius sets the growth: `2^17.7` to `2^20.1` times the weight radius through update 500, and
`2^23.9` to `2^27.0` from update 1,000 on. In each of the four blocks the per-row bound
multiplies the operator norms of `Up` and `Down` by the inverse scales of the two
normalizations and the gain `1/√8`. At updates 250, 1,000, 2,000 and 2,500 the operator norms
are 2.3 to 4.0 and the inverse scales at most 5.6 and 4.2 (`SCALES=1`). A row's forward
radius grows through the blocks by up to 1,915 to 6,891 at updates 50, 250 and 500, and by up
to `8.6·10⁴` to `1.4·10⁶` at updates 1,000, 2,000 and 2,550.

A larger AdamW `ε` would define a different run, and it does not help the bound. With `EPS`
set, the bound reaches update 2,550 with these totals:

| `ε` | `10⁻⁸` (the statement's) | `10⁻⁷` | `10⁻⁶` | `10⁻⁵` | `10⁻⁴` | `10⁻³` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bits to update 2,550 | 65,204 | 61,279 | 64,246 | 63,276 | 59,822 | 63,687 |
| Least denominator at 2,550 | `1.2·10⁻⁷` | `1.0·10⁻⁶` | `1.1·10⁻⁶` | `1.1·10⁻⁵` | `1.0·10⁻⁴` | `1.0·10⁻³` |

**A bound made row by row could need about four times fewer bits.** With one radius `ρ_G`
for each group, a bound that treats the rows of the batch one by one can certify, for the
summed gradient of a group `G`, no less than `Σ_r Σ_G' ‖H_r[G, G']‖ ρ_G'`. Here `H_r` is row
`r`'s Hessian in the raw weights and `H_r[G, G']` its block. A bound made of each row's exact
block Jacobians, in place of products of norms, lies between that floor and the present
bound. With `TIGHT` listing updates, `radius` takes each row's Hessian at those updates by
central differences of its gradient (`tight.rs`). Both bounds act on the same radii, with the
same AdamW factors and the moments' radii at the steady state of the growth they produce.
It reports the growth over that one update, and, for the floor, the long-run growth: the
Perron root of its linear radius map. On the bound's own radii the one-update value equals
its measured growth at every sampled update.

| Update | Bound | Per-row floor, one update | Per-row floor, long run |
| ---: | ---: | ---: | ---: |
| 51 | 18.62 | 2.41 | 4.03 |
| 251 | 19.01 | 3.36 | 4.84 |
| 501 | 20.33 | 3.30 | 4.95 |
| 1,001 | 25.25 | 4.64 | 6.09 |
| 1,501 | 45.27 | 5.49 | 6.53 |
| 2,001 | 25.21 | 5.04 | 6.53 |
| 2,501 | 24.79 | 4.80 | 6.40 |

Over the 13 sampled updates (51, 151, 251, then every 250 to 2,501, and 2,549), the
floor's long-run growth lies between 4.03 and 6.84 bits per update. Integrated by trapezoids
it comes to about 15,200 bits to update 2,550, 6.0 per update, against the bound's 65,204.
The bound's spikes, such as 45 bits at updates 1,501, 1,751 and 2,251, do not appear in the
floor. The rows' central differences have relative asymmetry at most `2.4·10⁻³`. The floor
itself needs each row's whole Hessian, 3,600 Hessian-vector products per row, which no
kernel certificate can afford. A certificate would need a bound of exact block Jacobians,
somewhere between the two columns.

**Exact per-row block Jacobians come within half a bit of that floor.** With `JACOBIAN=1`,
`radius` uses the bound of `jacobian.rs` in place of the products of norms. In a row, every
first-order error is a linear image of 19 source vectors, each with a norm bound:
- the errors of the two operand rows;
- for each layer, the weight errors as the forward pass sees them, `δUpᵀx` and `δDownᵀn`;
- for each layer, the same errors as the backward pass sees them, `δUp·du` and `δDown·dd`;
- the readout's error at the last cotangent.

The images are exact products of the row's 16×16 matrices: `Up`, `Down`, the ReLU mask, the
Jacobian of each normalization, its exact curvature against the cotangent, and `RᵀSR` at the
softmax. A group's gradient radius is the sum, over the sources, of the norm of each image
times the source's bound. Only the triangle inequality is lost, over the sources and over
the two factors of each outer-product gradient. Each norm is an upper bound, from `AᵀA`
squared five times, which overstates it by at most `16^{1/64}`, 0.06 bits. In the same test
as before, 20 random perturbations within the radii, the largest move reaches 18% of this
bound, against 0.5% of the old one. This bound is also below the old one in every group.

| Update | Bits at this update | Bits so far | The old bound, so far |
| ---: | ---: | ---: | ---: |
| 50 | 4.58 | 243 | 942 |
| 500 | 5.27 | 2,478 | 9,393 |
| 1,000 | 6.15 | 5,429 | 20,948 |
| 1,500 | 6.89 | 8,599 | 34,789 |
| 2,000 | 6.80 | 11,914 | 50,587 |
| 2,550 | 6.49 | 15,538 | 65,204 |

That is 15,538 bits to update 2,550: 6.09 per update, a quarter of the old bound's. The bound
grows 4.4 to 5.6 bits per update to update 500, and 6.1 to 7.2 from update 1,000 on. At the
13 updates that `TIGHT` samples, it lies 0.05 to 0.38 bits above the per-row floor on the
same radii, so a better bound of this kind has almost nothing left to gain.

The capri-nano certificate of 467 updates started from 8,200 fractional bits, kept 63 GB of
data and 83 GB of object files, and took 56 CPU-hours to check. Scaling its generator to
65,000 bits gives about 5 TB of data for capri-micro: its chunks stop at four rows above 22,500
bits, so the data grow with the precision there. The object files would add as much again. Its
linear time fit, 115 s plus 0.059 s per bit for each update, gives roughly 700 to 1,500
CPU-hours. At 16,200 bits, the block-Jacobian bound's 15,538 plus the margin capri-nano kept
above its own bound, the same scaling gives about 0.6 TB of data and 210 to 420 CPU-hours.
That leaves out the bound's own arithmetic. Both scalings assume the precision falls evenly
over the run, as capri-nano's did. They also assume an update costs half to all of a
capri-nano update at the same precision, since capri-micro has half its weights. These are
extrapolations, not measurements.

**Checking the block-Jacobian bound in Lean's kernel costs about 9 CPU-hours per update.** The
bound takes `6.8·10⁶` multiply-adds per row: `2.2·10⁶` in products and `4.6·10⁶` in norm
bounds, as the replay prints. That is 630 times the `1.1·10⁴` of the row's forward and
backward pass, with one radius for each vector, which is all the certificate checks per row
now.

To time them, `scripts/CapriMicroBound` writes the bound as a program on natural numbers in
the style of the capri-nano certificate:
- continuation-passing, with recursors for loops and `force` on each number;
- fixed point with 32 fractional bits;
- 16 digits packed into each row of a matrix, in slots of 128 bits.

A product rescales whole packed rows with a shift and a mask. A norm bound squares `MᵀM` five
times, as `jacobian.rs` does, rescaling by powers of two.

`EXPORT` writes the 512 rows of update 1,001. Each row becomes a theorem
`rowK ctx shared row = true`, proved by `Eq.refl true`; the time of its `addDecl` is the
kernel's. The program checks its 8 + 97 results against those of `jacobian.rs`, to within
1/64 or `2^-16`. Fixed point keeps few bits of the smallest softmax entries, but the results
that scale with them stay below `10⁻⁵`, against up to 60 for the largest. `capri_bound_parts`
checks a row's intermediates one at a time. The program leaves out what soundness would add:
radii for its own rounding, and the direction of rounding in the products. Both are a few
scalar operations per matrix.

All 512 rows pass. In 16 parallel processes they took 32,429 s of kernel time, 9.0
CPU-hours, in 34 minutes of wall time:
- 51.8 to 67.9 s per row;
- a peak of 5.8 GB per process;
- row 0 alone took 47.9 s, so running in parallel made the rows about 30% slower.

For comparison, the capri-nano certificate checks a whole update, 512 rows at 8,200 bits, in
513 to 601 s. Timed alone, `capri_bound_micro` gives the cost of each operation:

| Operation | Per row | Kernel time each | Per row |
| --- | ---: | ---: | ---: |
| 16×16 product | 532 | 3.3 ms | 1.8 s |
| Norm bound: `MᵀM`, then five squarings | 189 | 199 ms | 37.6 s |
| Norm of a row of 16 | 1,067 | 0.79 ms | 0.8 s |
| The rest: the readout's set-up, the lists | | | 7.7 s |

The counts come from the replay's multiply-adds: 4,096 in a product and 24,576 in a norm
bound. Each row norm is a row of `SR` or of `SR fx` for one of the 10 forward sources.

A product makes 256 multiply-adds of a 57-bit digit by a 2,048-bit packed row, about 13 µs
each. Almost all of that is the kernel's reduction steps around each operation: GMP
multiplies numbers of that size in well under a microsecond. A norm bound spends 20 ms in
its six products and 179 ms unpacking, comparing and rescaling its 16×16 digits seven times.

Over 2,550 updates the bound would cost 17,000 to 23,000 CPU-hours: 6.8 per update at the
speed of a row alone, 9.0 in parallel. The rest of the certificate needs 210 to 420 at
16,200 bits, and the old bound 700 to 1,500 at 65,000. So the bound that cuts the bits by
three quarters would make the certificate 11 to 33 times as costly as before. Its products
alone come to about 640 CPU-hours.

The bound would pay only with cheaper kernel arithmetic for both parts:
- for the norm bounds, 78% of a row, certificates from the generator, such as a
  factorization of `s²I − MᵀM`;
- for the products, fewer and larger kernel operations, such as one multiplication for each
  matrix product by Kronecker substitution.

The next finding tries both.

**With Kronecker products and norm certificates, the kernel checks the bound in 0.21
CPU-hours per update, 43 times less.** The second version of the program, `Kron.lean` to
`KronRow.lean` in `scripts/CapriMicroBound`, computes the same bound with three changes of
arithmetic:
- A matrix is one number: its 256 digits in slots of 128 bits, row by row. A product `A X` is
  the sum over the columns `k` of `A` of column `k`, a number with entry `i` in slot `16 i`,
  times row `k` of `X`. That is 16 multiplications of big numbers in place of 256
  multiply-adds of a digit by a row, and a 97-row left factor also takes 16. The ReLU masks
  move into the left factors.
- A norm is checked, not computed. `certify.rs` finds the largest singular value `σ` by Jacobi
  rotations and rounds `s` up from `σ(1 + 2⁻¹⁰)` or `σ + 2⁻¹⁶`, whichever is larger. It also
  gives the Cholesky factor `W` of `(s² − t) I − MᵀM`, for a `t` below the gap. The kernel
  forms `MᵀM + WᵀW` from two Gram matrices. It checks that every entry of
  `(s² − t) I − MᵀM − WᵀW` lies within `t/16` of zero. Then `s² I − MᵀM ⪰ 0`, whatever `W` is.
- A row's norm is checked the same way. Four multiplications square and sum its 16 digits, and
  the kernel compares the sum with the square of the generator's bound.

The readout changes form so that its rows come out of one product. Since `SR = diag(p) R̄`
with `R̄ = R − 1pᵀR`, the program bounds each row of `R̄ fx` and multiplies the bound by `p_q`.
The contributions to the normalized rows are summed by source. They are multiplied by
`nx p_q` and `|res_q|` once at the end.

`CERTIFIED_EXPORT=1` writes the rows with their certificates: 189 norm certificates and 1,067
row bounds for each row, stored as the next finding describes, and the vectors that each
layer's matrices are made of, as the one after it describes. `jacobian.rs`
computes the 8 + 97 contributions with the certified norms, and the kernel checks them within
1/64 or `2⁻¹⁶`, as before. The kernel's matrices differ from those of `jacobian.rs` by its own
rounding, which the margins of the certificates cover. The first row of update 2 fails if one
of these changes:
- a claim;
- a certificate's `s`, by 0.1%;
- the scale `2^g` of a certificate's `W`, up or down by one step;
- a row bound, by 1%;
- `1/t` of the first layer, by 1%; an entry of its `n`, by `2⁻¹⁰`; an entry of a cotangent,
  by 1%.

All 512 rows of update 1,001 pass. In 16 parallel processes they took 745 s of kernel time,
0.21 CPU-hours, against 32,429 s for the first version:
- 1.26 to 1.72 s per row;
- a peak of 1.9 GB per process;
- rows 0 to 3 of update 2 alone took 1.27 to 1.46 s, so running in parallel made the rows
  about 10% slower.

Each process also spends about 95 s reading and decoding the file in Lean's interpreter. That
is not kernel time, and it is not counted, as before.

Row 0 alone takes 1.41 to 1.46 s from run to run. The shares of the certificates and of the
row bounds come from rerunning it with each check replaced by `true`. `capri_kron_micro` times
the operations alone, and the counts follow from which matrices each source carries:

| Operation | Per row | Kernel time each, alone | Per row |
| --- | ---: | ---: | ---: |
| Norm certificate | 189 | 2.2 ms | 0.57 s |
| 16×16 product, with its rows | 390 | 0.99 ms | about 0.39 s |
| Row bound | 1,067 | 0.14 ms | 0.14 s |
| The layers' matrices from their vectors | 16 | 0.88 ms | 0.014 s |
| Set-up: the other left factors, `R̄` and `K` | 1 | 63 ms | 0.06 s |
| The rest: ten 97-row products, the sums, the bookkeeping | | | about 0.28 s |

In the row a certificate takes 3.0 ms on average, against 2.2 ms for the identity's alone.

A certificate costs 90 times less than a first-version norm bound (199 ms), and a product
3.3 times less (3.3 ms). A product now takes about 75 of the kernel's arithmetic operations
and a certificate about 220, on numbers of up to 33 kbit, at 10 to 14 µs each on average.

Over 2,550 updates the bound would cost 480 to 530 CPU-hours: 0.19 per update at the speed of
a row alone, 0.21 in parallel. That assumes update 1,001 is typical; its matrices have the
same sizes as every other update's. With the rest of the certificate at 16,200 bits, 210 to
420 CPU-hours, the total comes to 690 to 950. That is about the old bound's 700 to 1,500, at
a quarter of its precision; the bound's own checks are now half of the cost or more.

These are extrapolations, not measurements. The program still leaves out the bookkeeping that
soundness needs, as the first version does: radii for its own rounding, and the direction of
rounding in the products.

Certified norms leave the bound where it was. With `CERTIFIED=1` the replay reaches 15,540.1
bits at update 2,550, against 15,538.3 with the repeated squarings: 6.09 per update either
way. So the squarings already came within about the certificates' margin, `2⁻¹⁰`, of the
largest singular values, and the margins cost 1.8 bits over the run.

**Stored compactly, a norm certificate takes 5.3 times less room, and the update's data 3.7
times less: 61 MB, 154 GB over the run.** Written as 64-bit digits, the certificates made the
update's file 223 MB, 0.57 TB over 2,550 updates, about as much as the rest of the
certificate. Two facts about `W` cut it down:
- It is upper triangular, so only 136 of its 256 entries need storing.
- Its entries need only as many digits as keep the check within its tolerance. `certify.rs`
  rounds them to multiples of `2^g`, with `g = k' − 6 − ⌈log₂ s⌉`. That moves each entry of
  `WᵀW` by at most `2^(g−1)` times the sum of the 1-norms of two columns of `W`, each at most
  `4s`, plus `2^(2g+2)`. Both terms are at most `2^(k'−4)`, so the total stays within an
  eighth of the tolerance `2^k'`.

The entries then need about 22 bits, which `Cert::words` packs into a bit stream after one
word holding `s` and `k'`. The elaborator unpacks them into the same digits as before, so the
kernel's work is unchanged.

A certificate takes 48.6 words on average instead of 258. Against the matrices of
`jacobian.rs`, the largest residual among the update's 96,768 certificates uses 2.6% of its
tolerance. The kernel's own rounding fits in the rest: all 512 rows passed again, in 736 s of
kernel time.

**Computed in the kernel, the layers' matrices add 1% to its time and remove a quarter of
the data: 45 MB per update, 114 GB over the run.** With compact certificates the update's
file came to 60.6 MB, 118 KB per row:
- norm certificates, 62%;
- the four matrices of each layer, 28%;
- row bounds, 7%.

The four matrices are the Jacobians `(I − yyᵀ/16)/σ` of the layer's two normalizations, the
second times the gain `g`, and their curvatures against the cotangents `v`,
`(3c yyᵀ/16 − vyᵀ − yvᵀ − cI)/(16σ²)` with `c = y·v`. Each is a multiple of the identity
plus at most three outer products, and an outer product `u wᵀ` is one product of a 16×1 left
factor with a row. So a row now brings, for each normalization, `y`, `v` and `1/σ`: 33
numbers in place of 512 digits. `KronJac.lean` computes the rest:
- `c`, the trace of `yvᵀ`, gathered from its diagonal by one multiplication;
- with `γ = 1/(16σ²)`, the rows `(a/16) y`, `−γ y` and `−γ v + (3γc/16) y`, each from a
  one-row product, where `a` is `1/σ` or `g/σ`;
- `J = a I − y ((a/16) y)ᵀ` and `Q = v (−γ y)ᵀ + y (−γ v + (3γc/16) y)ᵀ − γ c I`, and their
  columns as left factors.

A matrix takes 0.88 ms of kernel time, about as much as one 16×16 product, and a row's 16
take 14 ms. All 512 rows pass, in 745 s of kernel time against 736 s with the matrices read
as data; the matrices account for 7 s of the difference. The rejection tests above include
the new inputs.

The update's file is now 44.9 MB, 87 KB per row:
- norm certificates, 84%;
- row bounds, 10%;
- everything else, 6%.

Like the matrices before them, the vectors are taken as given. A certificate replaying the
run would compute them in its forward and backward passes, which this benchmark does not
time.

**Coded by size and rounded against the exact residual, a certificate takes 28 words instead
of 48.6, and the update's data 29 MB, 74 GB over the run.** One width per certificate spends
the largest entry's bits on every entry of `W`. A width for each row does not help, since the
rows have similar maxima, but the sizes vary widely within a row, so a code whose length grows
with each entry's size does. An exponential-Golomb code is one: entry `u` with order `k`
takes `2⌊log₂(⌊u/2^k⌋ + 1)⌋ + 1 + k` bits.

The rounding was too careful too. The bound behind `g` holds for any matrix, and the exact
residual stayed within 1.0% of the tolerance on average, 2.6% at most. `certify.rs` now keeps
coarsening `W` while the exact residual, computed against the generator's matrix, stays within
half the tolerance. That is 5.4 bits coarser on average.

Bits per certificate on average over the update, for its stream after the word with `s`
and `k'`:

| Rounding of `W` | One width | A width per row | Exponential-Golomb, an order per row |
| --- | ---: | ---: | ---: |
| Within an eighth of the tolerance for any matrix | 3,042 | 3,083 | 2,390 |
| Within a quarter by the exact residual | 2,439 | 2,480 | 1,906 |
| Within half by the exact residual | 2,306 | 2,347 | 1,793 |

At half the tolerance, putting the diagonal in a group of its own lowers 1,793 to 1,711.
That is the code `Cert::words` writes: `g` in 7 bits, then the diagonal as one group, then
the entries right of the diagonal, row by row, as one group each. A group is its order in
5 bits and its entries in that code. For comparison, a Laplace distribution fitted to each
row would need 2,025 bits, and one order for the whole certificate 1,807.

The other half of the tolerance is room for the kernel's own rounding of the matrix. It
needs much less. With `W` coarsened until the exact residuals reach up to 0.9 of the
tolerance, all 512 rows of update 1,001 still pass: wherever a residual came near 0.9, the
kernel's rounding took less than the remaining tenth.

The kernel's work is unchanged: the elaborator decodes the stream into the same digits, and
the 512 rows pass in 738 s. The export takes 101 s instead of 80, for the residuals. The
update's file is now 28.9 MB. In row 0's 7,526 words:
- norm certificates, 77%;
- row bounds, 14%;
- everything else, 9%.

**Each factor of four in the margin above the norms saves 3.3 words per certificate, but it
loosens the bound, and the rest of the certificate grows by 6% of the savings at `2^-8` and
by 40 to 60% at `2^-4`.** `MARGIN_LOG2` sets the margin by which a certified norm exceeds
the largest singular value: `2^-10` unless set. A wider margin widens the gap between `s²`
and `σ²`, and the tolerance with it, so `W` can be coarser. It also loosens every norm, so
the bound grows. Each row below is one export of update 1,001 and one certified replay to
update 2,550:

| Margin | Words per certificate | Update 1,001 | Over the run | Bound at update 2,550 | Per update |
| --- | ---: | ---: | ---: | ---: | ---: |
| `2^-10` | 28.1 | 28.9 MB | 74 GB | 15,540.1 bits | 6.09 |
| `2^-8` | 24.8 | 26.4 MB | 67 GB | 15,550.4 bits | 6.10 |
| `2^-6` | 21.5 | 23.8 MB | 61 GB | 15,591.6 bits | 6.11 |
| `2^-4` | 18.0 | 21.1 MB | 54 GB | 15,751.7 bits | 6.18 |

Each factor of four saves about 3.3 words per certificate, 1.6 bits per entry of `W`. The bound,
by contrast, loosens four to five times more with each step: 10, 52 and 212 bits above the
current margin. All 512 rows of update 1,001 still pass at `2^-4`, in 736 s; the kernel's work
does not depend on the margin.

Those bits are not free. The rest of the certificate must carry the bound's precision, and
by the capri-nano scaling above it grows by roughly 40 to 60 MB of data and 0.04 CPU-hours for
each bit over the run. Against the certificates' savings:

| Margin | Certificates saved | Rest of the certificate added | Net data | Net CPU-hours |
| --- | ---: | ---: | ---: | ---: |
| `2^-8` | 6.5 GB | 0.4 to 0.6 GB | −6 GB | +0.4 |
| `2^-6` | 13.1 GB | 1.9 to 2.9 GB | −10 to −11 GB | +2.1 |
| `2^-4` | 19.9 GB | 7.8 to 12.1 GB | −8 to −12 GB | +8.8 |

At best that is 12 GB out of roughly 670 GB, the certificates' 74 GB plus the rest's 0.6 TB.
Both scalings are extrapolations, so these differences are rough. The margin is not worth
changing for size alone: the norm certificates are no longer where the data are. The
default stays `2^-10`.

## Reproduce

```sh
cargo test --release
THREADS=8 cargo run --release -- adamw runs/adamw-s11 11 anneal:40,400,0.02,0.03
SPLIT=11 cargo run --release -- excess 200 1 $(seq -f "runs/adamw-s11/epoch-%03g.txt" 255 400) > runs/adamw-s11-excess.csv
THREADS=16 cargo run --release -- adamw runs/adamw 17 anneal:20,200,0.2,0.01
START=f32 STORE=f32 FORWARD=bf16 THREADS=8 cargo run --release -- adamw runs/adamw-bf16 17 anneal:20,200,0.2,0.01
cargo run --release -- excess 200 1 $(seq -f "runs/adamw/epoch-%03g.txt" 152 200) > runs/adamw-excess.csv
WORKERS=20 cargo run --release -- search runs/search/w16-d4-ffn16-short.csv 11,17,23 \
  $(for e in "5 50" "10 100" "20 200" "40 400"; do set -- $e; for lr in 0.02 0.05 0.1 0.2; do
      for wd in 0.01 0.03; do echo anneal:$1,$2,$lr,$wd; done; done; done)
THREADS=4 cargo run --release -- gd runs/gd-eta3-wd0.000001 3 0.000001 60000 2000
THREADS=8 cargo run --release -- growth 11 anneal:40,400,0.02,0.03 1e-14 100 > runs/growth-s11.csv
THREADS=8 cargo run --release -- radius 11 anneal:40,400,0.02,0.03 50 4000 > runs/radius-s11.csv
BINDING=1 SCALES=1 cargo run --release -- radius 11 anneal:40,400,0.02,0.03 50 2550 2> runs/radius-s11-binding.txt
for e in 1e-7 1e-6 1e-5 1e-4 1e-3; do EPS=$e cargo run --release -- radius 11 anneal:40,400,0.02,0.03 50 2550; done
TIGHT=51,151,251,501,751,1001,1251,1501,1751,2001,2251,2501,2549 cargo run --release -- radius 11 anneal:40,400,0.02,0.03 500 2550 > runs/tight-s11.csv
JACOBIAN=1 TIGHT=51,151,251,501,751,1001,1251,1501,1751,2001,2251,2501,2549 cargo run --release -- radius 11 anneal:40,400,0.02,0.03 50 2550 > runs/jacobian-s11.csv
EXPORT=1001:512:runs/bound-1001.bin JACOBIAN=1 cargo run --release -- radius 11 anneal:40,400,0.02,0.03 500 1001
BOUND_DEBUG=runs/bound-1001-row0.bin EXPORT=1001:1:runs/bound-1001-one.bin JACOBIAN=1 \
  cargo run --release -- radius 11 anneal:40,400,0.02,0.03 500 1001
# The kernel: the self-test, the operations, rows 0 to 31 of update 1,001 and the parts of row 0.
# The 512 rows ran as 16 such files, rows 32j to 32j + 31, in parallel.
cat > runs/Check.lean <<'LEAN'
import CapriMicroBound.Micro
set_option maxHeartbeats 0
capri_bound_selftest
capri_bound_micro
capri_bound "experiments/capri_micro_endpoints/runs/bound-1001.bin" 0 32
capri_bound_parts "experiments/capri_micro_endpoints/runs/bound-1001.bin" "experiments/capri_micro_endpoints/runs/bound-1001-row0.bin" 0 1 2 3
LEAN
(cd ../.. && LAKE_ARTIFACT_CACHE=false lake build CapriMicroBound.Micro &&
  LAKE_ARTIFACT_CACHE=false lake env lean -DElab.async=false experiments/capri_micro_endpoints/runs/Check.lean)
# The second version: certified norms, the rows with their certificates, the operations and
# rows 0 to 31. The 512 rows ran as 16 such files, rows 32j to 32j + 31, in parallel.
CERTIFIED=1 JACOBIAN=1 cargo run --release -- radius 11 anneal:40,400,0.02,0.03 50 2550 > runs/jacobian-certified-s11.csv
EXPORT=1001:512:runs/kron-1001.bin CERTIFIED_EXPORT=1 JACOBIAN=1 cargo run --release -- radius 11 anneal:40,400,0.02,0.03 500 1001
cat > runs/KronCheck.lean <<'LEAN'
import CapriMicroBound.KronMicro
set_option maxHeartbeats 0
capri_kron_micro "experiments/capri_micro_endpoints/runs/kron-1001.bin"
capri_kron "experiments/capri_micro_endpoints/runs/kron-1001.bin" 0 32
LEAN
(cd ../.. && LAKE_ARTIFACT_CACHE=false lake build CapriMicroBound.KronMicro &&
  LAKE_ARTIFACT_CACHE=false lake env lean -DElab.async=false experiments/capri_micro_endpoints/runs/KronCheck.lean)
# The margin trade-off, for m in -8, -6 and -4; the kernel check as above, on the new file.
MARGIN_LOG2=$m EXPORT=1001:512:runs/kron-1001-m$m.bin CERTIFIED_EXPORT=1 JACOBIAN=1 cargo run --release -- radius 11 anneal:40,400,0.02,0.03 500 1001
MARGIN_LOG2=$m CERTIFIED=1 JACOBIAN=1 cargo run --release -- radius 11 anneal:40,400,0.02,0.03 50 2550 > runs/jacobian-certified-m$m.csv
```

`adamw` writes `log.csv` and the weights of each epoch from 140 on; `gd` writes `log.csv` and its
last weights; `search` writes its table and the weights of each run's first perfect epoch. The
runs are in `runs/` and are not committed.
