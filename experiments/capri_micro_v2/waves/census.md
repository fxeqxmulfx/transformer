# The census: which frequencies win, how many, and with whom

Question. Over 200 networks that differ only by their seed (weights, split, batches): how often does each
frequency `k = 1..48` win, how many win, do winners attract or avoid one another, and does a set that is bad for
the clock learn later or change?

## What must hold (derived)

For `m` coprime to 96 the power map `x → x^m`, `0 → 0` permutes the 97 numbers and maps the table onto itself,
since `(a/b)^m = a^m / b^m`. The three roles read one number table, so the map is a permutation of its rows.
The rows start as independent draws of one Gaussian, the split is a uniform draw of half of the cells and the
batches are uniform draws, so the law of the whole training run is unchanged by this permutation. It sends
frequency `k` to `m k mod 96`, folded to `1..48`. Therefore, whatever the dynamics,

- `P(the winners are S) = P(the winners are m S)` for every set `S`: frequencies of one `gcd(k, 96)` win equally
  often, and a pair wins as often as every pair of its orbit under the 16 maps `m` (up to sign). There are 11
  classes: gcd 1 (16 frequencies), 2 (8), 3 (8), 4 (4), 6 (4), 8 (2), 12 (2), and 16, 24, 32, 48 alone.
- The symmetry says nothing about frequencies of different classes. To second order in the activation
  all of `1..47` are alike too: `sum cos²` over the 96 numbers is 48 for each. What tells the classes apart is
  aliasing in the higher orders (the character of `k` has `96 / gcd` values, so its wave number `96 / gcd − 1` is
  its own conjugate again) and the rivals a wave cannot tell from the answer (`gcd − 1` of 95).
- 48 is different already at second order: its wave is a sign, it has one coefficient in place of two (half
  the power in random rows), its phase cannot turn, and a unit's product is `ABC/2` in place of `ABC/8`.

## Predictions, written before any set of winners was read

A frequency *wins* if it holds at least 5% of the units' strength (`main` of `waves`) at epoch 300. Second
definition, as a check: at least twice the even share, `2/48`, of the power of the rows.

1. Within the classes the wins are uniform: chi square over the 37 degrees of freedom has p > 0.01 (this is a
   check of the pipeline, since it is derived).
2. The classes gcd 1, 2, 3, 4, 6, 8, 12 win at rates within 20% of one another.
3. 48 wins less than half as often as the frequencies of gcd 1; 32 about 0.6 times, 24 about 0.7 times and 16 about
   0.8 times as often.
4. A network has 9 winners on average, and the count is much narrower than the binomial of independent
   frequencies: its variance is at most 0.3 of `48 p (1 − p)`.
5. No orbit of pairs departs from the null (sets redrawn with the count of each network and the wins of
   each frequency kept, by swaps) after correction for all orbits by the largest |z|. The named relations, `2k`, `3k`,
   `48 − k` and `k1 ± k2 ± k3 = 0`, stay within 15% of the null's count.
6. The sets are not chosen for the clock: the least gap `min_t sum_k (1 − cos(2 pi k t / 96)) / count` has a median
   percentile between 45 and 60 among random sets of the same size and class weights.
7. A small gap means learning later: Spearman correlation about −0.3 between the gap at epoch 100 and the epoch at which
   90% of the held-out cells are right.
8. Between epochs 100 and 300 most networks change at least one frequency, about 1.5 changes each. Frequencies that
   enter raise the least gap more than a random newcomer would: median percentile about 60. After 300 epochs networks with a small gap change
   their set more often than those with a large gap.

## After the first 40 networks (seeds 1001 to 1040), before the other 160 were read

The pilot refuted prediction 3 in its strongest part: 48 won in 55% of the networks, 4 times as often as another
frequency. It also refuted 4 (6.1 winners at epoch 300, not 9). It hinted that triples with `k1 ± k2 ± k3 = 0`
are avoided (21 against 35.1). One slip of the design: the rows' power holds a large constant, so the second definition of a
winner is `2/48` of the power that is *not* in the constant. This was changed before the census was run.

What could be behind both, derived now and to be tested on the 160 fresh networks:

- **48.** In one unit with the rows at rest and an even softmax, the waves of `k` grow at a pace times their
  product. For 48 the pace is `ABC/2` against `ABC/8`, but the sign wave holds half the power in random rows;
  `pace × rms` comes out equal. What differs is the shape: the sign wave is one real Gaussian (longer tail) with no phase
  to turn. Integrated from random weights (`unit_race`, 60,000 units) a unit ends at 48 1.5 times (1.38 to 1.59) as often as at another
  given frequency.
- **Resonance.** Let the clock's logit at offset `t` be `z_t = Σ_k D_k cos(2πkt/96)`. The cross-entropy is
  `log Σ_t exp z_t − z_0`. Adding a little of wave `k` lowers it at the rate `1 − Σ_t p_t cos(2πkt/96)`, `p` the softmax: call this
  the *pressure* on `k`. Expanded in the amplitudes, the loss less `log 96` is
  `−Σ D + Σ D²/4 + (1/4) Σ D_i D_j D_l` over triples `k_i ± k_j ± k_l = 0 mod 96`, `+ D_k² D_2k / 8` over doublings,
  `+ D_32³/24`, with `D_48²/2` in place of `D_48²/4`. The pairs do not meet at second order; the first term that couples different waves is the
  triple that adds to zero, and it is a penalty: three such waves agree at other offsets too. So the loss itself makes
  winners avoid sums, `k` with `2k` half as strongly, and 32 (`32 + 32 + 32 = 0`) avoids itself; `k` and `48 − k` avoid each other when 48 is there
  (`k + (48 − k) + 48 = 96`). While the softmax is even (early) there is no coupling.

Predictions for seeds 1041 to 1200:

9. 48 wins in 40% to 70% of the networks, 3 to 5 times as often as a frequency of gcd 1. At epochs 45 to 70, before the rows have
   chosen, it holds 1.2 to 1.9 times as many units as another frequency.
10. `k1 + k2 + k3 = 0` is found 0.5 to 0.8 times as often as in the null, z at most −3; `k` and `2k` 0.75 to 0.95 times; `k` and `48 − k` 0.4 to 0.85 times;
    `k` and `3k`, `k1 + k2 = 2 k3` within 10%.
11. 32 wins less often than gcd 1: 0.3 to 0.9 times.
12. Within a network, among the 24 largest frequencies at epoch 100 or 150, the pressure (read from the softmax on the training
    cells) goes with the growth of the drive up to the next saved epoch at a fixed present drive: mean partial rank
    correlation at least +0.15; with the pressure of another network in its place, between −0.05 and +0.05. At epoch 45 there is none.
13. The mean percentile of the least gap among random sets lies between 0.6 and 0.75.

Two interventions, predicted before they were run. (Seen on the pilot by then: 48 never wins before epoch 45, wins 7.5% at 45, 30% at 100, 55% at 300;
and the units hold 48 1.3 to 2.0 times as often as another frequency at epochs 45 to 100, as 9 says. On the pilot the pressure had no positive relation with growth at
45 to 100, against 12, and +0.35 from 150 to 200.)

14. *Continuing.* The 12 networks with the smallest and the 12 with the largest least gap at epoch 300, continued to 1200 (`resume`): the first make at least twice as
    many clear changes of their set as the second, and the median epoch of the first full score is at least 1.5 times as late.
15. *Another group.* If 48 wins because its character is real (one Gaussian, no phase) and not because of its place among the frequencies, then on the table of
    `Z/2 × Z/48`, which has three real characters and 46 pairs of complex ones, each of the three wins in at least 35% of the networks at epoch 300,
    and together at least 2.5 times as often as a complex one, instead of 48 alone.

After 120 networks (80 of them fresh, which confirm 9 and 10: the triples 0.60 of the null, z −3.98), before the time course of the triples was read:

16. The penalty on triples needs a softmax that is no longer even, so it acts late. `k1 + k2 + k3 = 0` is found 0.85 to 1.15 times as often as in the null at epochs
    45 and 70 and at most 0.75 times at 200 and 300. And it acts by removal: of the triples of winners at epoch 100 that add to zero, all three members are still
    winners at 300 at most 0.75 times as often as for the other triples of the same networks.
17. The pressure of 12 contains the wave's own saturation (`−D_k/2`), which measures its size again. Taken with the own wave removed from the logits (*cross pressure*, the
    pull of the others alone) it goes with growth at a fixed present drive from epoch 100 to 150 by at least +0.10, and from 45 to 70 by less than 0.05 in size.

## Results

All 200 networks (seeds 1001 to 1200), 5% mark at epoch 300 unless said otherwise. The first version of this section had 180 (1061 to 1080 were not trained yet); no number moved by more than its error. The
predictions from 9 on are judged on the 160 networks they were written for (1041 to 1200). A review corrected several claims; what was withdrawn is listed under "After the review".

**TL;DR.** The start decides which waves run; the one softmax they share decides which of them can win together. Frequencies of one class win equally often, as the power maps demand, and the winners are independent of one
another up to epoch 100. Then the softmax stops being even, and each wave is pulled only as hard as the others leave wrong answers standing. A wave that is nearly in step with the rest at their nearest wrong answer is pulled weakly and falls behind.
That predicts numbers without a fitted constant: within a network the pull on a winner in its own set orders the heights (rank correlation +0.38 ± 0.03, among random companions +0.05 ± 0.03), and of six planted waves the one with the weakest pull is
most often the one that is lost (seen after the fact). So the final sets have a wide least gap and hold 0.60 of the sums `k1 ± k2 ± k3 = 0` that chance would give. **A sum by itself does not cost a wave:** three sums planted in a set with a wide gap lose nothing (+0.05 ± 0.09).
One frequency is special: 48, the quadratic character, is present in half of the networks, four times as often as any other, but as a weak wave. That comes with its character being real: on the table of `Z/2 × Z/48` each of the three
real characters is present as often. How many win, and which run in front at epoch 100, is not explained here.

How often a frequency wins:

| gcd(k, 96) | frequencies | wins | standard error | against gcd 1 |
|---|---|---|---|---|
| 1 | 16 | 0.128 | 0.005 | 1 |
| 2 | 8 | 0.114 | 0.007 | 0.89 |
| 3 | 8 | 0.118 | 0.008 | 0.92 |
| 4 | 4 | 0.134 | 0.012 | 1.04 |
| 6 | 4 | 0.117 | 0.011 | 0.91 |
| 8 | 2 | 0.100 | 0.015 | 0.78 |
| 12 | 2 | 0.105 | 0.016 | 0.82 |
| 16 | 1 | 0.105 | 0.022 | 0.82 |
| 24 | 1 | 0.105 | 0.022 | 0.82 |
| 32 | 1 | 0.090 | 0.020 | 0.70 |
| **48** | 1 | **0.520** | 0.035 | **4.05** |

Within the classes chi square is 24.0, under random power maps 32.3 (24.0 to 43.1), p 0.90. No single class but 48 is significant, but a single class is a weak test: its standard error is near 20% for 16, 24 and
32. Pooled, the frequencies with few values (gcd 8 and more) win 142 times where even draws from `1..=47` give 167.7: 0.85, z −2.3, and 0.81 to 0.87 at every mark from 3% to 12%. The cut at 8 was chosen by the reviewer after
seeing the table, in the direction that predictions 3 and 11 name. So it is a likely, small effect, not an established one.

**48 is present often, but weak.** What "four times" means depends on the mark:

| mark (share of the units' strength) | 3% | 4% | 5% | 6% | 8% | 10% | 12% |
|---|---|---|---|---|---|---|---|
| 48 holds it | 0.575 | 0.550 | 0.520 | 0.435 | 0.135 | 0.015 | 0 |
| another frequency does | 0.152 | 0.132 | 0.120 | 0.110 | 0.099 | 0.088 | 0.077 |
| ratio | 3.8 | 4.2 | 4.3 | 4.0 | 1.4 | 0.2 | 0 |

When it wins its median share is 0.072, that of another winner 0.146. Through training it wins 9, 27, 61, 96, 103, 104 times at epochs 45, 70, 100, 150, 200, 300, another frequency 18, 21, 22, 22, 23, 24 times: it
overtakes between 45 and 70. It is learnt early: at epoch 100 it is the highest wave in the mean logits in 54 of 200 networks (57 on held-out cells; chance 4), so those learn first of all whether `a/b` is a square; at 300 in none.
Units whose three waves peak at 48, over those of a frequency of gcd 1: 1.22 (0.20) at 45, 1.96 (0.24) at 70, 2.28 (0.21) at 100, 1.03 (0.07) at 300. The unit race gives 1.5, for **gradient flow** with the rows at rest, while the
training is AdamW; the reviewer's own integration gives 1.4 to 1.9 according to when the race is read, and 1.2 to 1.9 with every role's step scaled to one length. So the race accounts for a factor below 2 in units, not
for a presence in half of the networks. Which consequence of being real matters (no phase, one dimension in the rows, a clock term of `ABC/2`) is not told apart by any test here.

**The count.** Mean 6.14, deviation 1.10, range 4 to 11. The first version compared its variance with that of independent frequencies (0.23). That is the wrong null: a winner is 5% *of a total*, so shares that add to one hold the
count narrow by themselves. With each frequency's shares dealt between the networks and scaled back to one, the ratio is 0.98, 1.09, 1.13, 0.98, 0.70, 0.59 at epochs 45, 70, 100, 150, 200, 300 (the null's deviation is about 0.1 of it).
So there is no narrowing beyond the fixed total before epoch 200, and a moderate one after.

Winners early and late: of the frequencies above 5% at epoch 5, 0.56 are winners at 300, of those at epoch 100, 0.76; by chance 0.13. That is a correlation; what the start causes is the business of other tracks.

Triples of winners with `k1 ± k2 ± k3 = 0`, against sets exchanged between networks (each count and each frequency's wins kept):

| epoch | seen | expected | ratio | z | with 48 among them | percentile of the least gap (chance 0.500, deviation 0.020) |
|---|---|---|---|---|---|---|
| 30 | 46 | 51.2 | 0.90 | −0.8 | 0 / 0.1 | 0.488 |
| 45 | 71 | 74.8 | 0.95 | −0.5 | 1 / 1.2 | 0.498 |
| 70 | 114 | 119.4 | 0.95 | −0.6 | 3 / 4.9 | 0.501 |
| 100 | 155 | 152.5 | 1.02 | +0.2 | 12 / 13.1 | 0.475 |
| 150 | 134 | 158.6 | 0.85 | −2.3 | 8 / 21.2 | 0.545 |
| 200 | 107 | 169.2 | 0.63 | −5.5 | 8 / 23.9 | 0.632 |
| 300 | 113 | 188.9 | **0.60** | **−6.3** | 7 / 26.1 (0.27) | 0.671 |

- A second null (each network's count and its 48 kept, the others even among `1..=47`) gives the same: 0.60, z −6.4. The reviewer finds it under five more definitions of a winner (0.33 to 0.75, z −5.8 to −7.7).
- With 48 the triple is `k, 48 − k, 48`; its term in the loss is `D D D / 2`, twice that of another triple. The cleanest sign in the natural networks that company is what counts: where 48 wins, the pairs `k`, `48 − k` are found 7 times against 27.8 (0.25, z −4.5);
  where it does not, 35 against 30.1 (1.16, z +1.0). The same pairs are avoided only in the company of the third wave.
- Corrected for all relations tested (largest |z|), at 300: the zero triples p 0.0005, four waves that add to zero 0.84 (p 0.004; next order of the same expansion, `+D D D D / 8`), `k` and `2k` 0.87 (p 0.68),
  `k` and `3k` 0.96, `k1 + k2 = 2 k3` 0.92, `k` and `k + 24` or `k + 32` 1.06 and 0.96.
- The sets are wide beyond the missing triples: networks without a zero triple, among random sets without one, stand at 0.638 (0.023, 121 networks) for the least gap at 300.
- **Most of the deficit is the gap.** Against random sets of the same count, the same 48 and nearly the same least gap (the nearest 100 of 4000 draws) the sums stand at 0.84 (113 against 135.2, z −2.6), those with 48 at 0.43 (7 against
  16.4, z −2.6). So of the 75 missing sums about 53 go with the wider gap and 22 are missing beyond it. This splits a count; the gap is not a separate cause.
- Among 110 orbits of pairs `k` with `36k` is found too often (59 against 38.1, z +4.1, corrected p 0.0095). But the excess sits in the 140 networks in which it was found (46 against 28.2); the other 60 show none (13 against 12.1).
  Not a finding until fresh networks show it.

**Where the missing triples were.** The first version said "they go by removal". The reviewer split the zero triples at 300 by how many of the three had won at 100, against sets whose survivors and newcomers are drawn anew, and found that
most of the missing ones would have needed a newcomer. I find the same, and also that the split is made by the mark:

| of the triples missing at 300 | mark 5% at epoch 100 (5.5 waves a network hold it) | mark 2.5% (12.9 waves) |
|---|---|---|
| all three held the mark at 100 | 23% (30 seen, 45.4 expected, z −3.4) | 79% (93 seen, 145.7 expected, z −5.1) |
| at least one did not | 77% (83 seen, 135.3 expected, z −5.1) | 21% (20 seen, 33.8 expected, z −2.8) |

Of the 1229 winners at 300, 823 had won at 100 but 1156 held 2.5% then. So the "newcomers" are mostly waves already running just under the mark. What stands: of about 13 waves in the race at epoch 100, 6 win, and those that would
complete a sum are passed over, whether they stood just above the 5% line or just below it. Neither "removal of winners" nor "barring of strangers" describes it. (The reviewer's measure a member: being in a zero triple raises
the chance of leaving, at a fixed rank of size, by 0.052 ± 0.030 from 100 to 300 and by 0.082 ± 0.024 from 150.)

**The pull of the loss and who grows** (mean rank correlation within a network over its 24 largest frequencies, standard error 0.013 to 0.019):

| from | to | pressure, fixed size | cross pressure (own wave taken out), fixed size | the same at a fixed size, height, alignment and row share | and with another network's pull |
|---|---|---|---|---|---|
| 45 | 70 | −0.12 | +0.02 | −0.02 | +0.02 |
| 70 | 100 | −0.10 | +0.09 | +0.03 | −0.04 |
| 100 | 150 | +0.01 | +0.20 | **+0.13** | −0.02 |
| 150 | 200 | +0.40 | +0.39 | **+0.36** | +0.01 |
| 200 | 300 | +0.33 | +0.25 | **+0.21** | −0.01 |

So the pull of the others goes with later growth from epoch 100 on, not before: the +0.09 from 70 to 100 is gone once height, alignment and row share are held too.

**The pull in the set orders the heights.** Take the winners of a network as equally high waves (height 1) and nothing else. The pull `1 − Σ_t p_t cos(2πkt/96)` of their common softmax on each of them goes with its measured height at 300 by a rank
correlation of +0.380 (0.027) within a network (198 networks with at least four winners beside 48; +0.343 and +0.359 for heights 0.5 and 2). For the same wave among random companions it is +0.048 (0.034), for a random set +0.037 (0.030; +0.021 in a first run with other draws). So what
counts is the company and not the frequency. This is a correlation in untouched networks; the intervention is under "Planted sums".

**Gap, count and learning.** The gap at epoch 100 goes with the epoch of 90% held out by −0.17, at a fixed count of winners by +0.05; the count goes with it by −0.29 (p 0.0005). These are correlations over untouched networks.
The intervention below speaks otherwise: a planted set with a narrow gap (and a doubling) learns 40 to 60 epochs later than two sets with a wide one.

**Newcomers fit the gap of those that stay.** Sets change: 194 of 200 between epochs 100 and 300, with 99 clear arrivals and 239 clear departures (less than 2.5% of the size on the other side). The first version said the newcomers are not chosen for
the gap, because their mean percentile was 0.51 among all that could enter. That scored them against the set of epoch 100, which still holds waves about to leave. Against the other winners of the *final* set a clear newcomer other than
48 stands at 0.620 (z +3.1), and all newcomers of a network together at 0.638 (0.019, 169 networks); the survivors reach 0.560 (0.021). Only 48 joins without regard to the gap (0.44).

## The predictions

9 to 13, 16 and 17 are judged on the 160 networks 1041 to 1200.

| | held | what came |
|---|---|---|
| 1 classes uniform | yes | p 0.90 |
| 2 gcd 1 to 12 within 20% | mostly | 0.78 to 1.04 of gcd 1; gcd 8 just outside |
| 3 48 below half, 32, 24, 16 lower | **no** | 48 at 4.05 times; 32, 24, 16 at 0.70, 0.82, 0.82, none significant alone |
| 4 nine winners, variance at most 0.3 | partly | 6.1 winners; ratio 0.23, but against the wrong null (28) |
| 5 no orbit of pairs, relations within 15% | **no** | the triples 0.60; one orbit at p 0.0095, not seen in the networks outside its discovery |
| 6 gap percentile 45 to 60 | **no** at 300 | 0.671 (median 0.704); it holds up to epoch 150 |
| 7 small gap learns later | **no** | nothing at a fixed count |
| 8 changes | partly | 1.7 clear changes a network; newcomers at 0.62 as foretold, once they are scored against the final set and 48 is left out; the last part: see 14 |
| 9 48 on fresh networks | partly | 51.2%, 4.0 times; units 1.20 at 45 and 2.01 at 70 (1.2 to 1.9 foretold) |
| 10 relations | mostly | triples 0.60, z −5.8; `2k` 0.89; `48 − k` 0.79; `3k` 0.95; `2 k3` 0.91 |
| 11 32 at 0.3 to 0.9 | yes, but weak | 0.73; not told from 1 |
| 12 pressure | **no** at 100, yes at 150 | +0.02, +0.41 |
| 13 gap percentile 0.6 to 0.75 | yes | 0.666 |
| 14 small gaps change more, learn later | yes | 3.7 against 1.2 changes; first full score 1.6 times or more as late (p 0.07); gap and count are confounded |
| 15 every real character of `Z/2 × Z/48` wins like 48 | yes | 17, 17, 13 of 30; 4.8 times a complex one |
| 16 the sums go late | yes, but | 1.04 and 0.94 at 45 and 70; 0.66 and 0.60 at 200 and 300; the part on survival (0.49 on 140 networks) holds, but it is not evidence that removal is the way: see "Where the missing triples were" |
| 17 cross pressure | yes | +0.205 at 100, +0.023 at 45 |
| 18 a shared softmax alone loses the sums | yes, new control | 0.65 against 0.92 to 1.01 with wrong labels; gap 0.619 against 0.504 to 0.524 |
| 19 the flow names the winners better | **no** | +0.003 (0.006) |
| 20 narrow less free −0.2 to −0.7 planted winners, p < 0.01 | yes | −0.55 (0.15), p 0.006 |
| 21 wide less free −0.1 to −0.5 | **no** | +0.05 (0.09): sums at the same gap cost nothing |
| 22 the arms alike at 100 within 0.15 | partly | wide +0.05; narrow −0.25 (0.19) against `free`, −0.30 (0.13) against `sums-wide` |
| 23 at least 70% of the lost waves of gcd 1 | yes, for another reason | 12 of 16, but 8 of them are the one wave 17 |
| 24 narrow later by 20 to 50 epochs, wide by 5 to 25 | first yes, second **no** | +39.5, 18 of 20; −18, *earlier* in 20 of 20 |
| 25 narrow 80 to 220 cells below, wide 20 to 120 | first yes, second **no** | −150, 17 of 20; +145, *above* in 20 of 20 |
| 34 share of the strength in planted waves | **no** | 1.00 in every arm: a measure that cannot move here |
| 35 sums at the same least gap 0.70 to 0.85, z at most −2.5 | yes, at both edges | 0.84, z −2.6 |
| 36 the pull in the own set orders the heights, +0.2 to +0.5 | yes | +0.380 (0.027); random set +0.037 (0.030) |
| 37 among random companions 0 to +0.10 | yes | +0.048 (0.034) |
| the median winner 1.5 to 3 times as high on the training cells at 100 | **no** | 5 times: 0.220 against 0.041 |
| 26 the flow from held-out heights loses the sums as well (0.55 to 0.8) | **no** | 0.87, z −2.0 |
| 27 and names 0.02 more of the winners | **no** | 0.054 (0.011) fewer |
| 28 the count against dealt shares: 1.0 to 1.25 at 100, 0.5 to 0.7 at 300 | yes | 1.13, 0.59 |
| 29 gcd 8 and more at 0.80 to 0.90, z −1.8 to −2.8 | yes | 0.85, z −2.3 |
| 30 at most 35% of the missing triples had three winners at 100 | yes | 23%; but 79% at the 2.5% mark |
| 31 clear newcomers against the final set at 0.58 to 0.68 | partly | 0.620 without 48, 0.546 with it |
| 32 wrong labels keep 0.9 to 1.05 of the sums | yes | 0.92, 0.99, 1.01, 0.98 |
| 33 cross pressure with all held: 0 from 70, +0.08 to +0.15 from 100 | yes | +0.027 (0.017), +0.128 (0.017) |

Predictions 1 to 8 were written before any winner was read, 9 to 15 after the pilot of 40 networks, 16 and 17 after the interim table of 120, 18 and 19 before the flow was run, 20 to 27 after the review and before the planted runs and any
reading of held-out heights, 28 to 33 before `census checks` was run, but with the reviewer's numbers known: they test whether his numbers come back in another reader, not whether I can foretell them. 34 was written when the 60 planted networks were trained
and before their report was read, 35 and 36 after that report, 37 after 35 and 36 were read and before its own run.

One change after the first look: the drive-weighed gap counted 48 at a quarter of its clock amplitude; corrected, its percentile at 300 is 0.828 instead of 0.836 (140 networks). I had also drawn the interim table of
80 fresh networks before 14 to 17 were written; it held the pressures of 12 but not the time course of the triples or the cross pressure.

## A flow of 48 numbers

Written before it was run. Keep of a network at epoch 100 only the heights `D_k` of its 48 waves in the mean logits, and let each grow as three equal factors `D = κ x³` do under the pull of the
loss, `x' = κ x² (1 − Σ_t p_t cos(2πkt/96))`, `p` the softmax of `Σ D_k cos(2πkt/96)`, `κ = 1` and `√2` at 48. Nothing is fitted: the flow stops when `Σ D` is the network's own at epoch 300, and the winners
are its `n` largest `D / κ`, `n` the network's own count. The control is the same flow with every wave pulled by its own softmax alone.

18. The sets of the flow hold `k1 + k2 + k3 = 0` 0.45 to 0.8 times as often as exchanged sets, those of the control 0.9 to 1.15 times, as the heights at epoch 100 do. The least gap: percentile 0.6 to 0.75 against
    0.45 to 0.55.
19. The flow names more of the winners at 300 than the largest heights at epoch 100 do (about 0.75), by at least 0.03, and more than the control.

| 200 networks, epoch 100 to 300 | share of the real winners | zero triples: seen / expected | z | percentile of the least gap | wins of 48 |
|---|---|---|---|---|---|
| the network | 1 | 113 / 189.1 = 0.60 | −6.5 | 0.669 | 104 |
| the largest heights at epoch 100 | 0.820 | 183 / 199.1 = 0.92 | −1.3 | 0.523 | 64 |
| the flow under the shared softmax | 0.823 | 131 / 200.4 = **0.65** | −5.9 | 0.619 | 58 |
| the same flow, the frequencies `1..=47` dealt to the wrong waves, four deals | 0.783 to 0.795 | **0.92, 0.99, 1.01, 0.98** | −1.3 to +0.2 | 0.504 to 0.524 | 55 to 60 |
| the largest *held-out* heights at epoch 100 | 0.789 | 184 / 188.6 = 0.98 | −0.4 | 0.515 | 104 |
| the flow from the held-out heights | 0.769 | 163 / 186.5 = 0.87 | −2.0 | 0.568 | 113 |

**The control was empty and is replaced.** The first version compared with the same flow in which every wave feels only its own softmax (0.91). There every wave obeys one and the same one-dimensional equation, so the order of the heights cannot
change at all (48 apart) and the "control" hands back the starting set. The control now is the same flow under the same shared softmax with the frequencies dealt to the wrong waves: only the arithmetic is broken, and the sums stay.

18 holds with it: the 48 heights of the training cells, with no fitted constant, lose the sums because of their arithmetic. **Two numbers of each network's end are given to the flow**: the sum of its heights at 300, at which the flow stops, and its count of
winners. The flow also gives up the right waves: of the 120 leaders at epoch 100 that it drops, 0.59 are no winners at 300; of all leaders of these networks 0.20, of the next one in height 0.20. The reviewer finds the loss of the sums under two
other growth laws (0.75 for a rate that does not depend on the height, 0.71 for one proportional to it).

19 fails: the flow names no more winners than the largest heights do (+0.003, standard error 0.006); four in five winners are plain in the heights at epoch 100, and which others come is not told by this. The flow also gives 48 too few
wins (58 against 104): the late arrivals of 48 are not in it.

**Heights at epoch 100 are partly the answers of the training cells.** The reviewer noticed that about half of a wave's height, read on training cells, is fitted to the training half. It is more: the median winner other than 48 stands at 0.220 there and at 0.041 on held-out
cells (0.105 and −0.015 at epoch 70; 4.51 and 4.31 at 300; for 48 at epoch 100 1.77 and 1.66). But this part has a simple shape. A cell answered by heart has a spike at offset 0, and a spike holds every wave at one height, `2 s / 96` for a spike of `s`, and
`s / 96` for 48. So it is seen: the difference of the two heights at epoch 100 is 0.135 a wave, with a spread of 0.032 between the 47 waves of a network, and 0.61 of it at 48 (0.5 by the spike; 200 networks). It lifts all waves together and hardly moves their
order; the true clock at that time is small, with a spread of 0.074.

Still, 26 and 27 fail: from held-out heights the flow loses only 13% of the sums (z −2.0) and names fewer winners. A likely reason, not tested: 87% of these heights (26% of those of the winners) are negative and are set to the floor of the flow, so the order it starts from
is poorer. So the flow is evidence for the heights *on the training cells*, which are those the loss sees, and not for the clock alone.

`$B census flow $R/census/checks/waves-200.csv $R/census/checks/pull-200.csv 100 300`

## Planted sums (written after a review, before the runs)

A reviewer trained 11 pairs of networks with six waves of the starting table doubled: 5, 17, 29, 22, 34, 46, which hold three sums (and one doubling), or 5, 17, 29, 2, 14, 26, which hold
none. The exchange of 22, 34, 46 with 2, 14, 26 (all of gcd 2) leaves the law of the start as it is, so only the arithmetic differs. Planted waves that still win at 300: 5.27 against 5.73
(p 0.06). I read two more things off his files, which he did not report: with the sums fewer held-out cells are right at 300 in 11 of 11 pairs (median −183 of 4656) and 90% is reached later in 11 of 11 (median +37
epochs). That speaks against my "a small gap does not delay learning". But these two sets also differ in their least gap, 0.200 against 0.317. So three arms, 20 fresh networks each (seeds 3012 to 3031 of
`data::initial`), the same six random coefficients doubled in each:

| arm | planted | sums | doublings | least gap | loss of six equal waves of height 1, of height 2 |
|---|---|---|---|---|---|
| `sums-narrow` | 5 17 29 22 34 46 | 3 | 1 | 0.200 | 0.886, 0.224 |
| `sums-wide` | 5 17 19 22 2 14 | 3 | 0 | 0.317 | 0.705, 0.072 |
| `free` | 5 17 29 26 2 14 | 0 | 0 | 0.317 | 0.578, 0.051 |

In both arms with sums each wave of gcd 1 sits in two sums and each of gcd 2 in one. All frequencies of a class are alike by the power maps, so a difference between the arms is caused by the arithmetic of the set. Predicted:

20. Planted winners at 300, `sums-narrow` less `free`: −0.2 to −0.7 on average, sign-flip p < 0.01.
21. `sums-wide` less `free`: −0.1 to −0.5. If only the least gap counted it would be 0, if only the cubic term did, nearly the number of 20.
22. At epoch 100 the arms hold the same number of planted winners within 0.15.
23. At least 70% of the planted waves that are lost in the arms with sums are of gcd 1, those with two sums each.
24. `sums-narrow` reaches 90% held out later than `free` in at least 17 of 20 networks, by a median of 20 to 50 epochs; `sums-wide` later than `free` by a median of 5 to 25.
25. Held-out cells right at 300: `sums-narrow` below `free` in at least 17 of 20, by a median of 80 to 220; `sums-wide` below `free` by 20 to 120.

Added when the 60 networks had been trained and before their report was read (seen by then: the last held-out scores of five networks of `sums-wide` and of two of
`free`, 3027 and 3031, in which `sums-wide` is ahead by 118 and 139 cells, against 25; and that one network of `sums-narrow`, 3024, does not reach 90% by epoch 300; it counts as 301):

34. A graded measure beside the winners, the share of the units' strength that the six planted waves hold at 300: `sums-narrow` less `free` −0.02 to −0.10, `sums-wide` less `free` −0.01 to −0.08.

Written after the report of the 60 networks and before anything below was computed. The report refutes 21: `sums-wide` holds as many sums as `sums-narrow` and loses nothing (+0.05 ± 0.09 planted winners against `free`). So a sum by itself
does not cost a wave; what does is seen in the full softmax. For six *equal* waves of height 1 the pull `1 − Σ_t p_t cos(2πkt/96)` is weakest at 17 in `sums-narrow` (0.117, against 0.206 to 0.301), and 17 is the wave that is lost there. I saw this
pull and the mean heights by arm in one table, so on the planted networks it is an explanation after the fact. Two readings of the 200 natural networks test it, both at epoch 300:

35. If the natural networks avoided sums only because sums narrow the gap, the zero triples would be as frequent as in random sets *of the same least gap*. I expect part of the deficit to go and part to stay: 0.70 to 0.85 of that null (0.60 without holding the gap),
    z at most −2.5.
36. The pull of a winner in its own set, all winners taken equally high (height 1), goes with its measured height among the winners of that network (48 left out, networks with at least four others): mean rank correlation within a network +0.2 to +0.5; for the pull in
    a random set of the same count, −0.05 to +0.05.

(35 and 36 came back as 0.84, z −2.6, and +0.38 against +0.02. Then one control more, written before it was run, since a random set also changes *which* wave is read:)

37. The pull on the same winner, but among random companions in place of its own: 0 to +0.10. If it were as large as 36, the heights would go with the frequency and not with its company.

The review also found that part of a wave's height at epoch 100, read on the training cells, is fitted to the training half. Heights on held-out cells are read now as well. Predicted: the median winner is 1.5 to 3 times
as high on the training cells at epoch 100; (26) the flow from the held-out heights loses the sums as well (0.55 to 0.8 of the null) and (27) names at least 0.02 more of the winners than the flow from the
heights on training cells.

### What the 60 networks did

| means over 20 networks | planted winners at 100 | at 150 | at 300 | planted waves with 5% of the summed heights at 300 | first epoch with 90% held out | held-out cells right at 300 |
|---|---|---|---|---|---|---|
| `sums-narrow` | 5.55 | 5.45 | 5.30 | 4.85 | 178 (median 160) | 4268 |
| `sums-wide` | 5.85 | 5.85 | 5.90 | 5.75 | 100 (98) | 4568 |
| `free` | 5.80 | 5.80 | 5.85 | 5.75 | 119 (119) | 4416 |
| narrow less free | −0.25 (0.19) | −0.35 (0.17) | **−0.55 (0.15)**, p 0.006 | −0.90 (0.14), p 0.0001 | +59 (13), later in 18 of 20 | −148 (27), fewer in 17 of 20 |
| wide less free | +0.05 (0.11) | +0.05 (0.11) | **+0.05 (0.09)**, p 1 | 0.00 (0.10) | **−19 (2), earlier in 20 of 20** | **+152 (17), more in 20 of 20** |

(Standard errors over networks in brackets, p by free signs. No wave outside the planted six wins in any of the 60, so 34, the share of the strength in planted waves, is 1.00 in every arm and says nothing.)

- **The company of a wave decides how far it gets, and this is an intervention.** The waves 5, 17 and 29 have the same first coefficients in `sums-narrow` and `free`, and the networks the same split and batches. With 22, 34, 46 beside it 17 ends at a height of 1.64, with 26, 2, 14 at 4.44: −2.80 (0.33),
  lower in 20 of 20 networks, and −1.91 (0.21), 20 of 20, already at epoch 100. In the same exchange 5 and 29 end *higher*, by 1.99 (0.43) and 3.40 (0.59).
- **It is not the number of sums.** `sums-wide` holds three sums like `sums-narrow` and loses nothing. So the reviewer's result, that planted sums cost waves (5.27 against 5.73 in 11 pairs; with mine, on the same two sets, 16 of the 17 pairs that differ point
  his way), is a result on this one set and not on sums. The cubic term of the loss, which counts sums, is the right expansion at small heights and the wrong guide at heights of 2 to 8.
- **What it is, by the full softmax.** The pull on six equal waves of height 1, beside the mean heights that the networks reached:

| `sums-narrow` | 17 | 34 | 5 | 29 | 22 | 46 |
|---|---|---|---|---|---|---|
| pull | 0.117 | 0.206 | 0.227 | 0.229 | 0.295 | 0.301 |
| height at 300 | 1.64 | 2.88 | 6.09 | 7.40 | 8.07 | 11.24 |
| the reviewer's 11 networks | 0.95 | 3.07 | 5.55 | 7.09 | 8.21 | 12.13 |

| `sums-wide` | 5 | 19 | 17 | 22 | 2 | 14 |
|---|---|---|---|---|---|---|
| pull | 0.227 | 0.227 | 0.237 | 0.302 | 0.302 | 0.304 |
| height at 300 | 3.55 | 3.77 | 5.46 | 8.33 | 7.99 | 7.67 |

| `free` | 17 | 5 | 29 | 14 | 26 | 2 |
|---|---|---|---|---|---|---|
| pull | 0.232 | 0.252 | 0.252 | 0.255 | 0.279 | 0.279 |
| height at 300 | 4.44 | 4.10 | 4.00 | 5.32 | 7.99 | 8.34 |

  The nearest wrong answer of `sums-narrow` is at offset 17, where 17 and 34 are again almost in step with the right one (`1 − cos` is 0.002 and 0.009; `17 · 17 = 3 · 96 + 1`), so more of them does not help against it, and they are left behind. The median rank correlation within a network is 0.94,
  0.77 and 0.60 in the three arms. I noticed this with both columns before me; its test is 36 with its control 37, on the natural networks.
- The flow of the 48 heights from epoch 100 foretells the arms: −0.40 (0.15) of a wave for narrow less free (−0.90 in the networks, by the same count) and +0.10 (0.12) for wide less free (0.00).
- **The narrow set learns later, and not for its sums.** It reaches 90% held out 40 epochs later in the median than `free` and 62 later than `sums-wide`. The wide set with its three sums learns *earlier* than the set without, in 20 of 20 networks, though the loss of six equal waves says the opposite. I have no explanation for
  that.
- Not separated: `sums-narrow` differs from both others in its gap *and* in its doubling (34 = 2 · 17). Both name the same two waves.

## After the review: what I expect of the checks (written before `census checks` was run once)

The reviewer read all 200 networks with his own code and nulls. `census checks` repeats his objections with the reader of this track, on the 200 networks. I expect his numbers back, within the
error of the draws; where they do not come back I say so:

28. Dealt shares: the variance of the count over that of networks whose shares are dealt and scaled to one is 1.0 to 1.25 at epoch 100 and 0.5 to 0.7 at 300, not 0.22.
29. Frequencies of gcd 8 and more win 0.80 to 0.90 times as often as even draws from `1..=47`, z between −1.8 and −2.8.
30. Of the triples missing at 300 at most 35% are triples whose three members were all winners at 100; the rest would have had a newcomer.
31. Clear newcomers against the other winners of the *final* set: mean percentile of the gap 0.58 to 0.68, not 0.519.
32. The flow with the frequencies dealt to the wrong waves keeps 0.9 to 1.05 of the zero triples.
33. The cross pressure at a fixed size, height, alignment and share of the rows: within 0.05 of 0 from 70 to 100, and +0.08 to +0.15 from 100 to 150.

## After the review: what was withdrawn or changed, and why

The reviewer read all 200 networks with his own code and other nulls. I repeated each objection with this track's reader (`census checks`, `census report`, `census flow`); his numbers come back within the error of the draws, except the two marked (*),
which depend on a choice, and the cross pressure from 70 to 100, where my reader gives +0.085 and, with all held, +0.027 for his +0.045 and −0.015 (0.017); we agree that nothing is left there.

| first version | now | why |
|---|---|---|
| the count is far narrower than independence gives (0.22) | withdrawn; 1.13 at epoch 100, 0.70 at 200, 0.59 at 300 against dealt shares | a winner is a share of a fixed total, which narrows the count by itself |
| the sums go by removal (survival ratio 0.55, p 0.002) | withdrawn as a mechanism; the p too | 77% of the missing triples would have had a member that had not won at 100; at a mark of 2.5% only 21% (*). The p dealt marks of triples that share members as if they were independent |
| newcomers are not chosen for the gap (0.519) | withdrawn; 0.620 | scored against waves about to leave. It holds for newcomers other than 48; with 48 the mean is 0.546 (*) |
| the gap improves because resonant sets lose members | withdrawn | follows from the two lines above; the survivors alone reach only 0.560 |
| a flow whose waves each feel their own softmax keeps the sums (0.91) | control replaced by wrong labels (0.92 to 1.01) | the old control cannot change the order of the waves, so it had to return the starting set |
| the flow has nothing fitted | it is given each network's final sum of heights and count of winners | was in the text, not in the summary |
| no class but 48 departs from uniform | no single class does; gcd 8 and more pooled 0.85, z −2.3 | the single-class test sees only departures of about 35% |
| 48 wins four times as often | present four times as often at marks of 3% to 6%, 1.4 times at 8%, rarer than others at 10% | 48 is a weak winner: median share 0.072 against 0.146 |
| the unit race makes 48 1.5 times as frequent | the same, for gradient flow only, 1.2 to 1.9 by the time of reading | training is AdamW; the text did not say so |
| the pull of the others counts from epoch 70 (+0.10) | from epoch 100 on | +0.03 once height, alignment and row share are held |
| the triple is *the* first term that couples waves | the triple and the doubling `D_k² D_2k / 8` are both of third order; for 24 with 48 the latter is `D² D / 4` | an omission; checked by finite differences in a test |
| a small gap does not delay learning by itself | a correlation, and only over untouched networks | a planted set with a narrow gap learns 40 to 60 epochs later than one with a wide gap, see "Planted sums" |
| the loss removes four in ten of the sums, because its first coupling term is a penalty on them | withdrawn as the cause; the pull of the full softmax on each wave, which mostly follows the least gap | three planted sums at a wide gap cost no wave (+0.05 ± 0.09); at the network's own gap the natural sums stand at 0.84, not 0.60 |
| (summary) "the start sets which waves lead; the loss decides which may stay together" | "which may win together" | staying and joining cannot be told apart without choosing a mark |
| `k` with `36k` is found too often | not a finding | the excess is only in the networks in which it was found |

**Where the reviewer's reading is bounded.** (1) His own test in training, 11 pairs with and without sums (5.27 against 5.73 winners), he reads as support for the penalty on sums. The effect repeats (−0.55 ± 0.15 on 20 fresh pairs), the reading does not: a third arm with three sums and a wide
gap loses nothing. (2) "Four fifths of the missing triples needed a newcomer" is a statement about the 5% line: 1156 of the 1229 winners at 300 held 2.5% at epoch 100 already. (3) "About half of a wave's height at 100 is fitted to the training half, so the flow starts
partly from memorization": the fitted part is larger still, but it is nearly the same for all waves and half as large at 48, as a spike at offset 0 must give; it lifts the level and hardly touches the order.

**Which predictions were written before which results.** By the commits and the dates of the files: 20 to 27 were committed at 14:59 on 2026-12-24, the starts of the planted networks were written at 21:12 and their training ended at 21:44. 28 to 33 were committed at 21:19, the first output of `census checks` is of 21:23. 34 to 37 have commits of their own before their results. 
Kept of the unfinished work: all of its code, with one test corrected. It said that with wrong labels no wave falls behind; single waves still do (by terms of fourth order, `5 + 5 + 13 = 23`), only the mean
over deals does not.

## After epoch 300

14 holds. The 6 smallest and 6 largest gaps of the first 120 networks, continued to epoch 1200:

| | winners at 300 | at 1200 | changes a network | first epoch with every held-out cell right |
|---|---|---|---|---|
| smallest gaps (1036, 1171, 1186, 1019, 1179, 1185) | 4 to 6 | 6 to 9 | 3 to 4, mean 3.7 | 625, 707, 855, and three not by 1200 |
| largest gaps (1151, 1045, 1184, 1196, 1004, 1021) | 6 to 8 | 7 to 8 | 1 to 2, mean 1.2 | 445, 451, 507, 535, 709, and one not by 1200 |

The numbers of changes do not overlap (exact two-sided p of the ranks 0.002); for the epochs p is about 0.07. The two groups also differ in their counts (4.8 against 7.0 at 300, 7.5 against 7.8 at
1200), so this says that a small set fills up, not that the gap is what drives it: small sets have small gaps. Networks picked for an extreme would also move toward the middle by themselves.

What changes is one-sided. In these 12 networks and the ten long runs of `runs/bounded` (from epoch 250 to their ends, 1340 to 9569) no winner but 48 ever falls below the threshold again: 0 of 120, and in the long runs not at any saved
epoch (the reviewer read them all). 48 does in 6 of 13 networks that had it. Since a winning 48 stands at a median share of 0.072, its crossing of 5% is a small move: it does not break off, it fades, its clock amplitude going from 4 to 6 down to
2 to 3 while the others come in (0.2 in the longest run). So the race is over at about epoch 300 for those that are in, and late waves are added. (Seen, not foretold.)

`resume 128 1 128 DIR SEED 0.001:0.01:1e-8 300 900 mini OUT --bound 6 --save 300`, then `waves`.

## Another group: every sign wins like 48

15 holds. 30 networks on the table of `Z/2 × Z/48` (3 real characters, 46 pairs of complex ones), epoch 300, median 4399 of 4656 held-out cells right:

| epoch | winners | wins of the real ones `(1,0)`, `(0,24)`, `(1,24)` | rate of a real one | rate of a complex one | ratio |
|---|---|---|---|---|---|
| 45 | 4.0 | 0, 1, 1 of 30 | 0.02 | 0.085 | 0.3 |
| 100 | 5.6 | 7, 14, 11 | 0.36 | 0.098 | 3.6 |
| 300 | 6.6 | 17, 17, 13 | **0.522** | 0.109 | **4.8** |

The rate of a real character is that of 48 on `a / b mod 97` (0.520), and so is its course: behind at epoch 45, ahead at 100. So the presence of 48 goes with having a real character, not with being the last frequency or with
anything in the numbers modulo 97. The threshold matters here as well: at a mark of 8% the rates are 0.144 and 0.089 (the reviewer's reading of the same files). This is one other group and 30 networks; it does not say which consequence of being real matters.
29 of the 30 networks hold at least one sign. All three together would be a triple that adds to zero, with the largest term of all in the loss (`D D D`, four times that of three
other waves): 1 network has it, 4.2 would by independence (not significant alone).

```
$B census group-table $R/census/group-table.txt
$B train 128 1 128 $R/census/group 1,...,30 300 0.001:0.01:1e-8 --bound 6 --save-at 45,100,300 --table $R/census/group-table.txt
$B census group 128 1 128 $R/census/group/ckpt/*/e00300.bin --bound 6
```

## Limits

- Only this shape, rate and decay, and epoch 300: sets still grow after it (6.1 winners, the long runs end with 7 to 11).
- The expansion of the loss is in small heights and for the clock averaged over cells; at epoch 300 the heights are 3 to 5, so it names the terms and their signs but not the size of the effect.
- The planted waves start at twice their size and run far ahead of all others: no seventh wave ever wins there. So the planted arms show what company does to waves in the lead, not who joins or how many win. In the natural networks the order of the heights and the missing sums are correlations.
- Two of my three arms were also the reviewer's, and one set stands for each arm. That the gap (or the doubling) is what counts rests on one narrow set against two wide ones.
- `sums-narrow` cannot tell the narrow gap from the doubling.
- The unit race of 48 leaves the rows at rest and is a gradient flow. It gives 1.5 and the count of units grows to 2.3 by epoch 100; the step from units to a win in half of the networks is measured, not derived.
- "Winner" is a threshold at 5%; near it a frequency flickers, so changes are counted only if the size was below half the threshold on the other side. Three results above changed their meaning with the threshold (48, the count, the origin of the missing triples).

## Commands

```
B=target/release/capri-micro-v2; R=runs/race; C=$R/census/checks
$B waves 128 1 128 $C/waves-200.csv $R/seeds/ckpt/*/e*.bin --bound 6
$B census pressure 128 1 128 $C/pull-200.csv $R/seeds/ckpt/*/e00{045,070,100,150,200,300}.bin --bound 6
$B census $C/waves-200.csv $C/curves-200.csv 300        # report-200.txt; curves-200.csv joins the curve files of all seeds
$B census checks $C/waves-200.csv $C/pull-200.csv       # checks-200.txt
$B census interplay $C/waves-200.csv $C/pull-200.csv    # interplay-200.txt; -160: the same for seeds 1041 to 1200
$B census flow $C/waves-200.csv $C/pull-200.csv 100 300 # flow-200.txt
$B census plant 128 1 128 $R/census/planted/starts 3012 3031
$B train 128 1 128 $R/census/planted/ARM 3012,...,3031 300 0.001:0.01:1e-8 --bound 6 --save-at 100,150,300 --start $R/census/planted/starts/ARM-SEED.bin   # ARM sums-narrow, sums-wide, free
$B census pressure 128 1 128 $R/census/planted/ARM-pull.csv $R/census/planted/ARM/ckpt/*/e00{100,150,300}.bin --bound 6
$B census planted $R/census/planted                    # report.txt
$B census units
```

Change of design for 14 and 15, before any of their results: the GPU queue was long, so only the 6 smallest and 6 largest gaps among the first 120 networks are continued, not 12 and 12.
