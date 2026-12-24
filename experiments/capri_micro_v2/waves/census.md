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

180 networks: 40 of the pilot (seeds 1001 to 1040) and 140 fresh ones (1041 to 1060, 1081 to 1200; 1061 to 1080 were not trained yet). Numbers are for all 180
unless marked "fresh" (the 140 on which the predictions from 9 on are judged; the time course of the triples and the pressures were read on 140 at once).

**TL;DR.** The start decides who runs and the loss decides who may stay together. Frequencies of one class win equally often, as the power maps demand, and the
winners are independent of one another up to epoch 100. Then the softmax stops being even, and the cross-entropy, whose first term that couples different waves is a
penalty on triples with `k1 ± k2 ± k3 = 0`, removes four in ten of the sums. One frequency is special: 48, the quadratic character, wins in half of the
networks, four times as often as any other, because its wave is a sign: on the table of `Z/2 × Z/48` each of the three signs wins as often. After epoch 300 small sets fill up, and 48 is the only winner that is ever given back.

How often a frequency wins (epoch 300, 5% of the units' strength):

| gcd(k, 96) | frequencies | wins | standard error | against gcd 1 |
|---|---|---|---|---|
| 1 | 16 | 0.126 | 0.005 | 1 |
| 2 | 8 | 0.115 | 0.008 | 0.91 |
| 3 | 8 | 0.116 | 0.008 | 0.92 |
| 4 | 4 | 0.136 | 0.013 | 1.08 |
| 6 | 4 | 0.119 | 0.012 | 0.95 |
| 8 | 2 | 0.106 | 0.017 | 0.84 |
| 12 | 2 | 0.106 | 0.016 | 0.84 |
| 16 | 1 | 0.100 | 0.022 | 0.79 |
| 24 | 1 | 0.111 | 0.023 | 0.88 |
| 32 | 1 | 0.094 | 0.022 | 0.75 |
| **48** | 1 | **0.522** | 0.037 | **4.13** |

Uniform sets of the same counts give 0.08 to 0.18 for a single frequency (95%). Within the classes chi square is 22.2, under random power maps 32.2 (23.5 to 42.9), p 0.93. No
class but 48 departs from uniform. The second definition (by the rows) gives the same table, 48 at 0.539.

The count: mean 6.14, deviation 1.07, range 4 to 11. Its variance is 0.22 (0.16 to 0.29) of that of independent frequencies.

Winners early and late: of the frequencies above 5% at epoch 5, 0.55 are winners at 300, of those at epoch 100, 0.76; by chance 0.13. That is a correlation; what the start causes is the business of other tracks.

48 through training: it never wins before epoch 45 (pilot), and at 300 in 94 of 180. Units whose three waves peak at 48, over those of a frequency of gcd 1: 1.14 (0.21) at epoch 45,
1.94 (0.25) at 70, 2.32 (0.22) at 100, 1.03 (0.07) at 300; the unit race gives 1.5. Where it wins it is early in the logits: at epoch 100 its height in the mean logits is
1.77 (median) against 0.22 for the other winners, at 300 it is 3.4 against 4.5. At epoch 100 it is the highest wave of all in 49 of the 180 networks (chance 1 in 48, so 4): those
learn first of all whether `a/b` is a square.

Triples of winners with `k1 ± k2 ± k3 = 0`, against sets exchanged between networks (each count and each frequency's wins kept):

| epoch | seen | expected | ratio | z | with 48 among them | percentile of the least gap (chance 0.500, deviation 0.022) |
|---|---|---|---|---|---|---|
| 30 | 40 | 45.3 | 0.88 | −0.9 | 0 / 0.1 | 0.496 |
| 45 | 60 | 65.7 | 0.91 | −0.8 | 1 / 1.1 | 0.500 |
| 70 | 107 | 109.0 | 0.98 | −0.2 | 3 / 4.5 | 0.497 |
| 100 | 141 | 135.3 | 1.04 | +0.6 | 11 / 12.2 | 0.467 |
| 150 | 119 | 141.2 | 0.84 | −2.1 | 7 / 18.8 | 0.539 |
| 200 | 93 | 149.9 | 0.62 | −5.4 | 8 / 21.3 | 0.636 |
| 300 | 98 | 168.7 | **0.58** | **−6.2** | 6 / 23.4 (0.26) | 0.664 |

- With 48 the triple is `k, 48 − k, 48`; its term in the loss is `D D D / 2`, twice that of another triple (`cos k t cos(48 − k)t (−1)^t` has mean 1/2, not 1/4). It is avoided more: 0.26 against 0.63 for the
  rest (92 of 145.3).
- They go by removal: of the zero triples of winners at epoch 100, 0.19 are whole at 300, of the other triples of the same networks 0.35 (ratio 0.55, p 0.002; the marks dealt anew within networks). From 70 to 100: ratio
  1.16, p 0.79.
- Corrected for all relations tested (largest |z|), at 300: the zero triples p 0.0005, four waves that add to zero 0.85 (p 0.015; next order of the same expansion, `+D D D D / 8`), `k` and `2k` 0.86 (p 0.55),
  `k` and `3k` 0.99, `k1 + k2 = 2 k3` 0.94, `k` and `k + 24` or `k + 32` 1.05 and 0.99.
- Among 110 orbits of pairs one is found too often: `k` and `36k` (54 against 33.8, z 3.9, corrected p 0.012; none in the pilot, 8 against 8.4). I have no reason for it.

The pull of the loss and who grows (fresh; mean rank correlation within a network at a fixed present size, over its 24 largest frequencies, standard error 0.02):

| from | to | pressure | cross pressure (own wave taken out) | cross pressure of another network |
|---|---|---|---|---|
| 45 | 70 | −0.12 | +0.02 | −0.01 |
| 70 | 100 | −0.08 | +0.10 | −0.04 |
| 100 | 150 | +0.01 | **+0.21** | 0.00 |
| 150 | 200 | +0.42 | **+0.40** | 0.00 |
| 200 | 300 | +0.35 | +0.27 | −0.01 |

Does a set that is bad for the clock learn later? Not by itself. The gap at epoch 100 goes with the epoch of 90% held out by −0.18, but at a fixed count of winners by +0.07; what
goes with learning early is the count at epoch 100 (−0.32, p 0.0005). Sets do change: 174 of 180 between epochs 100 and 300, with 88 clear arrivals and 212 clear departures (less than 2.5% of the size on
the other side). The newcomers are not chosen for the gap (percentile 0.519 among all that could enter); the gap improves because resonant sets lose members.

## The predictions

| | held | what came |
|---|---|---|
| 1 classes uniform | yes | p 0.93 |
| 2 gcd 1 to 12 within 20% | yes | 0.84 to 1.08 |
| 3 48 below half, 32, 24, 16 lower | **no** | 48 at 4.13 times; 32, 24, 16 at 0.75, 0.88, 0.79, none significant |
| 4 nine winners, variance at most 0.3 | partly | 6.1 winners; ratio 0.22 |
| 5 no orbit of pairs, relations within 15% | **no** | the triples 0.58; one orbit at p 0.012 |
| 6 gap percentile 45 to 60 | **no** at 300 | 0.664; it holds up to epoch 150 |
| 7 small gap learns later | **no** | nothing at a fixed count |
| 8 changes | partly | 1.7 clear changes a network, but newcomers at 0.519, not 0.60; the last part: see 14 |
| 9 48 on fresh networks | partly | 51.4%, 4.1 times; units 1.1 to 1.9, mean 1.5 |
| 10 relations | mostly | triples 0.58, z −5.8; `2k` 0.86; `48 − k` 0.79; `3k` 0.98; `2 k3` 0.93 |
| 11 32 at 0.3 to 0.9 | yes, but weak | 0.80 (fresh); not told from 1 |
| 12 pressure | **no** at 100, yes at 150 | +0.01, +0.42 |
| 13 gap percentile 0.6 to 0.75 | yes | 0.659 (fresh) |
| 14 small gaps change more, learn later | yes | 3.7 against 1.2 changes; first full score 1.6 times or more as late (p 0.07) |
| 15 every real character of `Z/2 × Z/48` wins like 48 | yes | 17, 17, 13 of 30; 4.8 times a complex one |
| 16 the sums go late | yes | 1.00 and 0.97 at 45 and 70; 0.65 and 0.58 at 200 and 300; survival ratio 0.49 (fresh) |
| 17 cross pressure | yes | +0.205 at 100, +0.022 at 45 |
| 18 a shared softmax alone loses the sums | yes | 0.66 against 0.91; gap 0.623 against 0.540 |
| 19 the flow names the winners better | **no** | +0.002 |

One change after the first look: the drive-weighed gap counted 48 at a quarter of its clock amplitude; corrected, its percentile at 300 is 0.828 instead of 0.836 (fresh). I had also drawn the interim table of
80 fresh networks before 14 to 17 were written; it held the pressures of 12 but not the time course of the triples or the cross pressure.

## A flow of 48 numbers

Written before it was run. Keep of a network at epoch 100 only the heights `D_k` of its 48 waves in the mean logits, and let each grow as three equal factors `D = κ x³` do under the pull of the
loss, `x' = κ x² (1 − Σ_t p_t cos(2πkt/96))`, `p` the softmax of `Σ D_k cos(2πkt/96)`, `κ = 1` and `√2` at 48. Nothing is fitted: the flow stops when `Σ D` is the network's own at epoch 300, and the winners
are its `n` largest `D / κ`, `n` the network's own count. The control is the same flow with every wave pulled by its own softmax alone.

18. The sets of the flow hold `k1 + k2 + k3 = 0` 0.45 to 0.8 times as often as exchanged sets, those of the control 0.9 to 1.15 times, as the heights at epoch 100 do. The least gap: percentile 0.6 to 0.75 against
    0.45 to 0.55.
19. The flow names more of the winners at 300 than the largest heights at epoch 100 do (about 0.75), by at least 0.03, and more than the control.

| 180 networks, epoch 100 to 300 | share of the real winners | zero triples: seen / expected | z | percentile of the least gap | wins of 48 |
|---|---|---|---|---|---|
| the network | 1 | 98 / 168.8 = 0.58 | −6.4 | 0.665 | 94 |
| the largest heights at epoch 100 | 0.821 | 164 / 177.5 = 0.92 | −1.2 | 0.529 | 59 |
| the flow under the shared softmax | 0.823 | 118 / 179.1 = **0.66** | −5.3 | 0.623 | 53 |
| the same flow, every wave by itself | 0.818 | 163 / 180.1 = **0.91** | −1.5 | 0.540 | 48 |

18 holds: 48 numbers, one stopping sum and no fitted constant lose the sums if the waves share a softmax and keep them if they do not. 19 fails: the flow names no more winners than the largest heights do
(+0.002, standard error 0.006); four in five winners are plain in the heights at epoch 100, and which others come is not told by this. The flow also gives 48 too few wins (53 against 94): the late arrivals of 48 are not in it.

`$B census flow $R/census/waves.csv $R/census/pull.csv 100 300`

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

## After the review: what I expect of the checks (written before `census checks` was run once)

The reviewer read all 200 networks with his own code and nulls. `census checks` repeats his objections with the reader of this track, on the 200 networks. I expect his numbers back, within the
error of the draws; where they do not come back I say so:

28. Dealt shares: the variance of the count over that of networks whose shares are dealt and scaled to one is 1.0 to 1.25 at epoch 100 and 0.5 to 0.7 at 300, not 0.22.
29. Frequencies of gcd 8 and more win 0.80 to 0.90 times as often as even draws from `1..=47`, z between −1.8 and −2.8.
30. Of the triples missing at 300 at most 35% are triples whose three members were all winners at 100; the rest would have had a newcomer.
31. Clear newcomers against the other winners of the *final* set: mean percentile of the gap 0.58 to 0.68, not 0.519.
32. The flow with the frequencies dealt to the wrong waves keeps 0.9 to 1.05 of the zero triples.
33. The cross pressure at a fixed size, height, alignment and share of the rows: within 0.05 of 0 from 70 to 100, and +0.08 to +0.15 from 100 to 150.

## After epoch 300

14 holds. The 6 smallest and 6 largest gaps of the first 120 networks, continued to epoch 1200:

| | winners at 300 | at 1200 | changes a network | first epoch with every held-out cell right |
|---|---|---|---|---|
| smallest gaps (1036, 1171, 1186, 1019, 1179, 1185) | 4 to 6 | 6 to 9 | 3 to 4, mean 3.7 | 625, 707, 855, and three not by 1200 |
| largest gaps (1151, 1045, 1184, 1196, 1004, 1021) | 6 to 8 | 7 to 8 | 1 to 2, mean 1.2 | 445, 451, 507, 535, 709, and one not by 1200 |

The numbers of changes do not overlap (exact two-sided p of the ranks 0.002); for the epochs p is about 0.07. The two groups also differ in their counts (4.8 against 7.0 at 300, 7.5 against 7.8 at
1200), so this says that a small set fills up, not that the gap is what drives it: small sets have small gaps.

What changes is one-sided. In these 12 networks and the ten long runs of `runs/bounded` (from epoch 250 to their ends, 1340 to 9569) no winner but 48 ever falls below the threshold again: 0 of 120. 48 does in 6 of
13 networks that had it. It does not break off, it fades: its clock amplitude goes from 4 to 6 down to 2 to 3 while the others come in (0.2 in the longest run). So the race is over at about epoch 300 for those that
are in; late waves are added; and the first wave of many networks, the sign, is the only one that is given back. (Seen, not foretold.)

`resume 128 1 128 DIR SEED 0.001:0.01:1e-8 300 900 mini OUT --bound 6 --save 300`, then `waves`.

## Another group: every sign wins like 48

15 holds. 30 networks on the table of `Z/2 × Z/48` (3 real characters, 46 pairs of complex ones), epoch 300, median 4399 of 4656 held-out cells right:

| epoch | winners | wins of the real ones `(1,0)`, `(0,24)`, `(1,24)` | rate of a real one | rate of a complex one | ratio |
|---|---|---|---|---|---|
| 45 | 4.0 | 0, 1, 1 of 30 | 0.02 | 0.085 | 0.3 |
| 100 | 5.6 | 7, 14, 11 | 0.36 | 0.098 | 3.6 |
| 300 | 6.6 | 17, 17, 13 | **0.522** | 0.109 | **4.8** |

The rate of a real character is that of 48 on `a / b mod 97` (0.522), and so is its course: behind at epoch 45, ahead at 100. So 48 owes its place to having a real character, not to being the last frequency or to
anything in the numbers modulo 97. 29 of the 30 networks hold at least one sign. All three together would be a triple that adds to zero, with the largest term of all in the loss (`D D D`, four times that of three
other waves): 1 network has it, 4.2 would by independence (not significant alone).

```
$B census group-table $R/census/group-table.txt
$B train 128 1 128 $R/census/group 1,...,30 300 0.001:0.01:1e-8 --bound 6 --save-at 45,100,300 --table $R/census/group-table.txt
$B census group 128 1 128 $R/census/group/ckpt/*/e00300.bin --bound 6
```
## Limits

- Only this shape, rate and decay, and epoch 300: sets still grow after it (6.1 winners, the long runs end with 7 to 11).
- The expansion of the loss is in small heights; at epoch 300 the heights are 3 to 5, so it names the terms and their signs but not the size of the effect. That the sums go *because* of the loss rests on the
  time course, the doubled effect at 48, the cross pressure and the flow with and without a shared softmax, not on an intervention in the training itself.
- The unit race of 48 leaves the rows at rest. It gives 1.5 and the count of units grows to 2.3 by epoch 100; the step from units to a win in half of the networks is measured, not derived.
- "Winner" is a threshold at 5%; near it a frequency flickers, so changes are counted only if the size was below half the threshold on the other side.

## Commands

```
B=target/release/capri-micro-v2; R=runs/race
$B waves 128 1 128 $R/census/waves.csv $R/seeds/ckpt/*/e*.bin --bound 6
$B census $R/census/waves.csv $R/seeds/bounded-6-w128-d1-h128-curves.csv 300
$B census pressure 128 1 128 $R/census/pull.csv $R/seeds/ckpt/*/e00{045,070,100,150,200,300}.bin --bound 6
$B census interplay $R/census/waves.csv $R/census/pull.csv
$B census units
```

Change of design for 14 and 15, before any of their results: the GPU queue was long, so only the 6 smallest and 6 largest gaps among the first 120 networks are continued, not 12 and 12.
