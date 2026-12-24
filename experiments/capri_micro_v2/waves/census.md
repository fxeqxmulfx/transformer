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
