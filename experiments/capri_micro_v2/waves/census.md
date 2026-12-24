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
