# Can the winning waves be foretold from the first weights?

Track `prediction` of S16. Code: `src/race_prediction.rs`, command `race-prediction`.

## Question

A network ends with about 7 to 11 of the 48 frequencies. Which ones can be told from its weights at
epoch 0, how early is the race decided, and does the irregularity of the trained half add anything?

## Written before any result (2026-12-24)

**Outcome.** The winners of a network are its `main` frequencies at epoch 300 (at least 5% of the units'
strength, `explain::main_frequencies`), fixed now. Seeds 1001–1100 choose the score, 1101–1200 test it
once. Per network: the area under the curve (AUC, the chance that a winner scores above a loser), and the
precision among the top 8. Chance: 0.5, and the number of winners over 48. A second control scores a
network with the winners of the next seed: it keeps what the frequency's own number would tell.

**Derivation behind the candidates.** Let `e_k ∈ C^128` be the wave of the normalized rows at frequency
`k`. Unit `i` reads `u = ⟨Up_i, e_k⟩`, `v = ⟨Up_i, J e_k⟩`, writes `w = ⟨Down_i, e_k⟩`, and the drive is
`D(e_k) = Re Σ_i u ū' w̄ / 8` with `u' = v`: *one* cubic form `D`, the same for every frequency, taken at 48
independent Gaussian vectors. At the start the logit of `q = a` is `⟨r_a, r_a⟩ = 128`, far above all
others (deviation about 18), so the softmax is saturated, the loss is `z_a − z_{a/b}`, linear in the
logits, and over the whole table its gradient pushes every `D(e_k)` with the same weight. Nothing but
`e_k` and the shared form tells the frequencies apart. So a score is a function of `(e_k, Up, Down)`,
the same function for every `k`, and the split enters only through the characters of its mask.

**Expected, in numbers** (test seeds, medians over networks):

1. The best score from the first weights alone: AUC 0.66 (0.60 to 0.72), precision among 8 of 0.32
   against a chance of about 0.19. It involves the drive, not the table's share alone.
2. `table_share` alone at epoch 0: AUC 0.58 (0.53 to 0.63).
3. The gradient at the start on the seed's own half adds at most 0.03 to the AUC of the weights.
4. The split's character sums alone: AUC 0.50 ± 0.02; added to the start, less than 0.01.
5. The frozen score reaches AUC 0.75 by epoch 5 and 0.90 by epoch 30: the race is decided before the
   held-out half is answered.
6. Ceilings, by a twin network trained from the same first weights (the twin's units' strength at epoch
   300 as the score): other split and batches 0.78, same split and other batches 0.85, the same split and
   batches with other weights 0.50. No score from the weights alone can beat the first by much.

## Notes while choosing the score (seeds 1001–1047 only, no test network read)

Read so far, at epoch 0. Expectation 1 and 2 are too low and in the wrong order: `table_share` alone has a
median AUC of 0.78, the drive 0.56. Frequency 48 wins in 23 of 43 networks, any other in about 5: its
waves are signs, one real number where the others hold two, so its share is half of theirs by
construction. On equal footing (all amplitudes at 48 doubled, derived in `Waves`) the share gives 0.86.
A logistic score with the drive's gain and the first step of the share down the gradient of the whole
table gives 0.91 on networks left out of the fit.

**Derived, before it is computed: what that first step is.** At the start the softmax sits on `q = a`, so
the loss is the mean of `z_a − z_{a/b}`. Its terms past the block are bilinear in the rows, and over the
whole table they touch the constant wave only. Of the block, `mean (g/s) Σ_i f(u_i(a) + v_i(b)) (w_i(a) −
w_i(a/b))`, the part linear in `f ≈ h/2` averages over `b` to `(g/2s) Σ_i u_i(a) w_i(a)`, the block's copy of the
numerator into its own logit. At frequency `k` it is `C_k / 4 · g/s` with `C_k = Re Σ_i u_i w̄_i`, and
gradient descent pushes it down. `C_k` is bilinear in `e_k`, so while the softmax is saturated each `e_k`
grows or shrinks exponentially at a rate set by its own `−C_k`: a head start of random sign.
Expected, for the new column `self_copy = C_k`:

7. The correlation of `self_copy` with `flow_share_whole` over the 48 frequencies: median below −0.8.
8. Put in place of `flow_share_whole` it does as well: AUC on left-out networks within 0.01 of it.

Both held (seeds 1001–1060): 7, correlation −0.94 (−0.96 to −0.92); 8, mean AUC 0.888 against 0.895.

## The frozen scores, and what is expected of the test

Chosen and fitted at epoch 0 on seeds 1001–1060: the seeds 1061–1100 were not trained yet when the test seeds
were, so fewer networks were used than planned. The scores and weights are `FROZEN` in the source. Each column
is a logarithm (or the value itself where it changes sign), standardized over the 48 frequencies of its network.
`main` = 1.083 `wave_share` + 0.889 `unit_gain` + 1.235 [k = 48] + 0.835 `flow_share_whole`.

Written before any network of seeds 1101–1200 was read, medians over the networks:

9. `main` at epoch 0: AUC 0.90 (0.88 to 0.92), 0.50 (0.46 to 0.54) of the top 8 against a chance of 0.13,
   above 0.5 on at least 97 of 100 networks. The weights alone 0.89, the length of the wave 0.85, the drive 0.56.
   Without frequency 48 `main` loses at most 0.02.
10. The split adds nothing: each of the two scores with it differs from `main` by less than 0.005 on average.
11. The frequency ranked first wins in about 70% of the networks, those ranked 25 to 48 in 1.5% each.
12. The score of the weights alone, read later: 0.93 at epoch 5, 0.95 by epoch 20, 0.97 at 45, 0.99 at 100.
    `main` dips at epochs 20 and 30, where the first step of the share changes its meaning.

## Two more questions, with expectations written after the test but before their own results

- The winners at epoch 300 are 6 of 48, fewer than the 7 to 11 of long runs. Do the first weights foretell the
  end of a long run too? The ten long runs of `runs/bounded` (seeds 11 to 53, decay 0.01, never read here), their
  winners at the last checkpoint, 8 of them or so:
  13. `main` at epoch 0 has a median AUC of 0.85 (0.78 to 0.90) there, 0.50 among the top 8 (chance 0.17).
- How much of the outcome do the weights fix, and how much of that does the score catch? For two networks
  from the same weights with other splits and batches, the correlation of their winners (1 or 0, over
  frequencies and networks) is the share of the variance of winning that the weights fix. The squared
  correlation of the winners with the chance that the logistic score gives them is the share the score
  catches. Seen already on ten twins: they share 0.52 of the winners (chance 0.12).
  14. The weights fix 0.45 of the variance, with the split as well 0.50, and the score catches 0.32.
