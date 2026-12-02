# Stress tests for capri-micro

Each case uses half of a two-input table as observations. The GPT cases and
the additional mod-97 polynomials use the original SplitMix64(1) masks unless
another split is specified. Ranks refer to the additive encoding
`ψ(y) = exp(2πiy/p)` unless the row gives another encoding. Each kernel encoded
with the multiplicative character `χ` has rank one. **100%** in a nuclear-norm
column means every minimum decodes all held-out labels correctly.
**Kernel miss** means the exact encoded table has nuclear norm above the minimum.
[GPT case definitions](stress_tests_for_gpt.md#arithmetic-functions-40-cases) ·
[Original splits](experiments/convex_stress_arithmetic_data/README.md) ·
[Flat Spectrum PT6](review/flat_spectrum.md#pt6-the-same-half-against-m)

The capri-micro columns record first attainment of each held-out accuracy
threshold for W128/D16/FFN×4 (FFN width 512). The default AdamW has learning rate 0.05, weight decay 0.01 on
every weight, betas 0.9 and 0.98 and epsilon 1e-8. The rate rises linearly over the
first 1% of updates, stays constant, and falls by a cosine to zero over the last 10%.
Division trains 1,000 epochs, 10,000 updates with 100 of warmup and 1,000 of cooldown
(`wsd:100:1000`), on seed-specific halves with 4,656 held-out pairs per seed. Every
other case trains 1,000 epochs on its fixed half, the same for all three seeds, with
its own vocabulary as the tokens and classes. Its epoch is one pass over that half in
batches of 512, and the warmup and cooldown keep their shares of its updates: one update
an epoch below 513 training rows, 37 at p = 193. Epochs are listed in seed order 11,
17, 23, with — for a seed that never reached the threshold; a 100% cell names the best
count of each such seed. The rows that change only the encoding of a case's answer have
no run of their own: capri-micro learns its own readout, so they repeat that case.
The earlier baseline, learning rate 0.1 and weight
decay 1e-4 with 10 warmup updates, reached 95% at epochs 74, 60, 51 and 99% at 122,
97, 93, and missed 100% with at best 4,654 of 4,656 in 400 epochs.
The local records are `tune-lr-wd.csv`, `baseline.csv` and `stress/CASE.csv` in
`experiments/rotate90_analytic/runs/capri-micro-w128-d16-ffn512/`.
[capri-micro runner](experiments/rotate90_analytic/README.md#capri-micro-at-w128--d16-ffn-4)

| Case | Exact / effective rank | Nuclear-norm recovery (additive) | Nuclear-norm recovery (other encoding) | capri-micro 95% | capri-micro 99% | capri-micro 100% |
| --- | ---: | --- | --- | --- | --- | --- |
| `arithmetic-div` | 96 / 96 | Kernel miss | `χ` 100% | 3/3 at epochs 65, 67, 69 | 3/3 at epochs 87, 92, 114 | 2/3 at epochs 521, —, 519 (seed 17 best 4,647/4,656) |
| `arithmetic-div` with `χ³` | 1 / 1 | — | Exact kernel. The code merges nonzero answers in triples, so decoding from it alone is at most 1/3 accurate on uniform nonzero inputs. | As `arithmetic-div` | As `arithmetic-div` | As `arithmetic-div` |
| `arithmetic-abs-diff` | 97 / 4.75 | Kernel miss | — | 3/3 at epochs 115, 259, 263 | 1/3 at epochs —, —, 921 | 0/3 by epoch 1,000 (best 4,669/4,705) |
| `arithmetic-abs-diff-blind` | 97 / 3.29 | Kernel miss | — | 2/3 at epochs 203, —, 607 | 0/3 by epoch 1,000 (best 4,561/4,705) | 0/3 by epoch 1,000 (best 4,561/4,705) |
| `arithmetic-add` | 1 / 1 | 100% | — | 3/3 at epochs 53, 53, 60 | 3/3 at epochs 116, 111, 118 | 0/3 by epoch 1,000 (best 4,700/4,705) |
| `a + b mod 4`, offsets 0 and 1 | 1 / 1 | 100%. The two observed diagonals `b − a ∈ {0,1} mod 4` give a unique minimum. | — | 0/3 by epoch 1,000 (best 2/8) | 0/3 by epoch 1,000 (best 2/8) | 0/3 by epoch 1,000 (best 2/8) |
| `a + b mod 4`, offsets 0 and 2 | 1 / 1 | The two observed diagonals `b − a ∈ {0,2} mod 4` allow minima that decode different held-out labels. | — | 0/3 by epoch 1,000 (best 2/8) | 0/3 by epoch 1,000 (best 2/8) | 0/3 by epoch 1,000 (best 2/8) |
| `arithmetic-affine-product` | 97 / 97 | Kernel miss | `χ` 100% | 3/3 at epochs 197, 188, 167 | 1/3 at epochs 980, —, — | 0/3 by epoch 1,000 (best 4,661/4,705) |
| `arithmetic-cube-plus` | 1 / 1 | 100% | — | 3/3 at epochs 120, 80, 90 | 3/3 at epochs 453, 302, 369 | 0/3 by epoch 1,000 (best 4,680/4,705) |
| `arithmetic-cubic-mixed` | 49 / 48.92 | Kernel miss | — | 0/3 by epoch 1,000 (best 66/4,705) | 0/3 by epoch 1,000 (best 66/4,705) | 0/3 by epoch 1,000 (best 66/4,705) |
| `arithmetic-cubic-product` | 97 / 97 | Kernel miss | — | 0/3 by epoch 1,000 (best 94/4,705) | 0/3 by epoch 1,000 (best 94/4,705) | 0/3 by epoch 1,000 (best 94/4,705) |
| `arithmetic-cubic-product` with real Fourier channels | 49 / 49 (cos), 48 / 48 (sin) | — | Completing the cosine and sine channels gave 48.5% decoded accuracy in the numerical half-table test in Flat Spectrum. | As `arithmetic-cubic-product` | As `arithmetic-cubic-product` | As `arithmetic-cubic-product` |
| `arithmetic-cubic-product` with class indicators | 49 / 31.01 (class 0), 58–69 / 53.86–65.06 (nonzero classes) | — | Each kernel `[f=c]` has a hidden 1 in a row `a ≠ 0` on the GPT half split. Every minimum fills those cells with 0. | As `arithmetic-cubic-product` | As `arithmetic-cubic-product` | As `arithmetic-cubic-product` |
| `a⁴ + ab mod 97` | 97 / 97 | Kernel miss | — | 0/3 by epoch 1,000 (best 104/4,705) | 0/3 by epoch 1,000 (best 104/4,705) | 0/3 by epoch 1,000 (best 104/4,705) |
| `a⁵ + ab mod 97` | 97 / 97 | Kernel miss | — | 0/3 by epoch 1,000 (best 110/4,705) | 0/3 by epoch 1,000 (best 110/4,705) | 0/3 by epoch 1,000 (best 110/4,705) |
| `a³ + a² + ab mod 97` | 97 / 97 | Kernel miss | — | 0/3 by epoch 1,000 (best 107/4,705) | 0/3 by epoch 1,000 (best 107/4,705) | 0/3 by epoch 1,000 (best 107/4,705) |
| `2 + a + 4a² + a⁴ + ab mod 97` | 97 / 97 | Kernel miss | — | 0/3 by epoch 1,000 (best 94/4,705) | 0/3 by epoch 1,000 (best 94/4,705) | 0/3 by epoch 1,000 (best 94/4,705) |
| `arithmetic-floor-product` | 96 / 2.54 | Kernel miss | — | 0/3 by epoch 1,000 (best 3,913/4,705) | 0/3 by epoch 1,000 (best 3,913/4,705) | 0/3 by epoch 1,000 (best 3,913/4,705) |
| `arithmetic-half-sum` | 1 / 1 | 100% | — | 3/3 at epochs 114, 111, 127 | 3/3 at epochs 202, 210, 229 | 0/3 by epoch 1,000 (best 4,689/4,705) |
| `arithmetic-max` | 97 / 3.20 | Kernel miss | — | 3/3 at epochs 19, 17, 19 | 0/3 by epoch 1,000 (best 4,616/4,705) | 0/3 by epoch 1,000 (best 4,616/4,705) |
| `arithmetic-mixed` | 48 / 30.14 | Kernel miss | — | 0/3 by epoch 1,000 (best 2,474/4,705) | 0/3 by epoch 1,000 (best 2,474/4,705) | 0/3 by epoch 1,000 (best 2,474/4,705) |
| `arithmetic-mul` | 97 / 97 | Kernel miss | `χ` 100% | 3/3 at epochs 61, 56, 66 | 3/3 at epochs 119, 123, 102 | 1/3 at epochs —, —, 612 (seed 11 best 4,703/4,705, seed 17 best 4,695/4,705) |
| `arithmetic-parity-cubic` | 97 / 96.90 | Kernel miss | — | 0/3 by epoch 1,000 (best 195/4,705) | 0/3 by epoch 1,000 (best 195/4,705) | 0/3 by epoch 1,000 (best 195/4,705) |
| `arithmetic-parity-cubic-blind` | 97 / 53.64 | Kernel miss | — | 0/3 by epoch 1,000 (best 142/4,705) | 0/3 by epoch 1,000 (best 142/4,705) | 0/3 by epoch 1,000 (best 142/4,705) |
| `arithmetic-perm-add` | 96 / 72.68 | Kernel miss | — | 3/3 at epochs 225, 187, 184 | 3/3 at epochs 930, 416, 553 | 0/3 by epoch 1,000 (best 4,687/4,705) |
| `arithmetic-quadratic` | 97 / 97 | Kernel miss | — | 0/3 by epoch 1,000 (best 78/4,705) | 0/3 by epoch 1,000 (best 78/4,705) | 0/3 by epoch 1,000 (best 78/4,705) |
| `arithmetic-quadratic-linear` | 97 / 97 | Kernel miss | — | 0/3 by epoch 1,000 (best 123/4,705) | 0/3 by epoch 1,000 (best 123/4,705) | 0/3 by epoch 1,000 (best 123/4,705) |
| `arithmetic-random` | 97 / 70.16 | Kernel miss | — | 0/3 by epoch 1,000 (best 74/4,705) | 0/3 by epoch 1,000 (best 74/4,705) | 0/3 by epoch 1,000 (best 74/4,705) |
| `arithmetic-square-product` | 97 / 97 | Kernel miss | — | 0/3 by epoch 1,000 (best 107/4,705) | 0/3 by epoch 1,000 (best 107/4,705) | 0/3 by epoch 1,000 (best 107/4,705) |
| `arithmetic-square-sum` | 1 / 1 | 100% | — | 3/3 at epochs 391, 427, 280 | 1/3 at epochs —, —, 941 | 0/3 by epoch 1,000 (best 4,665/4,705) |
| `arithmetic-square-times` | 49 / 48.92 | Kernel miss | `χ` 100% | 3/3 at epochs 49, 62, 55 | 3/3 at epochs 88, 111, 86 | 0/3 by epoch 1,000 (best 4,704/4,705) |
| `arithmetic-sub` | 1 / 1 | 100% | — | 3/3 at epochs 75, 62, 63 | 3/3 at epochs 112, 123, 110 | 0/3 by epoch 1,000 (best 4,698/4,705) |
| `arithmetic-sum-cube` | 97 / 67.87 | Kernel miss | — | 0/3 by epoch 1,000 (best 3,958/4,705) | 0/3 by epoch 1,000 (best 3,958/4,705) | 0/3 by epoch 1,000 (best 3,958/4,705) |
| `arithmetic-sum-interval` | 97 / 1.26 | Kernel miss | — | 3/3 at epochs 43, 40, 23 | 0/3 by epoch 1,000 (best 4,547/4,705) | 0/3 by epoch 1,000 (best 4,547/4,705) |
| `arithmetic-sum-interval-12` | 97 / 1.57 | Kernel miss | — | 0/3 by epoch 1,000 (best 3,086/4,705) | 0/3 by epoch 1,000 (best 3,086/4,705) | 0/3 by epoch 1,000 (best 3,086/4,705) |
| `arithmetic-sum-interval-2` | 97 / 1.39 | Kernel miss | — | 0/3 by epoch 1,000 (best 4,236/4,705) | 0/3 by epoch 1,000 (best 4,236/4,705) | 0/3 by epoch 1,000 (best 4,236/4,705) |
| `arithmetic-sum-interval-4` | 97 / 1.48 | Kernel miss | — | 0/3 by epoch 1,000 (best 3,935/4,705) | 0/3 by epoch 1,000 (best 3,935/4,705) | 0/3 by epoch 1,000 (best 3,935/4,705) |
| `arithmetic-sum-interval-8` | 97 / 1.56 | Kernel miss | — | 0/3 by epoch 1,000 (best 3,357/4,705) | 0/3 by epoch 1,000 (best 3,357/4,705) | 0/3 by epoch 1,000 (best 3,357/4,705) |
| `arithmetic-sum-pow12` | 97 / 84.89 | Kernel miss | — | 0/3 by epoch 1,000 (best 689/4,705) | 0/3 by epoch 1,000 (best 689/4,705) | 0/3 by epoch 1,000 (best 689/4,705) |
| `arithmetic-sum-pow16` | 97 / 84.93 | Kernel miss | — | 0/3 by epoch 1,000 (best 775/4,705) | 0/3 by epoch 1,000 (best 775/4,705) | 0/3 by epoch 1,000 (best 775/4,705) |
| `arithmetic-sum-pow24` | 97 / 64.64 | Kernel miss | — | 0/3 by epoch 1,000 (best 1,185/4,705) | 0/3 by epoch 1,000 (best 1,185/4,705) | 0/3 by epoch 1,000 (best 1,185/4,705) |
| `arithmetic-sum-pow32` | 97 / 94.36 | Kernel miss | — | 0/3 by epoch 1,000 (best 1,561/4,705) | 0/3 by epoch 1,000 (best 1,561/4,705) | 0/3 by epoch 1,000 (best 1,561/4,705) |
| `arithmetic-sum-pow4` | 97 / 77.22 | Kernel miss | — | 0/3 by epoch 1,000 (best 4,169/4,705) | 0/3 by epoch 1,000 (best 4,169/4,705) | 0/3 by epoch 1,000 (best 4,169/4,705) |
| `arithmetic-sum-pow48` | 97 / 2.65 | Kernel miss | — | 0/3 by epoch 1,000 (best 2,345/4,705) | 0/3 by epoch 1,000 (best 2,345/4,705) | 0/3 by epoch 1,000 (best 2,345/4,705) |
| `arithmetic-sum-pow6` | 97 / 82.98 | Kernel miss | — | 0/3 by epoch 1,000 (best 3,283/4,705) | 0/3 by epoch 1,000 (best 3,283/4,705) | 0/3 by epoch 1,000 (best 3,283/4,705) |
| `arithmetic-sum-pow8` | 97 / 81.31 | Kernel miss | — | 0/3 by epoch 1,000 (best 819/4,705) | 0/3 by epoch 1,000 (best 819/4,705) | 0/3 by epoch 1,000 (best 819/4,705) |
| `arithmetic-sum-random-half` | 97 / 1.65 | Kernel miss | — | 0/3 by epoch 1,000 (best 2,495/4,705) | 0/3 by epoch 1,000 (best 2,495/4,705) | 0/3 by epoch 1,000 (best 2,495/4,705) |
| `arithmetic-sum-square` | 97 / 97 | Kernel miss | — | 3/3 at epochs 321, 403, 237 | 0/3 by epoch 1,000 (best 4,605/4,705) | 0/3 by epoch 1,000 (best 4,605/4,705) |
| `arithmetic-sum-square` with cosine | 2 / 2 | — | For `s = a + b mod 97`, encode `s² mod 97` as `cos(2πs/97)`. Recovery on the GPT half is unverified. | As `arithmetic-sum-square` | As `arithmetic-sum-square` | As `arithmetic-sum-square` |
| `arithmetic-sum-squares` | 97 / 1.73 | Kernel miss | — | 0/3 by epoch 1,000 (best 2,387/4,705) | 0/3 by epoch 1,000 (best 2,387/4,705) | 0/3 by epoch 1,000 (best 2,387/4,705) |
| `division-p17` | 16 / 16 | Kernel miss | `χ` 100% | 0/3 by epoch 1,000 (best 17/136) | 0/3 by epoch 1,000 (best 17/136) | 0/3 by epoch 1,000 (best 17/136) |
| `division-p193` | 192 / 192 | Kernel miss | `χ` 100% | 3/3 at epochs 44, 30, 38 | 3/3 at epochs 67, 44, 58 | 3/3 at epochs 963, 972, 974 |
| `power-division-p17-k0` | 1 / 1 | 100% | — | 3/3 at epochs 1, 1, 1 | 3/3 at epochs 1, 1, 1 | 3/3 at epochs 1, 1, 1 |
| `power-division-p17-k2` | 8 / 6.67 | Kernel miss | `χ` 100% | 0/3 by epoch 1,000 (best 32/136) | 0/3 by epoch 1,000 (best 32/136) | 0/3 by epoch 1,000 (best 32/136) |
| `power-division-p17-k3` | 16 / 16 | Kernel miss | `χ` 100% | 0/3 by epoch 1,000 (best 18/136) | 0/3 by epoch 1,000 (best 18/136) | 0/3 by epoch 1,000 (best 18/136) |
| `power-division-p17-k5` | 16 / 16 | Kernel miss | `χ` 100% | 0/3 by epoch 1,000 (best 15/136) | 0/3 by epoch 1,000 (best 15/136) | 0/3 by epoch 1,000 (best 15/136) |
| `power-division-p97-k0` | 1 / 1 | 100% | — | 3/3 at epochs 1, 1, 1 | 3/3 at epochs 1, 1, 1 | 3/3 at epochs 1, 1, 1 |
| `power-division-p97-k2` | 48 / 39.71 | Kernel miss | `χ` 100% | 3/3 at epochs 28, 35, 39 | 3/3 at epochs 69, 100, 59 | 1/3 at epochs 647, —, — (seed 17 best 4,655/4,656, seed 23 best 4,654/4,656) |
| `power-division-p97-k3` | 32 / 26.79 | Kernel miss | `χ` 100% | 3/3 at epochs 33, 103, 31 | 3/3 at epochs 72, 606, 58 | 0/3 by epoch 1,000 (best 4,655/4,656) |
| `power-division-p97-k5` | 96 / 96 | Kernel miss | `χ` 100% | 3/3 at epochs 88, 114, 122 | 3/3 at epochs 234, 180, 207 | 0/3 by epoch 1,000 (best 4,655/4,656) |
| `power-division-p193-k0` | 1 / 1 | 100% | — | 3/3 at epochs 1, 1, 1 | 3/3 at epochs 1, 1, 1 | 3/3 at epochs 1, 1, 1 |
| `power-division-p193-k2` | 96 / 78.66 | Kernel miss | `χ` 100% | 3/3 at epochs 38, 37, 38 | 3/3 at epochs 44, 42, 39 | 0/3 by epoch 1,000 (best 18,527/18,528) |
| `power-division-p193-k3` | 64 / 53.25 | Kernel miss | `χ` 100% | 3/3 at epochs 20, 23, 18 | 3/3 at epochs 30, 36, 36 | 1/3 at epochs —, 960, — (seed 11 best 18,522/18,528, seed 23 best 18,527/18,528) |
| `power-division-p193-k5` | 192 / 192 | Kernel miss | `χ` 100% | 3/3 at epochs 35, 26, 27 | 3/3 at epochs 52, 60, 43 | 2/3 at epochs —, 967, 980 (seed 11 best 18,525/18,528) |
| `arithmetic-mul-p2-nonunique` | 2 / 25⁄21 | — | `φ(0)=1, φ(1)=9`. Train on the diagonal of `ab mod 2`. 100% at every minimum (infinitely many). | 0/3 by epoch 1,000 (best 1/2) | 0/3 by epoch 1,000 (best 1/2) | 0/3 by epoch 1,000 (best 1/2) |
| `two-block-equality` | 2 / 2 | — | Identity encoding of `[⌊a/2⌋ = ⌊b/2⌋]` on `{0,1,2,3}`². Train on the diagonal and `(0,1), (2,3), (0,2), (1,3)`. 100% at the unique minimum. | 0/3 by epoch 1,000 (best 4/8) | 0/3 by epoch 1,000 (best 4/8) | 0/3 by epoch 1,000 (best 4/8) |

The two rank-two proofs and the original rank checks are in
`git show d3f57a650:stress_tests_for_capri_micro.md`. The five additional
sum indicators use PT6's unseen anti-diagonal criterion. The random table has
effective rank above 48.99, exceeding the necessary bound `4704/97`.
[Seen-share bound](review/flat_spectrum.md#rank-above-one-added)

The additional polynomial kernels multiply each row of the Fourier matrix by
a unit phase. The mod-4 masks use Theorem D's two-diagonal criterion.
[Polynomial kernels](review/flat_spectrum.md#proposition-2-exact) ·
[Two-diagonal criterion](review/flat_spectrum.md#theorem-d-proven) ·
[Fourier and indicator ranks](review/flat_spectrum.md#lean-status) ·
[Real Fourier experiment](review/flat_spectrum.md#torch-check) ·
[Division code separation](review/flat_spectrum.md#rank-one-features-and-a-separating-answer-code)
