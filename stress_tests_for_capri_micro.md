# Stress tests for capri-micro

Each case uses half of a two-input table as observations. The GPT cases use
their original SplitMix64(1) split. The ranks use the additive encoding
`ψ(y) = exp(2πiy/p)` except in the two cases with a custom encoding. Each kernel
encoded with `χ` has rank one. **100%** in a nuclear-norm column
means every minimum decodes all held-out labels correctly. **Kernel miss**
means the exact encoded table has nuclear norm above the minimum.
[GPT case definitions](stress_tests_for_gpt.md#arithmetic-functions-40-cases) ·
[Original splits](experiments/convex_stress_arithmetic_data/README.md) ·
[Flat Spectrum PT6](review/flat_spectrum.md#pt6-the-same-half-against-m)

The capri-micro column records observed attainment of 100% held-out accuracy
for hidden width 128, depth 16, and FFN width 512. **Unmeasured** means no
matching run is recorded. The saved mask-675 division runs use hidden width 32.
[Saved capri-micro runs](experiments/rotate90_analytic/README.md#normalization-across-the-projected-ffn)

| Case | Exact / effective rank | Nuclear-norm recovery (additive) | Nuclear-norm recovery (other encoding) | capri-micro W128–D16–FFN×4 |
| --- | ---: | --- | --- | --- |
| `arithmetic-div` | 96 / 96 | Kernel miss | `χ` 100% | Unmeasured |
| `arithmetic-abs-diff` | 97 / 4.75 | Kernel miss | — | Unmeasured |
| `arithmetic-abs-diff-blind` | 97 / 3.29 | Kernel miss | — | Unmeasured |
| `arithmetic-add` | 1 / 1 | 100% | — | Unmeasured |
| `arithmetic-affine-product` | 97 / 97 | Kernel miss | `χ` 100% | Unmeasured |
| `arithmetic-cube-plus` | 1 / 1 | 100% | — | Unmeasured |
| `arithmetic-cubic-mixed` | 49 / 48.92 | Kernel miss | — | Unmeasured |
| `arithmetic-cubic-product` | 97 / 97 | Kernel miss | — | Unmeasured |
| `arithmetic-floor-product` | 96 / 2.54 | Kernel miss | — | Unmeasured |
| `arithmetic-half-sum` | 1 / 1 | 100% | — | Unmeasured |
| `arithmetic-max` | 97 / 3.20 | Kernel miss | — | Unmeasured |
| `arithmetic-mixed` | 48 / 30.14 | Kernel miss | — | Unmeasured |
| `arithmetic-mul` | 97 / 97 | Kernel miss | `χ` 100% | Unmeasured |
| `arithmetic-parity-cubic` | 97 / 96.90 | Kernel miss | — | Unmeasured |
| `arithmetic-parity-cubic-blind` | 97 / 53.64 | Kernel miss | — | Unmeasured |
| `arithmetic-perm-add` | 96 / 72.68 | Kernel miss | — | Unmeasured |
| `arithmetic-quadratic` | 97 / 97 | Kernel miss | — | Unmeasured |
| `arithmetic-quadratic-linear` | 97 / 97 | Kernel miss | — | Unmeasured |
| `arithmetic-random` | 97 / 70.16 | Kernel miss | — | Unmeasured |
| `arithmetic-square-product` | 97 / 97 | Kernel miss | — | Unmeasured |
| `arithmetic-square-sum` | 1 / 1 | 100% | — | Unmeasured |
| `arithmetic-square-times` | 49 / 48.92 | Kernel miss | `χ` 100% | Unmeasured |
| `arithmetic-sub` | 1 / 1 | 100% | — | Unmeasured |
| `arithmetic-sum-cube` | 97 / 67.87 | Kernel miss | — | Unmeasured |
| `arithmetic-sum-interval` | 97 / 1.26 | Kernel miss | — | Unmeasured |
| `arithmetic-sum-interval-12` | 97 / 1.57 | Kernel miss | — | Unmeasured |
| `arithmetic-sum-interval-2` | 97 / 1.39 | Kernel miss | — | Unmeasured |
| `arithmetic-sum-interval-4` | 97 / 1.48 | Kernel miss | — | Unmeasured |
| `arithmetic-sum-interval-8` | 97 / 1.56 | Kernel miss | — | Unmeasured |
| `arithmetic-sum-pow12` | 97 / 84.89 | Kernel miss | — | Unmeasured |
| `arithmetic-sum-pow16` | 97 / 84.93 | Kernel miss | — | Unmeasured |
| `arithmetic-sum-pow24` | 97 / 64.64 | Kernel miss | — | Unmeasured |
| `arithmetic-sum-pow32` | 97 / 94.36 | Kernel miss | — | Unmeasured |
| `arithmetic-sum-pow4` | 97 / 77.22 | Kernel miss | — | Unmeasured |
| `arithmetic-sum-pow48` | 97 / 2.65 | Kernel miss | — | Unmeasured |
| `arithmetic-sum-pow6` | 97 / 82.98 | Kernel miss | — | Unmeasured |
| `arithmetic-sum-pow8` | 97 / 81.31 | Kernel miss | — | Unmeasured |
| `arithmetic-sum-random-half` | 97 / 1.65 | Kernel miss | — | Unmeasured |
| `arithmetic-sum-square` | 97 / 97 | Kernel miss | — | Unmeasured |
| `arithmetic-sum-squares` | 97 / 1.73 | Kernel miss | — | Unmeasured |
| `division-p17` | 16 / 16 | Kernel miss | `χ` 100% | Unmeasured |
| `division-p193` | 192 / 192 | Kernel miss | `χ` 100% | Unmeasured |
| `power-division-p17-k0` | 1 / 1 | 100% | — | Unmeasured |
| `power-division-p17-k2` | 8 / 6.67 | Kernel miss | `χ` 100% | Unmeasured |
| `power-division-p17-k3` | 16 / 16 | Kernel miss | `χ` 100% | Unmeasured |
| `power-division-p17-k5` | 16 / 16 | Kernel miss | `χ` 100% | Unmeasured |
| `power-division-p97-k0` | 1 / 1 | 100% | — | Unmeasured |
| `power-division-p97-k2` | 48 / 39.71 | Kernel miss | `χ` 100% | Unmeasured |
| `power-division-p97-k3` | 32 / 26.79 | Kernel miss | `χ` 100% | Unmeasured |
| `power-division-p97-k5` | 96 / 96 | Kernel miss | `χ` 100% | Unmeasured |
| `power-division-p193-k0` | 1 / 1 | 100% | — | Unmeasured |
| `power-division-p193-k2` | 96 / 78.66 | Kernel miss | `χ` 100% | Unmeasured |
| `power-division-p193-k3` | 64 / 53.25 | Kernel miss | `χ` 100% | Unmeasured |
| `power-division-p193-k5` | 192 / 192 | Kernel miss | `χ` 100% | Unmeasured |
| `arithmetic-mul-p2-nonunique` | 2 / 25⁄21 | — | `φ(0)=1, φ(1)=9`. Train on the diagonal of `ab mod 2`. 100% at every minimum (infinitely many). | Unmeasured |
| `two-block-equality` | 2 / 2 | — | Identity encoding of `[⌊a/2⌋ = ⌊b/2⌋]` on `{0,1,2,3}`². Train on the diagonal and `(0,1), (2,3), (0,2), (1,3)`. 100% at the unique minimum. | Unmeasured |

The two rank-two proofs and the original rank checks are in
`git show d3f57a650:stress_tests_for_capri_micro.md`. The five additional
sum indicators use PT6's unseen anti-diagonal criterion. The random table has
effective rank above 48.99, exceeding the necessary bound `4704/97`.
[Seen-share bound](review/flat_spectrum.md#rank-above-one-added)
