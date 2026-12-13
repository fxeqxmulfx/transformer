module

public import Transformer.Grokking.FlatSpectrum.QuadReadout
public import Transformer.Grokking.FlatSpectrum.QuadCycleBlocks

/-!
# The every-readout bound for `a² + a b + b²` through scaling blocks

Source: `review/flat_spectrum.md`, XS5 (added). With the generic part bounded by `(9 √p + 7) p`
(`QuadCycleBlocks`) instead of `√(7 p³ √p)` (`QuadCycleEnergy`), for `p ≥ 5`

  `C(a² + a b + b², p) ≤ √((9 √p + 15) p) = O(p^{3/4})`.

As computed in floating point, this is below `p − 1` from `p = 113` on, as
`(9 √p + 15) p / (p − 1)²` decreases, and below `√(8p + √(7 p³ √p))` of `QuadReadout` from
`p = 173` on, as `(9 √p + 7) p / √(7 p³ √p)` decreases.

The generic part is not shown to be `O(p)` here, which would give `C = O(√p)`. Its scaling
blocks have size `p + 1`, and `QuadCycleBlocks` bounds each twisted entry separately by
`O(√p)`. It does not use cancellation between the entries of a row.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum

open Finset

variable {p : ℕ} [Fact p.Prime]

local instance instFactPrimeFiveQuadReadoutBlocks : Fact (Nat.Prime 5) := ⟨by decide⟩

/-- The four-cycle energy of `a² + a b + b²` for centered `h`, through scaling blocks:
`∑_{a, a'} |M(a, a')|² ≤ (9 √p + 15) p ‖h‖⁴` for `p ≥ 5`. -/
theorem sum_sum_norm_sq_taskCorr_quad_le_blocks (hp5 : 5 ≤ p) (h : ZMod p → ℂ)
    (hh : ∑ b, h b = 0) :
    ∑ a, ∑ a', ‖taskCorr (fun a b => a ^ 2 + a * b + b ^ 2) h a a'‖ ^ 2 ≤
      (9 * √p + 15) * p * (∑ b, ‖h b‖ ^ 2) ^ 2 :=
  (sum_sum_norm_sq_taskCorr_quad_le_of hp5 (norm_sum_quadCycleGeneric_le_blocks hp5) h
    hh).trans_eq (by ring)

example := sum_sum_norm_sq_taskCorr_quad_le_blocks (p := 5) (by norm_num) 0 (by simp)

/-- **The every-readout bound for `a² + a b + b²`, `O(p^{3/4})`** (XS5): for `p ≥ 5`, all `ρ`,
`g` and every centered `h`,
`|∑_{a, b} ρ(a² + a b + b²) g(a) h(b)|² ≤ √((9 √p + 15) p) ‖ρ‖² ‖g‖² ‖h‖²`. -/
theorem norm_sum_quad_readout_sq_le_blocks (hp5 : 5 ≤ p) (ρ g h : ZMod p → ℂ)
    (hh : ∑ b, h b = 0) :
    ‖∑ a, ∑ b, ρ (a ^ 2 + a * b + b ^ 2) * g a * h b‖ ^ 2 ≤
      √((9 * √p + 15) * p) * (∑ c, ‖ρ c‖ ^ 2) * (∑ a, ‖g a‖ ^ 2) * (∑ b, ‖h b‖ ^ 2) := by
  have hb := norm_sum_quad_readout_sq_le_of hp5 (norm_sum_quadCycleGeneric_le_blocks hp5) ρ g h hh
  rwa [show (8 * p + (9 * √p + 7) * p : ℝ) = (9 * √p + 15) * p by ring] at hb

example := norm_sum_quad_readout_sq_le_blocks (p := 5) (by norm_num) 1 1 0 (by simp)

end Transformer.Grokking.FlatSpectrum
