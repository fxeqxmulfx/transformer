module

public import Transformer.Capri.Defs
public import Transformer.Rotate90.CapriMicro.EmbeddingScale
public import Transformer.Rotate90.CapriNano.Softmax

/-!
# Score normalization before SSMax

Source: Field Notes, “Normalization order and residual scaling matter — Part 2”,
“Can we remove the division by √d?”, and the scalar division reference in
`experiments/capri/src/engine/milli_division/cpu/reference.rs`.
-/

@[expose] public section

namespace Transformer.CapriMilli

open Landscape.Neural (rmsNorm)
open Rotate90.CapriMicro (rmsNorm_mul)
open Rotate90.CapriNano (softmax)

/-- Part 2's score identity. The head-width divisor in a visible score row
can be moved into the score RMSNorm epsilon. -/
theorem scoreRMSNorm_removeHeadScale {ι : Type*} [Fintype ι]
    {d : ℝ} (hd : 0 < d) (eps : ℝ) (scores : ι → ℝ) :
    rmsNorm eps (fun j => scores j / Real.sqrt d) = rmsNorm (d * eps) scores := by
  have hInv : 0 < (Real.sqrt d)⁻¹ := inv_pos.mpr (Real.sqrt_pos.mpr hd)
  calc
    rmsNorm eps (fun j => scores j / Real.sqrt d) =
        rmsNorm eps (fun j => (Real.sqrt d)⁻¹ * scores j) := by
      simp only [div_eq_mul_inv, mul_comm]
    _ = rmsNorm (eps / ((Real.sqrt d)⁻¹) ^ 2) scores := rmsNorm_mul hInv eps scores
    _ = rmsNorm (d * eps) scores := by rw [inv_pow, div_inv_eq_mul, Real.sq_sqrt hd.le, mul_comm]

example (scores : Fin 2 → ℝ) :
    rmsNorm 1 (fun j => scores j / Real.sqrt 4) = rmsNorm 4 scores := by
  simpa only [mul_one] using scoreRMSNorm_removeHeadScale (by norm_num : (0 : ℝ) < 4) 1 scores

/-- Score RMSNorm followed by SSMax in Field Notes “Capri-Milli v1”. There
are `t + 1` visible keys on query row `t`; its multiplier is `scale * ln(t + e)`. -/
noncomputable def beforeSSMaxWeights {t : ℕ} (eps scale : ℝ)
    (scores : Fin (t + 1) → ℝ) : Fin (t + 1) → ℝ :=
  softmax (fun j => scale * Capri.ssmaxRowLog t * rmsNorm eps scores j)

/-- On the second query, the logit gap determines the odds of its two visible
keys with position factor `ln(1 + e)` (Field Notes “Where does a token go?”). -/
theorem secondRow_weight_ratio (eps scale : ℝ) (scores : Fin 2 → ℝ) :
    beforeSSMaxWeights eps scale scores 1 / beforeSSMaxWeights eps scale scores 0 =
      Real.exp (scale * Real.log (1 + Real.exp 1) *
        (rmsNorm eps scores 1 - rmsNorm eps scores 0)) := by
  let z := fun j => scale * Capri.ssmaxRowLog 1 * rmsNorm eps scores j
  have hsum : 0 < ∑ j, Real.exp (z j) :=
    Finset.sum_pos (fun j _ => Real.exp_pos (z j)) Finset.univ_nonempty
  change (Real.exp (z 1) / _) / (Real.exp (z 0) / _) = _
  rw [show scale * Real.log (1 + Real.exp 1) *
      (rmsNorm eps scores 1 - rmsNorm eps scores 0) = z 1 - z 0 by
    simp [z, Capri.ssmaxRowLog, mul_sub], Real.exp_sub]
  change (_ / ∑ j, Real.exp (z j)) / (_ / ∑ j, Real.exp (z j)) = _
  field_simp [hsum.ne', (Real.exp_pos (z 0)).ne']

/-- Part 2's change of epsilon preserves every attention weight in bit 8192,
including the effect of the learned SSMax scale. -/
theorem beforeSSMaxWeights_removeHeadScale (shape : Capri.Shape) {t : ℕ}
    (eps scale : ℝ) (scores : Fin (t + 1) → ℝ) :
    beforeSSMaxWeights eps scale (fun j => scores j / Real.sqrt shape.headWidth) =
      beforeSSMaxWeights ((shape.headWidth : ℝ) * eps) scale scores := by
  have hWidth : 0 < (shape.headWidth : ℝ) := by
    exact_mod_cast Nat.mul_pos (by decide : 0 < 2) shape.bands.pos
  unfold beforeSSMaxWeights
  rw [scoreRMSNorm_removeHeadScale hWidth]

example (scale : ℝ) (scores : Fin 2 → ℝ) :
    beforeSSMaxWeights (1 / 100000) scale (fun j => scores j / Real.sqrt 32) =
      beforeSSMaxWeights (1 / 3125) scale scores := by
  have h := beforeSSMaxWeights_removeHeadScale ⟨97, 1, 16, 32, 2, none⟩ (1 / 100000) scale scores
  norm_num [Capri.Shape.headWidth] at h ⊢
  exact h

end Transformer.CapriMilli
