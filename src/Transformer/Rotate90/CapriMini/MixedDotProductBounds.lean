module

public import Transformer.Rotate90.CapriMini.DotProductBounds

/-! # Dot products of coarse coefficients and full-grid differences -/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.DyadicBounds

variable {bits small : ℕ} {C : Type*} [Fintype C]

/-- Accumulate on the product of the grids, then round onto the source grid. -/
def mixedDotBounds (A : C → DyadicBounds small) (B : C → DyadicBounds bits) :
    DyadicBounds bits :=
  let productRange := ∑ i, signedProductEndpoints (A i).lo (A i).hi (B i).lo (B i).hi
  (⟨productRange.1, productRange.2⟩ : DyadicBounds bits).divPow2 small

theorem mixedDotBounds_sound {A : C → DyadicBounds small} {B : C → DyadicBounds bits}
    {a b : C → ℝ} (hA : ∀ i, (A i).Holds (a i)) (hB : ∀ i, (B i).Holds (b i)) :
    (mixedDotBounds A B).Holds (∑ i, a i * b i) := by
  let q : ℝ := scaleAt small
  let s : ℝ := scaleAt bits
  let ticks i : DyadicBounds bits := ⟨(A i).lo, (A i).hi⟩
  have hs (i : C) : s * (q * a i / s) = q * a i := by
    have hS : s ≠ 0 := (scaleAt_pos bits).ne'
    calc
      s * (q * a i / s) = (q * a i * s) / s := by ring
      _ = q * a i := mul_div_cancel_right₀ _ hS
  have hGrid (i : C) : (ticks i).Holds (q * a i / s) := by
    change ((A i).lo : ℝ) ≤ s * (q * a i / s) ∧ s * (q * a i / s) ≤ ((A i).hi : ℝ)
    rw [hs]
    exact hA i
  have hRaw : (⟨∑ i, lowerProduct (ticks i) (B i), ∑ i, upperProduct (ticks i) (B i)⟩ :
      DyadicBounds bits).Holds (q * ∑ i, a i * b i) := by
    have hTerm (i : C) : (⟨lowerProduct (ticks i) (B i), upperProduct (ticks i) (B i)⟩ :
        DyadicBounds bits).Holds (q * (a i * b i)) := by
      have h := productEndpoints_sound (hGrid i) (hB i)
      change (lowerProduct (ticks i) (B i) : ℝ) ≤ s * (q * a i / s) * (s * b i) ∧
        s * (q * a i / s) * (s * b i) ≤ (upperProduct (ticks i) (B i) : ℝ) at h
      rw [hs] at h
      change _ ≤ s * (q * (a i * b i)) ∧ s * (q * (a i * b i)) ≤ _
      simpa only [mul_assoc, mul_left_comm] using h
    simpa only [← Finset.mul_sum, sum, sumOn] using sum_sound hTerm
  have h := divNat_sound hRaw (show 0 < (2 : ℕ) ^ small by positivity)
  have hScale : ((2 ^ small : ℕ) : ℝ) = q := by simp [q, scaleAt]
  rw [hScale, mul_div_cancel_left₀ _ (scaleAt_pos small).ne'] at h
  simpa only [mixedDotBounds, divPow2_eq_divNat, signedProductEndpoints_eq, Prod.fst_sum,
    Prod.snd_sum, lowerProduct, upperProduct, fourProductEndpoints, ticks] using h

end Transformer.Rotate90.CapriMini.DyadicBounds
