module

public import Transformer.Rotate90.CapriMini.DotProductBounds

/-! # Dot products of coarse coefficients and full-grid differences -/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.DyadicBounds

variable {bits small : ℕ} {C D : Type*} [Fintype C] [Fintype D]

/-- Keep the product on the squared grid when it will be used as a coefficient. -/
def mulUnrounded (A B : DyadicBounds small) : DyadicBounds (small + small) :=
  let (lo, hi) := unroundedProduct A B
  ⟨lo, hi⟩

theorem mulUnrounded_sound {A B : DyadicBounds small} {a b : ℝ}
    (hA : A.Holds a) (hB : B.Holds b) : (A.mulUnrounded B).Holds (a * b) := by
  have hg : (scaleAt (small + small) : ℝ) * (a * b) =
      (scaleAt small : ℝ) * a * ((scaleAt small : ℝ) * b) := by
    simp only [scaleAt, pow_add, Int.cast_mul]
    ring
  rw [mulUnrounded, unroundedProduct_eq_endpoints, Holds, hg]
  exact productEndpoints_sound hA hB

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

/-- Round the sum of a group of mixed-grid dot products once, after accumulating
all signed products on the product grid. -/
def mixedDotBoundsSum (A : C → D → DyadicBounds small) (B : C → D → DyadicBounds bits) : DyadicBounds bits :=
  let products := ∑ i, ∑ j, signedProductEndpoints (A i j).lo (A i j).hi (B i j).lo (B i j).hi
  (⟨products.1, products.2⟩ : DyadicBounds bits).divPow2 small

theorem mixedDotBoundsSum_sound {A : C → D → DyadicBounds small} {B : C → D → DyadicBounds bits}
    {a b : C → D → ℝ} (hA : ∀ i j, (A i j).Holds (a i j)) (hB : ∀ i j, (B i j).Holds (b i j)) :
    (mixedDotBoundsSum A B).Holds (∑ i, ∑ j, a i j * b i j) := by
  have h := mixedDotBounds_sound (C := C × D) (fun ij => hA ij.1 ij.2) (fun ij => hB ij.1 ij.2)
  simpa only [mixedDotBounds, Fintype.sum_prod_type, mixedDotBoundsSum] using h

example : (mulUnrounded (exact 2 8) (exact 3 8)).Holds (6 : ℝ) := by
  norm_num [mulUnrounded, unroundedProduct_eq_endpoints, lowerProduct, upperProduct, exact, Holds, scaleAt]

example : (mixedDotBoundsSum (fun (_ : Fin 2) (_ : Fin 2) => exact 2 8)
    (fun _ _ => exact 3 16)).Holds (∑ _ : Fin 2, ∑ _ : Fin 2, (2 : ℝ) * 3) :=
  mixedDotBoundsSum_sound (fun _ _ => exact_sound 2 8) (fun _ _ => exact_sound 3 16)

end Transformer.Rotate90.CapriMini.DyadicBounds
