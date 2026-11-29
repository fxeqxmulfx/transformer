module

public import Transformer.Rotate90.CapriMini.Bounds

/-!
# Outward dyadic dot products with one rounding

The signed matrices used by the capri-mini adjoint have a common grid.
Accumulate the products on the squared grid and round the sum once.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.DyadicBounds

variable {bits : ℕ} {C : Type*} [Fintype C]

def unroundedProduct (a b : DyadicBounds bits) : ℤ × ℤ :=
  let ll := a.lo * b.lo
  let lh := a.lo * b.hi
  let hl := a.hi * b.lo
  let hh := a.hi * b.hi
  (min (min ll lh) (min hl hh), max (max ll lh) (max hl hh))

def dotBounds (A B : C → DyadicBounds bits) : DyadicBounds bits :=
  let productRange := ∑ i, unroundedProduct (A i) (B i)
  (⟨productRange.1, productRange.2⟩ : DyadicBounds bits).divNat (2 ^ bits)

theorem dotBounds_sound {A B : C → DyadicBounds bits} {a b : C → ℝ}
    (hA : ∀ i, (A i).Holds (a i)) (hB : ∀ i, (B i).Holds (b i)) :
    (dotBounds A B).Holds (∑ i, a i * b i) := by
  let q : ℝ := scaleAt bits
  have hScale : ((2 ^ bits : ℕ) : ℝ) = q := by simp [q, scaleAt]
  have hRaw : (⟨∑ i, lowerProduct (A i) (B i), ∑ i, upperProduct (A i) (B i)⟩ : DyadicBounds bits).Holds
      (q * (∑ i, a i * b i)) := by
    have hTerm (i : C) : (⟨lowerProduct (A i) (B i), upperProduct (A i) (B i)⟩ : DyadicBounds bits).Holds
        (q * (a i * b i)) := by
      unfold Holds
      convert productEndpoints_sound (hA i) (hB i) using 1 <;> simp only [q, mul_assoc, mul_left_comm]
    simpa only [← Finset.mul_sum, sum, sumOn] using sum_sound hTerm
  have h := divNat_sound hRaw (show 0 < (2 : ℕ) ^ bits by positivity)
  rw [hScale, mul_div_cancel_left₀ _ (scaleAt_pos bits).ne'] at h
  unfold dotBounds
  simp only [Prod.fst_sum, Prod.snd_sum]
  exact h

example : (dotBounds (fun _ : Fin 2 => exact (-1) 8) (fun _ => exact 1 8)).Holds
    (∑ _ : Fin 2, (-1 : ℝ) * 1) := by
  exact dotBounds_sound (fun _ => by simpa only [Int.cast_neg, Int.cast_one] using exact_sound (-1) 8)
    (fun _ => by simpa only [Int.cast_one] using exact_sound 1 8)

end Transformer.Rotate90.CapriMini.DyadicBounds
