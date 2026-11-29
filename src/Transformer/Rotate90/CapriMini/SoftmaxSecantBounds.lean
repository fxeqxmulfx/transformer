module

public import Transformer.Rotate90.CapriMini.SoftmaxBounds
public import Mathlib.Analysis.Calculus.Deriv.MeanValue
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv

/-! # Finite differences of the capri-mini softmax

A shared exponent slope occurs in the numerator difference and the
normalizer difference. Keep that slope available for signed readout sums.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini

theorem exp_difference_coefficient (a b : ℝ) :
    ∃ q, Real.exp (min a b) ≤ q ∧ q ≤ Real.exp (max a b) ∧
      Real.exp a - Real.exp b = q * (a - b) := by
  have ordered (x y : ℝ) (hxy : x < y) :
      ∃ q, Real.exp x ≤ q ∧ q ≤ Real.exp y ∧ Real.exp y - Real.exp x = q * (y - x) := by
    obtain ⟨c, hc, hSlope⟩ := exists_deriv_eq_slope Real.exp hxy Real.continuous_exp.continuousOn
      Real.differentiable_exp.differentiableOn
    rw [Real.deriv_exp] at hSlope
    refine ⟨Real.exp c, Real.exp_le_exp.2 hc.1.le, Real.exp_le_exp.2 hc.2.le, ?_⟩
    exact (div_eq_iff (sub_ne_zero.mpr (ne_of_gt hxy))).1 hSlope.symm
  rcases lt_trichotomy a b with h | h | h
  · obtain ⟨q, hl, hu, hd⟩ := ordered a b h
    refine ⟨q, ?_, ?_, ?_⟩
    · simpa only [min_eq_left h.le] using hl
    · simpa only [max_eq_right h.le] using hu
    · linarith
  · subst b
    exact ⟨Real.exp a, by simp, by simp, by simp⟩
  · obtain ⟨q, hl, hu, hd⟩ := ordered b a h
    refine ⟨q, ?_, ?_, hd⟩
    · simpa only [min_eq_right h.le] using hl
    · simpa only [max_eq_left h.le] using hu

theorem softmax_difference {C : Type*} [Fintype C] (z z₀ : C → ℝ) (i : C) :
    let total := ∑ j, Real.exp (z j)
    let total₀ := ∑ j, Real.exp (z₀ j)
    let delta := fun j => Real.exp (z j) - Real.exp (z₀ j)
    Real.exp (z i) / total - Real.exp (z₀ i) / total₀ =
      (delta i - (Real.exp (z₀ i) / total₀) * (∑ j, delta j)) / total := by
  dsimp only
  let s := ∑ j, Real.exp (z j)
  let s₀ := ∑ j, Real.exp (z₀ j)
  have hs : 0 < s := Finset.sum_pos (fun j _ => Real.exp_pos (z j)) ⟨i, Finset.mem_univ i⟩
  have hs₀ : 0 < s₀ := Finset.sum_pos (fun j _ => Real.exp_pos (z₀ j)) ⟨i, Finset.mem_univ i⟩
  rw [Finset.sum_sub_distrib]
  change Real.exp (z i) / s - Real.exp (z₀ i) / s₀ =
    ((Real.exp (z i) - Real.exp (z₀ i)) - (Real.exp (z₀ i) / s₀) * (s - s₀)) / s
  field_simp [hs.ne', hs₀.ne']
  ring


noncomputable def softmaxValue {C : Type*} [Fintype C] (z : C → ℝ) (i : C) : ℝ :=
  Real.exp (z i) / ∑ j, Real.exp (z j)

theorem softmaxValue_shift {C : Type*} [Fintype C] (z : C → ℝ) (s : ℝ) :
    softmaxValue (fun i => z i - s) = softmaxValue z := by
  funext i
  simp only [softmaxValue, Real.exp_sub]
  rw [← Finset.sum_div, div_div_div_cancel_right₀ (Real.exp_ne_zero s)]

/-- Normalize the exponential secants using the actual softmax denominator. -/
def softmaxSecantSlopes {n bits : ℕ} (E E₀ : Vector (DyadicBounds bits) n) :
    Option (Vector (DyadicBounds bits) n) :=
  let total := DyadicBounds.sum E.get
  if 0 < total.lo then
    let reciprocal := total.recip
    some (Vector.ofFn fun q =>
      (⟨min (E.get q).lo (E₀.get q).lo, max (E.get q).hi (E₀.get q).hi⟩ : DyadicBounds bits).mul reciprocal)
  else none

theorem softmaxSecantSlopes_sound {n bits : ℕ} {E E₀ K : Vector (DyadicBounds bits) n}
    {z z₀ : Fin n → ℝ} (he : ∀ q, (E.get q).Holds (Real.exp (z q)))
    (he₀ : ∀ q, (E₀.get q).Holds (Real.exp (z₀ q)))
    (hk : softmaxSecantSlopes E E₀ = some K) :
    ∃ omega : Fin n → ℝ, (∀ q, (K.get q).Holds (omega q)) ∧
      ∀ q, softmaxValue z q - softmaxValue z₀ q = omega q * (z q - z₀ q) -
        softmaxValue z₀ q * ∑ j, omega j * (z j - z₀ j) := by
  classical
  dsimp only [softmaxSecantSlopes] at hk
  split at hk
  next hpos =>
    injection hk with hK
    subst K
    choose slope hlo hhi hs using fun q => exp_difference_coefficient (z q) (z₀ q)
    let total := ∑ j, Real.exp (z j)
    have hR := DyadicBounds.recip_sound (DyadicBounds.sum_sound he) hpos
    refine ⟨fun q => slope q / total, ?_, ?_⟩
    · intro q
      simp only [Vector.get_ofFn, div_eq_mul_inv]
      apply DyadicBounds.mul_sound _ hR
      change (((min (E.get q).lo (E₀.get q).lo : ℤ) : ℝ) ≤ _ ∧
        _ ≤ ((max (E.get q).hi (E₀.get q).hi : ℤ) : ℝ))
      push_cast
      have hS := (DyadicBounds.scaleAt_pos bits).le
      rcases le_total (z q) (z₀ q) with h | h
      · refine ⟨(min_le_left _ _).trans ((he q).1.trans ?_),
          (mul_le_mul_of_nonneg_left ?_ hS).trans ((he₀ q).2.trans (le_max_right _ _))⟩
        · exact mul_le_mul_of_nonneg_left (by simpa only [min_eq_left h] using hlo q) hS
        · simpa only [max_eq_right h] using hhi q
      · refine ⟨(min_le_right _ _).trans ((he₀ q).1.trans ?_),
          (mul_le_mul_of_nonneg_left ?_ hS).trans ((he q).2.trans (le_max_left _ _))⟩
        · exact mul_le_mul_of_nonneg_left (by simpa only [min_eq_right h] using hlo q) hS
        · simpa only [max_eq_left h] using hhi q
    · intro q
      rw [show softmaxValue z q - softmaxValue z₀ q = _ from softmax_difference z z₀ q]
      have hFactor (j : Fin n) : (slope j / total) * (z j - z₀ j) =
          (Real.exp (z j) - Real.exp (z₀ j)) / total := by
        rw [div_mul_eq_mul_div, ← hs j]
      simp_rw [hFactor]
      rw [← Finset.sum_div]
      dsimp only [softmaxValue]
      ring
  next => simp at hk

example :
    let E := Vector.ofFn fun _ : Fin 2 => DyadicBounds.exact 1 8
    ((softmaxSecantSlopes E E).map fun K => ((K.get 0).lo, (K.get 0).hi)) = some (128, 128) := by
  decide +kernel

end Transformer.Rotate90.CapriMini
