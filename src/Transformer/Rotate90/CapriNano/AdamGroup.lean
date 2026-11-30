module

public import Transformer.Rotate90.CapriNano.AdamCoord

/-!
# Radii of a group of coordinates
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Finset

noncomputable section

variable {κ : Type*} [Fintype κ]

/-- The digits of a group of weights and moments with Euclidean radii. -/
structure GroupNear (p Rw Rm Rs : ℕ) (W M X : κ → ℕ) (w m v : κ → ℝ) : Prop where
  nonneg : ∀ k, 0 ≤ v k
  weight : nrm (fun k => w k - dec p (p + 10) (W k)) ≤ Rw * ulp p
  moment : nrm (fun k => m k - dec p (p + 10) (M k)) ≤ Rm * ulp p
  root : nrm (fun k => Real.sqrt (v k) - X k * ulp p) ≤ Rs * ulp p

/-- A bound of the square root of the number of coordinates. -/
def CardBound (κ : Type*) [Fintype κ] (c : ℕ) : Prop := Fintype.card κ ≤ c ^ 2

theorem CardBound.nrm_le {c : ℕ} (hc : CardBound κ c) {f : κ → ℝ} {b : ℝ} (hb : 0 ≤ b) (h : ∀ k, |f k| ≤ b) :
    nrm f ≤ c * b := by
  refine Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩
  have h₁ : ∑ k, f k ^ 2 ≤ ∑ _k : κ, b ^ 2 := sum_le_sum fun k _ => sq_le_sq' (abs_le.1 (h k)).1 (abs_le.1 (h k)).2
  have h₂ : (Fintype.card κ : ℝ) ≤ c ^ 2 := by exact_mod_cast hc
  rw [sum_const, card_univ, nsmul_eq_mul] at h₁
  nlinarith [sq_nonneg b]

/-- Minkowski for two groups with weights. -/
private theorem nrm_sqrt_le (α β : ℝ) (hα : 0 ≤ α) (hβ : 0 ≤ β) {f g : κ → ℝ} {F G : ℝ} (hf : nrm f ≤ F) (hg : nrm g ≤ G) :
    nrm (fun k => Real.sqrt (α * f k ^ 2 + β * g k ^ 2)) ≤ Real.sqrt (α * F ^ 2 + β * G ^ 2) := by
  have e : nrm (fun k => Real.sqrt (α * f k ^ 2 + β * g k ^ 2)) = Real.sqrt (α * nrm f ^ 2 + β * nrm g ^ 2) := by
    rw [nrm_sq, nrm_sq, nrm, mul_sum, mul_sum, ← sum_add_distrib]
    congr 1
    exact sum_congr rfl fun k _ => Real.sq_sqrt (by positivity)
  rw [e]
  have h₁ := pow_le_pow_left₀ (nrm_nonneg f) hf 2
  have h₂ := pow_le_pow_left₀ (nrm_nonneg g) hg 2
  gcongr

/-- The checks of the radii after an update. -/
structure RadiiOk (C : AdamConst) (c Rw Rm Rs Rg Rw' Rm' Rs' dmin qmax dlow j1 j2 : ℕ) : Prop where
  moment : 9 * C.batch * Rm + Rg + 10 * C.batch * 2 ^ C.s * c ≤ 10 * C.batch * 2 ^ C.s * Rm'
  root : 49 * C.batch ^ 2 * Rs ^ 2 + Rg ^ 2 ≤ 50 * C.batch ^ 2 * 2 ^ (2 * C.s) * Rs' ^ 2
  weight : (1000000 - C.a) * Rw + 1000000 * 2 ^ C.s * (mulUp (Rm' + 1024 * c) j1 + mulUp (Rs' + c + 1025 * c) j2 + 2 * c) ≤
    1000000 * 2 ^ C.s * Rw'
  multipliers : Multipliers C (Rs' + c) dmin qmax dlow j1 j2

variable {C : AdamConst} {p c Rw Rm Rs Rg Rw' Rm' Rs' dmin qmax dlow j1 j2 E : ℕ} {W M X g W' M' X' : κ → ℕ}
  {w m v γ : κ → ℝ} {κ1 κ2 ε : ℝ}

theorem GroupNear.moments (hp : p = C.q + C.s) (hB : 0 < C.batch) (hc : C.chunks ≤ C.batch) (hcard : CardBound κ c)
    (h : GroupNear p Rw Rm Rs W M X w m v) (hg : nrm (fun k => γ k - sumDec p C.chunks (g k)) ≤ Rg * ulp p)
    (hR : RadiiOk C c Rw Rm Rs Rg Rw' Rm' Rs' dmin qmax dlow j1 j2)
    (hk : ∀ k, momentK C (M k) (X k) (g k) (M' k) (X' k) = true) :
    nrm (fun k => 9 / 10 * m k + 1 / 10 * (γ k / C.batch) - dec C.q (C.q + 10) (M' k)) ≤ Rm' * ulp C.q ∧
      nrm (fun k => Real.sqrt (98 / 100 * v k + 2 / 100 * (γ k / C.batch) ^ 2) - X' k * ulp C.q) ≤
        ((Rs' + c : ℕ) : ℝ) * ulp C.q := by
  have hBr : (0 : ℝ) < C.batch := by exact_mod_cast hB
  have hu := ulp_pos C.q
  have hup : ulp p = ulp C.q / 2 ^ C.s := by rw [ulp, ulp, hp, pow_add, div_div]
  have hs0 : (0 : ℝ) < 2 ^ C.s := by positivity
  have hg' : nrm (fun k => γ k / C.batch - sumDec p C.chunks (g k) / C.batch) ≤ Rg * ulp p / C.batch := by
    have e : (fun k => γ k / C.batch - sumDec p C.chunks (g k) / C.batch) =
        fun k => 1 / (C.batch : ℝ) * (γ k - sumDec p C.chunks (g k)) := by funext k; ring
    rw [e, nrm_mul, abs_of_pos (by positivity), one_div, inv_mul_eq_div]
    exact div_le_div_of_nonneg_right hg hBr.le
  constructor
  · have e : (fun k => 9 / 10 * m k + 1 / 10 * (γ k / C.batch) - dec C.q (C.q + 10) (M' k)) = fun k =>
        (9 / 10 * (m k - dec p (p + 10) (M k)) + 1 / 10 * (γ k / C.batch - sumDec p C.chunks (g k) / C.batch)) +
          (9 / 10 * dec p (p + 10) (M k) + 1 / 10 * (sumDec p C.chunks (g k) / C.batch) - dec C.q (C.q + 10) (M' k)) := by
      funext k
      ring
    rw [e]
    refine (nrm_add_le _ _).trans ?_
    have i₁ := nrm_add_le (fun k => 9 / 10 * (m k - dec p (p + 10) (M k)))
      (fun k => 1 / 10 * (γ k / C.batch - sumDec p C.chunks (g k) / C.batch))
    rw [nrm_mul, nrm_mul, abs_of_pos (by norm_num), abs_of_pos (by norm_num)] at i₁
    have i₂ := hcard.nrm_le hu.le fun k => (momentK_spec hp hB hc (hk k)).1.1
    have hm := hR.moment
    have hm' : (9 * C.batch * Rm + Rg + 10 * C.batch * 2 ^ C.s * c : ℝ) ≤ 10 * C.batch * 2 ^ C.s * Rm' := by
      exact_mod_cast hm
    have hfin : 9 / 10 * (Rm * ulp p) + 1 / 10 * (Rg * ulp p / C.batch) + c * ulp C.q ≤ Rm' * ulp C.q := by
      rw [hup]
      have e2 : 9 / 10 * (Rm * (ulp C.q / 2 ^ C.s)) + 1 / 10 * (Rg * (ulp C.q / 2 ^ C.s) / C.batch) + c * ulp C.q =
          (9 * C.batch * Rm + Rg + 10 * C.batch * 2 ^ C.s * c) * (ulp C.q / (10 * C.batch * 2 ^ C.s)) := by
        field_simp
      have e3 : Rm' * ulp C.q = 10 * C.batch * 2 ^ C.s * Rm' * (ulp C.q / (10 * C.batch * 2 ^ C.s)) := by
        field_simp
      rw [e2, e3]
      exact mul_le_mul_of_nonneg_right hm' (by positivity)
    linarith [h.moment]
  · set rhat : κ → ℝ := fun k =>
      Real.sqrt (98 / 100 * (X k * ulp p) ^ 2 + 2 / 100 * (sumDec p C.chunks (g k) / C.batch) ^ 2)
    have e : (fun k => Real.sqrt (98 / 100 * v k + 2 / 100 * (γ k / C.batch) ^ 2) - X' k * ulp C.q) = fun k =>
        (Real.sqrt (98 / 100 * v k + 2 / 100 * (γ k / C.batch) ^ 2) - rhat k) + (rhat k - X' k * ulp C.q) := by
      funext k
      ring
    rw [e, Nat.cast_add, add_mul]
    refine (nrm_add_le _ _).trans (add_le_add ?_ (hcard.nrm_le hu.le fun k => (momentK_spec hp hB hc (hk k)).2.1))
    have i₁ : nrm (fun k => Real.sqrt (98 / 100 * v k + 2 / 100 * (γ k / C.batch) ^ 2) - rhat k) ≤
        nrm fun k => Real.sqrt (98 / 100 * (Real.sqrt (v k) - X k * ulp p) ^ 2 +
          2 / 100 * (γ k / C.batch - sumDec p C.chunks (g k) / C.batch) ^ 2) := by
      refine nrm_mono fun k => ?_
      rw [abs_of_nonneg (Real.sqrt_nonneg (98 / 100 * (Real.sqrt (v k) - X k * ulp p) ^ 2 +
        2 / 100 * (γ k / C.batch - sumDec p C.chunks (g k) / C.batch) ^ 2))]
      have := abs_sqrt_sub_le (98 / 100) (2 / 100) (Real.sqrt (v k)) (γ k / C.batch) (X k * ulp p)
        (sumDec p C.chunks (g k) / C.batch) (by norm_num) (by norm_num)
      rwa [Real.sq_sqrt (h.nonneg k)] at this
    have i₂ := nrm_sqrt_le (98 / 100) (2 / 100) (by norm_num) (by norm_num) h.root hg'
    refine i₁.trans (i₂.trans (Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩))
    have hr' : (49 * C.batch ^ 2 * Rs ^ 2 + Rg ^ 2 : ℝ) ≤ 50 * C.batch ^ 2 * 2 ^ (2 * C.s) * Rs' ^ 2 := by
      exact_mod_cast hR.root
    rw [hup]
    have e2 : 98 / 100 * (Rs * (ulp C.q / 2 ^ C.s)) ^ 2 + 2 / 100 * (Rg * (ulp C.q / 2 ^ C.s) / C.batch) ^ 2 =
        (49 * C.batch ^ 2 * Rs ^ 2 + Rg ^ 2) * (ulp C.q ^ 2 / (50 * C.batch ^ 2 * 2 ^ (2 * C.s))) := by
      rw [two_mul, pow_add]
      field_simp
      ring
    have e3 : (Rs' * ulp C.q) ^ 2 = 50 * C.batch ^ 2 * 2 ^ (2 * C.s) * Rs' ^ 2 *
        (ulp C.q ^ 2 / (50 * C.batch ^ 2 * 2 ^ (2 * C.s))) := by
      field_simp
    rw [e2, e3]
    exact mul_le_mul_of_nonneg_right hr' (by positivity)

end

end Transformer.Rotate90.CapriNano
