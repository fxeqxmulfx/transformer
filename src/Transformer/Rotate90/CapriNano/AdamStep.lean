module

public import Transformer.Rotate90.CapriNano.AdamGroup
public import Transformer.Grokking.AdamW.ScalarRecurrence

/-!
# One AdamW update of a group on the grid

The scalar update `scalarNativeStep` on a group of coordinates, from the
checks of `AdamConst`, the digits and the radii.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Finset Transformer.Grokking.AdamW

noncomputable section

variable {κ : Type*} [Fintype κ]

variable {C : AdamConst} {p c Rw Rm Rs Rg Rw' Rm' Rs' dmin qmax dlow j1 j2 E : ℕ} {W M X g W' M' X' : κ → ℕ}
  {w m v γ : κ → ℝ} {κ1 κ2 ε : ℝ}

/-- A sum of norms bounds the norm of a pointwise bounded family. -/
private theorem nrm_le_add {f a b d : κ → ℝ} (h : ∀ k, |f k| ≤ a k + b k + d k) (ha : ∀ k, 0 ≤ a k) (hb : ∀ k, 0 ≤ b k)
    (hd : ∀ k, 0 ≤ d k) : nrm f ≤ nrm a + nrm b + nrm d := by
  have h₁ : nrm f ≤ nrm fun k => a k + b k + d k := nrm_mono fun k => by
    rw [abs_of_nonneg (by linarith [ha k, hb k, hd k] : 0 ≤ a k + b k + d k)]
    exact h k
  have h₂ := nrm_add_le (fun k => a k + b k) d
  have h₃ := nrm_add_le a b
  linarith

private theorem nrm_abs (f : κ → ℝ) : nrm (fun k => |f k|) = nrm f := by
  unfold nrm
  simp only [sq_abs]

theorem GroupNear.weights (hp : p = C.q + C.s) (hB : 0 < C.batch) (hc : C.chunks ≤ C.batch) (ha : C.a ≤ 1000000)
    (hcard : CardBound κ c) (h : GroupNear p Rw Rm Rs W M X w m v)
    (hg : nrm (fun k => γ k - sumDec p C.chunks (g k)) ≤ Rg * ulp p)
    (hR : RadiiOk C c Rw Rm Rs Rg Rw' Rm' Rs' dmin qmax dlow j1 j2) (hκ : Corrections C.q C.k1 C.k2 κ1 κ2)
    (hε : |ε - E * (ulp C.q * ulp C.q)| ≤ ulp C.q * ulp C.q)
    (hk : ∀ k, momentK C (M k) (X k) (g k) (M' k) (X' k) = true)
    (hw : ∀ k, weightK C E dmin qmax (W k) (M' k) (X' k) (W' k) = true) :
    GroupNear C.q Rw' Rm' (Rs' + c) W' M' X'
      (fun k => (1 - C.a / 1000000) * w k - C.a / 100 * (κ1 * (9 / 10 * m k + 1 / 10 * (γ k / C.batch)) /
        (κ2 * Real.sqrt (98 / 100 * v k + 2 / 100 * (γ k / C.batch) ^ 2) + ε)))
      (fun k => 9 / 10 * m k + 1 / 10 * (γ k / C.batch)) (fun k => 98 / 100 * v k + 2 / 100 * (γ k / C.batch) ^ 2) := by
  obtain ⟨hm', hs'⟩ := h.moments hp hB hc hcard hg hR hk
  refine ⟨fun k => by have := h.nonneg k; positivity, ?_, hm', hs'⟩
  have hu := ulp_pos C.q
  have hup : ulp p = ulp C.q / 2 ^ C.s := by rw [ulp, ulp, hp, pow_add, div_div]
  have h1a : (0 : ℝ) ≤ 1 - C.a / 1000000 := by
    have : (C.a : ℝ) ≤ 1000000 := by exact_mod_cast ha
    linarith [div_le_one_of_le₀ this (by norm_num)]
  have f1 : (0 : ℝ) ≤ fx j1 := by rw [fx]; positivity
  have f2 : (0 : ℝ) ≤ fx j2 := by rw [fx]; positivity
  set m' : κ → ℝ := fun k => 9 / 10 * m k + 1 / 10 * (γ k / C.batch)
  set s' : κ → ℝ := fun k => Real.sqrt (98 / 100 * v k + 2 / 100 * (γ k / C.batch) ^ 2)
  have hpt (k : κ) := weightK_spec (w := w k) (m' := m' k) (s' := s' k) (ε := ε) hp ha hκ hR.multipliers hε
    ((abs_le_nrm _ k).trans hs') (momentK_spec hp hB hc (hk k)).2.2 (momentK_spec hp hB hc (hk k)).1.2 (hw k)
  have hsum := nrm_le_add (a := fun k => (1 - C.a / 1000000) * |w k - dec p (p + 10) (W k)|)
    (b := fun k => fx j1 * |m' k - dec C.q (C.q + 10) (M' k)| + fx j2 * |s' k - X' k * ulp C.q|)
    (d := fun _ => fx j1 * (1024 * ulp C.q) + fx j2 * (1025 * ulp C.q) + 2 * ulp C.q)
    (fun k => (hpt k).trans (le_of_eq (by ring))) (fun k => by positivity) (fun k => by positivity) (fun k => by positivity)
  refine hsum.trans ?_
  have b₁ : nrm (fun k => (1 - C.a / 1000000) * |w k - dec p (p + 10) (W k)|) ≤ (1 - C.a / 1000000) * (Rw * ulp p) := by
    rw [nrm_mul, abs_of_nonneg h1a, nrm_abs]
    exact mul_le_mul_of_nonneg_left h.weight h1a
  have b₂ : nrm (fun k => fx j1 * |m' k - dec C.q (C.q + 10) (M' k)| + fx j2 * |s' k - X' k * ulp C.q|) ≤
      fx j1 * (Rm' * ulp C.q) + fx j2 * (((Rs' + c : ℕ) : ℝ) * ulp C.q) := by
    refine (nrm_add_le _ _).trans ?_
    rw [nrm_mul, nrm_mul, nrm_abs, nrm_abs, abs_of_nonneg f1, abs_of_nonneg f2]
    exact add_le_add (mul_le_mul_of_nonneg_left hm' f1) (mul_le_mul_of_nonneg_left hs' f2)
  have b₃ : nrm (fun _ : κ => fx j1 * (1024 * ulp C.q) + fx j2 * (1025 * ulp C.q) + 2 * ulp C.q) ≤
      c * (fx j1 * (1024 * ulp C.q) + fx j2 * (1025 * ulp C.q) + 2 * ulp C.q) :=
    hcard.nrm_le (by positivity) fun _ => by rw [abs_of_nonneg (by positivity)]
  have u₁ := mul_le_mul_of_nonneg_right (mul_fx_le_mulUp (Rm' + 1024 * c) j1) hu.le
  have u₂ := mul_le_mul_of_nonneg_right (mul_fx_le_mulUp (Rs' + c + 1025 * c) j2) hu.le
  have hw' : ((1000000 - C.a : ℕ) * Rw + 1000000 * 2 ^ C.s * (mulUp (Rm' + 1024 * c) j1 +
      mulUp (Rs' + c + 1025 * c) j2 + 2 * c) : ℝ) ≤ 1000000 * 2 ^ C.s * Rw' := by exact_mod_cast hR.weight
  rw [Nat.cast_sub ha] at hw'
  have hfin : (1 - C.a / 1000000) * (Rw * ulp p) + (mulUp (Rm' + 1024 * c) j1 + mulUp (Rs' + c + 1025 * c) j2 + 2 * c) * ulp C.q ≤
      Rw' * ulp C.q := by
    have e1 : (1 - C.a / 1000000) * (Rw * ulp p) + (mulUp (Rm' + 1024 * c) j1 + mulUp (Rs' + c + 1025 * c) j2 + 2 * c) * ulp C.q =
        (((1000000 : ℕ) - C.a : ℝ) * Rw + 1000000 * 2 ^ C.s * (mulUp (Rm' + 1024 * c) j1 + mulUp (Rs' + c + 1025 * c) j2 + 2 * c)) *
          (ulp C.q / (1000000 * 2 ^ C.s)) := by
      rw [hup]
      push_cast
      field_simp
    have e2 : Rw' * ulp C.q = 1000000 * 2 ^ C.s * Rw' * (ulp C.q / (1000000 * 2 ^ C.s)) := by
      field_simp
    rw [e1, e2]
    exact mul_le_mul_of_nonneg_right hw' (by positivity)
  push_cast at u₁ u₂ b₂
  linarith

/-- The update of a group in the form of the native step at clock `t`. -/
theorem native_step_eq (t B : ℕ) (a w m v γ : ℝ) :
    let s := scalarNativeStep (9 / 10) (98 / 100) (1 / 100000000) (1 / 10000) (a / 100) ⟨w, m, v, t⟩ (γ / B)
    s.parameter = (1 - a / 1000000) * w - a / 100 * (1 / (1 - (9 / 10) ^ (t + 1)) * (9 / 10 * m + 1 / 10 * (γ / B)) /
        (1 / Real.sqrt (1 - (98 / 100) ^ (t + 1)) * Real.sqrt (98 / 100 * v + 2 / 100 * (γ / B) ^ 2) + 1 / 100000000)) ∧
      s.moment = 9 / 10 * m + 1 / 10 * (γ / B) ∧ s.variance = 98 / 100 * v + 2 / 100 * (γ / B) ^ 2 := by
  have e1 : (1 : ℝ) - 9 / 10 = 1 / 10 := by norm_num
  have e2 : (1 : ℝ) - 98 / 100 = 2 / 100 := by norm_num
  have h0 : (0 : ℝ) ≤ 1 - (98 / 100) ^ (t + 1) := sub_nonneg.2 (pow_le_one₀ (by norm_num) (by norm_num))
  refine ⟨?_, ?_, ?_⟩
  · change (1 - a / 100 * (1 / 10000)) * w - a / 100 * nextBufferDirection (9 / 10) (98 / 100) (1 / 100000000) m v (γ / B) t = _
    rw [nextBufferDirection, e1, e2, Real.sqrt_div' _ h0]
    ring
  · change 9 / 10 * m + (1 - 9 / 10) * (γ / B) = _
    rw [e1]
  · change 98 / 100 * v + (1 - 98 / 100) * (γ / B) ^ 2 = _
    rw [e2]

end

end Transformer.Rotate90.CapriNano
