module

public import Transformer.Rotate90.CapriMini.AdjointGradient
public import Transformer.Rotate90.CapriNano.Mat
public import Transformer.Rotate90.CapriNano.Soft

/-!
# The logit cotangent of one row on the grid
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset

noncomputable section

/-- The digits of the softmax residual, from the logits' digits. -/
def cotK (p N s ζ t : ℕ) (Z : List ℕ) (k : List ℕ → Bool) : Bool :=
  force (Nat.add s 7) fun h => force (Nat.add (Nat.add p h) 8) fun W => force (Nat.pow 2 W) fun one =>
  force (Nat.sub (Nat.pow 2 (Nat.add p 10)) (Nat.pow 2 (Nat.add p 6))) fun c =>
  force (Nat.pow 2 (Nat.add p 7)) fun lim =>
  guard (Nat.ble (Nat.mul ζ 256) (Nat.pow 2 p)) <|
  expsK p W one N h c lim Z fun es => force (sumL es) fun S => force (Nat.pow 2 (Nat.add p 10)) fun G =>
  softK p G S t es 0 k

/-- The cotangent of the logits `z` with answer `t`. -/
def cotangent (z : Token → ℝ) (t : Token) : Token → ℝ := lossCotangent (softmax z) t

private theorem softmax_add (z : Token → ℝ) (c : ℝ) (q : Token) :
    softmax z q = Real.exp (z q + c) / ∑ j, Real.exp (z j + c) := by
  simp only [Real.exp_add, ← sum_mul]
  rw [mul_div_mul_right _ _ (Real.exp_pos c).ne']
  rfl

private theorem abs_cotangent_sub_le {z z' : Token → ℝ} {ζ : ℝ} (hζ : ζ ≤ 1 / 256) (h : ∀ q, |z q - z' q| ≤ ζ) (t q : Token) :
    |cotangent z t q - cotangent z' t q| ≤ 129 / 64 * ζ * |cotangent z' t q| := by
  have e : cotangent z t q - cotangent z' t q = softmax z q - softmax z' q := by
    simp only [cotangent, lossCotangent, sub_sub_sub_cancel_right]
  rw [e]
  by_cases hq : q = t
  · have h1 : |cotangent z' t q| = 1 - softmax z' t := by
      rw [cotangent, lossCotangent, hq, ite_eq_left rfl, abs_sub_comm,
        abs_of_nonneg (sub_nonneg.2 (softmax_le_one z' t))]
    rw [h1, hq]
    exact abs_softmax_answer_sub_le hζ h t
  · have h1 : |cotangent z' t q| = softmax z' q := by
      rw [cotangent, lossCotangent, ite_eq_right hq, sub_zero, abs_of_pos (softmax_pos z' q)]
    rw [h1]
    exact abs_softmax_sub_le hζ h q

private theorem dec_add_64 {p Z : ℕ} (h : 2 ^ (p + 10) - 2 ^ (p + 6) ≤ Z) :
    dec p (p + 10) Z + 64 = (Z - (2 ^ (p + 10) - 2 ^ (p + 6)) : ℕ) * ulp p := by
  have h2 : 2 ^ (p + 6) ≤ 2 ^ (p + 10) := Nat.pow_le_pow_right (by norm_num) (by omega)
  rw [Nat.cast_sub h, Nat.cast_sub h2, dec, ulp]
  push_cast
  rw [pow_add 2 p 6]
  field_simp
  ring

theorem cotK_spec {p N s ζ : ℕ} {t : Token} {Z : List ℕ} {z : Token → ℝ} (hs : 1 ≤ s)
    (hN : 2 ^ (p + (s + 7) + 8) ≤ (N + 1).factorial * 2 ^ (s * (N + 1))) (hZ : Z.length = 97)
    (hz : ∀ q, |z q - (vec p Z : Token → ℝ) q| ≤ ζ * ulp p) {k : List ℕ → Bool}
    (h : cotK p N s ζ t.val Z k = true) :
    ∃ D, D.length = 97 ∧ Digits (p + 10) D ∧ (∀ q : Token, |cotangent z t q - vec p D q| ≤
      (129 / 64 * ζ * |(vec p D : Token → ℝ) q| + 3) * ulp p) ∧ k D = true := by
  simp only [cotK, force_eq] at h
  obtain ⟨hζ, h⟩ := of_guard h
  obtain ⟨es, hlen, hes, h⟩ := expsK_spec Z h
  obtain ⟨D, hD, hdig, hk⟩ := softK_spec es h
  rw [hlen, hZ] at hD hdig
  rw [hZ] at hlen hes
  have hu := ulp_pos p
  have hu1 : ulp p ≤ 1 := by
    rw [ulp, div_le_one (by positivity)]
    exact one_le_pow₀ (by norm_num)
  have hζu : ζ * ulp p ≤ 1 / 256 := by
    have : ((ζ * 256 : ℕ) : ℝ) ≤ ((2 ^ p : ℕ) : ℝ) := by exact_mod_cast Nat.le_of_ble_eq_true hζ
    push_cast at this
    rw [ulp, mul_one_div, div_le_div_iff₀ (by positivity) (by norm_num)]
    linarith
  set W := p + (s + 7) + 8
  set e : Token → ℝ := fun q => Real.exp ((vec p Z : Token → ℝ) q + 64) * 2 ^ W
  have hE (q : Token) : (at' es q.val : ℝ) ≤ e q ∧ e q * (1 - ulp p / 32) ≤ at' es q.val := by
    obtain ⟨h₁, h₂, h₃⟩ := hes q.val q.isLt
    have hb := expN_bounds (p := p) (N := N) (W := W) hs rfl rfl h₂ hN
    rw [h₃]
    change _ ≤ Real.exp (dec p (p + 10) (at' Z q.val) + 64) * 2 ^ W ∧
      Real.exp (dec p (p + 10) (at' Z q.val) + 64) * 2 ^ W * (1 - ulp p / 32) ≤ _
    rw [dec_add_64 h₁]
    exact hb
  have hSsum : (sumL es : ℝ) = ∑ q : Token, (at' es q.val : ℝ) := by
    rw [sumL_eq, hlen, Nat.cast_sum]
    exact (sum_idx (ι := Token) fun k => (at' es k : ℝ)).symm
  have hes0 : 0 < ∑ q, e q := sum_pos (fun q _ => by positivity) univ_nonempty
  have hS₁ : (sumL es : ℝ) ≤ ∑ q, e q := by
    rw [hSsum]
    exact sum_le_sum fun q _ => (hE q).1
  have hS₂ : (∑ q, e q) * (1 - ulp p / 32) ≤ sumL es := by
    rw [hSsum, sum_mul]
    exact sum_le_sum fun q _ => (hE q).2
  have hsoft (q : Token) : softmax (vec p Z : Token → ℝ) q = e q / ∑ j, e j := by
    rw [softmax_add _ 64]
    simp only [e, ← sum_mul]
    rw [mul_div_mul_right _ _ (by positivity)]
  have hSpos : 0 < sumL es := by
    have : (0 : ℝ) < sumL es := lt_of_lt_of_le (mul_pos hes0 (by linarith)) hS₂
    exact_mod_cast this
  have hG : 2 ^ (p + 10) = 1024 * 2 ^ p := by rw [pow_add]; ring
  have hp1 : 0 < 2 ^ p := by positivity
  have hval (q : Token) : ∃ v : ℕ, v = at' es q.val * 2 ^ p / sumL es ∧ v ≤ 2 ^ p ∧
      at' D q.val = 2 ^ (p + 10) + v - (if q = t then 2 ^ p else 0) := by
    refine ⟨_, rfl, ?_, ?_⟩
    · have hle : at' es q.val ≤ sumL es := by
        rw [sumL_eq, hlen]
        exact single_le_sum (f := fun k => at' es k) (fun _ _ => Nat.zero_le _) (mem_range.2 q.isLt)
      calc at' es q.val * 2 ^ p / sumL es ≤ sumL es * 2 ^ p / sumL es := Nat.div_le_div_right (Nat.mul_le_mul_right _ hle)
        _ = 2 ^ p := Nat.mul_div_cancel_left _ hSpos
    · rw [hdig q.val q.isLt, zero_add]
      simp only [Fin.ext_iff]
      rfl
  have hnear (q : Token) : |cotangent (vec p Z : Token → ℝ) t q - vec p D q| ≤ 2 * ulp p := by
    obtain ⟨v, hv, hvle, hd⟩ := hval q
    have hdec : (vec p D : Token → ℝ) q = v * ulp p - if q = t then 1 else 0 := by
      change dec p (p + 10) (at' D q.val) = _
      rw [hd, dec, Nat.cast_sub (by split <;> omega), ulp]
      have : (2 : ℝ) ^ p ≠ 0 := by positivity
      split <;> push_cast <;> field_simp <;> ring
    have hb₁ : (v : ℝ) * sumL es ≤ at' es q.val * 2 ^ p := by
      rw [hv]
      exact_mod_cast Nat.div_mul_le_self _ _
    have hb₂ : (at' es q.val : ℝ) * 2 ^ p ≤ sumL es * (v + 1) := by
      rw [hv]
      exact_mod_cast (Nat.lt_mul_div_succ _ hSpos).le
    have hSr : (0 : ℝ) < sumL es := by exact_mod_cast hSpos
    have hpp : (0 : ℝ) < 2 ^ p := by positivity
    have := soft_bounds hu hu1 hes0 (by positivity : 0 ≤ e q)
      (single_le_sum (f := e) (fun _ _ => by positivity) (mem_univ q)) (hE q).1 (hE q).2 hS₁ hS₂
      (D := v * ulp p) (by
        rw [ulp, mul_one_div, div_le_div_iff₀ hpp hSr]
        exact hb₁) (by
        rw [ulp, mul_one_div, ← add_div, div_le_div_iff₀ hSr hpp]
        linarith)
    rw [cotangent, lossCotangent, hdec, hsoft, sub_sub_sub_cancel_right]
    exact this
  refine ⟨D, hD, ?_, fun q => ?_, hk⟩
  · intro i
    by_cases hi : i < 97
    · obtain ⟨v, -, hv, hd⟩ := hval ⟨i, hi⟩
      change at' D i = _ at hd
      have hG2 : 2 ^ (p + 10 + 1) = 2048 * 2 ^ p := by rw [add_assoc, pow_add]; ring
      rw [hd, hG2, hG]
      omega
    · rw [at', List.getD_eq_default _ _ (by omega)]
      positivity
  · have h₁ := abs_cotangent_sub_le hζu hz t q
    have h₂ := hnear q
    have h₃ : |cotangent (vec p Z : Token → ℝ) t q| ≤ |(vec p D : Token → ℝ) q| + 2 * ulp p := by
      have := abs_sub_abs_le_abs_sub (cotangent (vec p Z : Token → ℝ) t q) (vec p D q)
      linarith
    have h₄ := abs_sub_le (cotangent z t q) (cotangent (vec p Z : Token → ℝ) t q) (vec p D q)
    have hζ0 : (0 : ℝ) ≤ ζ := Nat.cast_nonneg ζ
    have h₅ : 129 / 64 * (ζ * ulp p) * |cotangent (vec p Z : Token → ℝ) t q| ≤
        129 / 64 * (ζ * ulp p) * (|(vec p D : Token → ℝ) q| + 2 * ulp p) := by gcongr
    nlinarith

end

end Transformer.Rotate90.CapriNano
