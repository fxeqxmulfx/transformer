module

public import Transformer.Rotate90.CapriNano.Near
public import Transformer.Rotate90.CapriNano.Taylor

/-!
# The exponential on the grid

A nonnegative argument is divided by `2 ^ h`, a Taylor polynomial gives its
exponential with `W` fractional bits, and `h` squarings undo the division.
Every rounding is downward, so the result is a lower bound of the exact
exponential with a small relative error.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini
noncomputable section

/-- `h` squarings. -/
def squareN (W T : ℕ) (h : ℕ) : ℕ :=
  Nat.rec (motive := fun _ => ℕ) T (fun _ ih => Nat.shiftRight (Nat.mul ih ih) W) h

/-- The exponential of `X / 2 ^ p`, with `W` fractional bits. -/
def expN (p W one N h X : ℕ) : ℕ :=
  squareN W (taylorN W one N (Nat.shiftRight (Nat.shiftLeft X (Nat.sub W p)) h) N) h

theorem squareN_bounds {W T : ℕ} {r : ℝ} (hr : 0 ≤ r) (hT : (T : ℝ) ≤ Real.exp r * 2 ^ W)
    (hT' : Real.exp r * 2 ^ W ≤ T + 4) (h : ℕ) :
    (squareN W T h : ℝ) ≤ Real.exp (2 ^ h * r) * 2 ^ W ∧
      Real.exp (2 ^ h * r) * (2 ^ W - (2 ^ h * 5 - 1)) ≤ squareN W T h := by
  have hW : (0 : ℝ) < 2 ^ W := by positivity
  induction h with
  | zero =>
    have h1 := Real.one_le_exp hr
    change (T : ℝ) ≤ Real.exp (2 ^ 0 * r) * 2 ^ W ∧ Real.exp (2 ^ 0 * r) * (2 ^ W - (2 ^ 0 * 5 - 1)) ≤ (T : ℝ)
    rw [pow_zero, one_mul]
    constructor
    · exact hT
    · nlinarith
  | succ h ih =>
    obtain ⟨ih₁, ih₂⟩ := ih
    set s := squareN W T h
    set x := Real.exp (2 ^ h * r)
    have hx : 1 ≤ x := Real.one_le_exp (by positivity)
    have e : Real.exp (2 ^ (h + 1) * r) = x * x := by
      rw [← Real.exp_add]
      congr 1
      rw [pow_succ]
      ring
    have hdef : squareN W T (h + 1) = s * s / 2 ^ W := Nat.shiftRight_eq_div_pow (s * s) W
    have h₁ : ((s * s / 2 ^ W : ℕ) : ℝ) * 2 ^ W ≤ s * s := by exact_mod_cast Nat.div_mul_le_self (s * s) (2 ^ W)
    have h₂ : (s : ℝ) * s ≤ 2 ^ W * ((s * s / 2 ^ W : ℕ) + 1) := by
      exact_mod_cast (Nat.lt_mul_div_succ (s * s) (show 0 < 2 ^ W by positivity)).le
    rw [hdef, e]
    generalize ((s * s / 2 ^ W : ℕ) : ℝ) = z at h₁ h₂ ⊢
    have hs0 : (0 : ℝ) ≤ s := Nat.cast_nonneg s
    generalize (s : ℝ) = v at ih₁ ih₂ h₁ h₂ hs0
    have hδ : (1 : ℝ) ≤ 2 ^ h := one_le_pow₀ (by norm_num)
    rw [pow_succ 2 h]
    generalize (2 : ℝ) ^ W = w at hW ih₁ ih₂ h₁ h₂ ⊢
    generalize (2 : ℝ) ^ h = a at hδ ih₂ ⊢
    constructor
    · refine le_of_mul_le_mul_right (h₁.trans ?_) hW
      calc v * v ≤ x * w * (x * w) := mul_le_mul ih₁ ih₁ hs0 (by positivity)
        _ = x * x * w * w := by ring
    · have hxx : 1 ≤ x * x := by nlinarith
      have hz : v * v ≤ w * z + w := by linarith
      have hmain : x * x * (w * (w - 2 * (a * 5 - 1))) ≤ v * v := by
        by_cases hc : 0 ≤ w - (a * 5 - 1)
        · have := mul_le_mul ih₂ ih₂ (by positivity) hs0
          nlinarith [sq_nonneg (a * 5 - 1), mul_nonneg (mul_self_nonneg x) (sq_nonneg (a * 5 - 1))]
        · push Not at hc
          have : x * x * (w * (w - 2 * (a * 5 - 1))) ≤ 0 := by
            refine mul_nonpos_of_nonneg_of_nonpos (by positivity) (mul_nonpos_of_nonneg_of_nonpos hW.le ?_)
            linarith
          exact this.trans (mul_self_nonneg v)
      refine le_of_mul_le_mul_left ?_ hW
      nlinarith

/-- The result is below the exponential, with a relative error of a thirty-second of a unit. -/
theorem expN_bounds {p N s h W X : ℕ} (hs : 1 ≤ s) (hh : h = s + 7) (hWh : W = p + h + 8) (hX : X ≤ 2 ^ (p + 7))
    (hN : 2 ^ W ≤ (N + 1).factorial * 2 ^ (s * (N + 1))) :
    (expN p W (2 ^ W) N h X : ℝ) ≤ Real.exp (X * ulp p) * 2 ^ W ∧
      Real.exp (X * ulp p) * 2 ^ W * (1 - ulp p / 32) ≤ expN p W (2 ^ W) N h X := by
  have hR : Nat.shiftRight (Nat.shiftLeft X (Nat.sub W p)) h = X * 2 ^ 8 := by
    have hWp : Nat.sub W p = h + 8 := by change W - p = _; omega
    rw [hWp]
    change (X <<< (h + 8)) >>> h = _
    rw [Nat.shiftLeft_eq, Nat.shiftRight_eq_div_pow, pow_add, mul_comm (2 ^ h), ← mul_assoc,
      Nat.mul_div_cancel _ (by positivity)]
  unfold expN
  rw [hR]
  have hRr : ((X * 2 ^ 8 : ℕ) : ℝ) / 2 ^ W = X * ulp p / 2 ^ h := by
    rw [hWh, pow_add, pow_add, ulp]
    push_cast
    field_simp
    norm_num
  have hle : 2 * (X * 2 ^ 8) ≤ 2 ^ W := by
    calc 2 * (X * 2 ^ 8) ≤ 2 * (2 ^ (p + 7) * 2 ^ 8) := by gcongr
      _ = 2 ^ (p + 16) := by ring
      _ ≤ 2 ^ W := Nat.pow_le_pow_right (by norm_num) (by omega)
  have hr0 : (0 : ℝ) ≤ X * ulp p / 2 ^ h := by have := ulp_pos p; positivity
  have hrs : X * ulp p / 2 ^ h * 2 ^ s ≤ (1 : ℝ) := by
    have hX' : (X : ℝ) ≤ 2 ^ (p + 7) := by exact_mod_cast hX
    have : (X : ℝ) * ulp p ≤ 2 ^ 7 := by
      calc (X : ℝ) * ulp p ≤ 2 ^ (p + 7) * ulp p := mul_le_mul_of_nonneg_right hX' (ulp_pos p).le
        _ = 2 ^ 7 := by rw [pow_add, mul_right_comm, two_pow_mul_ulp, one_mul]
    rw [hh, pow_add, div_mul_eq_mul_div, div_le_one (by positivity), mul_comm (2 ^ s) (2 ^ 7)]
    exact mul_le_mul_of_nonneg_right this (by positivity)
  obtain ⟨t₁, t₂⟩ := taylorN_bounds (N := N) hle N le_rfl
  rw [hRr] at t₁ t₂
  obtain ⟨t₃, t₄⟩ := taylorR_bounds hr0 hrs hN
  have hW : (0 : ℝ) < 2 ^ W := by positivity
  generalize taylorN W (2 ^ W) N (X * 2 ^ 8) N = T at t₁ t₂ ⊢
  obtain ⟨q₁, q₂⟩ := squareN_bounds (W := W) (T := T) hr0
    (by nlinarith) (by nlinarith) h
  have ex : 2 ^ h * (X * ulp p / 2 ^ h) = X * ulp p := by
    rw [mul_div_cancel₀ _ (by positivity)]
  rw [ex] at q₁ q₂
  refine ⟨q₁, le_trans ?_ q₂⟩
  have hexp := Real.exp_pos (X * ulp p)
  rw [mul_assoc]
  refine mul_le_mul_of_nonneg_left ?_ hexp.le
  have : 2 ^ h * 8 = (2 : ℝ) ^ W * (ulp p / 32) := by
    rw [hWh, pow_add, pow_add, ulp]
    field_simp
    norm_num
  have h1 : (0 : ℝ) < 2 ^ h := by positivity
  linarith

end

end Transformer.Rotate90.CapriNano
