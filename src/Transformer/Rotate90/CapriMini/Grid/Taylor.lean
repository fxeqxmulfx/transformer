module

public import Transformer.Rotate90.CapriMini.Grid.Force
public import Mathlib.Analysis.Complex.Exponential
public import Mathlib.Algebra.Order.Floor.Semiring

/-!
# Taylor polynomials on the grid

Horner's scheme rounds downward, and its argument is at most one half.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Grid

open Finset

noncomputable section

/-- Horner's scheme for the Taylor polynomial of degree `N`. -/
def taylorN (W one N R : ℕ) (n : ℕ) : ℕ :=
  Nat.rec (motive := fun _ => ℕ) one
    (fun i ih => Nat.add one (Nat.div (Nat.shiftRight (Nat.mul R ih) W) (Nat.sub N i))) n

/-- The exact value of Horner's scheme. -/
def taylorR (N : ℕ) (r : ℝ) (n : ℕ) : ℝ :=
  Nat.rec (motive := fun _ => ℝ) 1 (fun i ih => 1 + r * ih / (N - i : ℕ)) n

private theorem taylorR_sum (N : ℕ) (r : ℝ) (n : ℕ) (hn : n ≤ N) :
    taylorR N r n * (r ^ (N - n) / (N - n).factorial) = ∑ i ∈ Ico (N - n) (N + 1), r ^ i / i.factorial := by
  induction n with
  | zero => simp [taylorR]
  | succ n ih =>
    obtain ⟨k, hk⟩ : ∃ k, N - n = k + 1 := ⟨N - n - 1, by omega⟩
    have hk' : N - (n + 1) = k := by omega
    have ih := ih (by omega)
    rw [hk] at ih
    rw [hk', sum_eq_sum_Ico_succ_bot (by omega), ← ih]
    change (1 + r * taylorR N r n / (N - n : ℕ)) * _ = _
    rw [hk, Nat.factorial_succ, pow_succ]
    have h1 : ((k + 1 : ℕ) : ℝ) ≠ 0 := by positivity
    have h2 : (k.factorial : ℝ) ≠ 0 := by positivity
    push_cast at h1 ⊢
    field_simp

private theorem taylorR_eq (N : ℕ) (r : ℝ) : taylorR N r N = ∑ i ∈ range (N + 1), r ^ i / i.factorial := by
  have h := taylorR_sum N r N le_rfl
  rw [Nat.sub_self, pow_zero, Nat.factorial_zero, Nat.cast_one, div_one, mul_one] at h
  rw [h, range_eq_Ico]

private theorem shift_div_bounds (a W j : ℕ) (hj : 0 < j) :
    ((Nat.div (Nat.shiftRight a W) j : ℕ) : ℝ) ≤ a / 2 ^ W / j ∧
      (a : ℝ) / 2 ^ W / j ≤ (Nat.div (Nat.shiftRight a W) j : ℕ) + 1 := by
  have e : Nat.div (Nat.shiftRight a W) j = a / (2 ^ W * j) := by
    rw [← Nat.div_div_eq_div_mul]
    exact congrArg (· / j) (Nat.shiftRight_eq_div_pow a W)
  have hpos : 0 < 2 ^ W * j := by positivity
  have h1 := Nat.div_mul_le_self a (2 ^ W * j)
  have h2 := (Nat.lt_mul_div_succ a hpos).le
  rw [e, div_div]
  have hp : (0 : ℝ) < 2 ^ W * j := by exact_mod_cast hpos
  rw [le_div_iff₀ hp, div_le_iff₀ hp]
  constructor
  · exact_mod_cast h1
  · rw [mul_comm]
    exact_mod_cast h2

/-- Each rounding loses at most one unit and the argument halves earlier losses. -/
theorem taylorN_bounds {W N R : ℕ} (hR : 2 * R ≤ 2 ^ W) (n : ℕ) (hn : n ≤ N) :
    (taylorN W (2 ^ W) N R n : ℝ) ≤ 2 ^ W * taylorR N (R / 2 ^ W) n ∧
      2 ^ W * taylorR N (R / 2 ^ W) n ≤ taylorN W (2 ^ W) N R n + 2 := by
  have hW : (0 : ℝ) < 2 ^ W := by positivity
  have hr : (R : ℝ) / 2 ^ W ≤ 1 / 2 := by
    rw [div_le_div_iff₀ hW (by norm_num)]
    have : ((2 * R : ℕ) : ℝ) ≤ ((2 ^ W : ℕ) : ℝ) := by exact_mod_cast hR
    push_cast at this
    linarith
  have hr0 : (0 : ℝ) ≤ R / 2 ^ W := by positivity
  induction n with
  | zero =>
    change ((2 ^ W : ℕ) : ℝ) ≤ 2 ^ W * 1 ∧ 2 ^ W * (1 : ℝ) ≤ ((2 ^ W : ℕ) : ℝ) + 2
    push_cast
    constructor <;> linarith
  | succ n ih =>
    obtain ⟨ih₁, ih₂⟩ := ih (by omega)
    set T := taylorN W (2 ^ W) N R n
    set t := taylorR N (R / 2 ^ W) n
    have hj : 0 < N - n := by omega
    obtain ⟨h₁, h₂⟩ := shift_div_bounds (R * T) W (N - n) hj
    change ((2 ^ W + Nat.div (Nat.shiftRight (R * T) W) (N - n) : ℕ) : ℝ) ≤
        2 ^ W * (1 + R / 2 ^ W * t / (N - n : ℕ)) ∧
      2 ^ W * (1 + R / 2 ^ W * t / (N - n : ℕ)) ≤
        ((2 ^ W + Nat.div (Nat.shiftRight (R * T) W) (N - n) : ℕ) : ℝ) + 2
    rw [Nat.cast_mul, mul_div_right_comm] at h₁ h₂
    have hj1 : (1 : ℝ) ≤ (N - n : ℕ) := by exact_mod_cast hj
    generalize ((N - n : ℕ) : ℝ) = j at h₁ h₂ hj1 ⊢
    generalize Nat.div (Nat.shiftRight (R * T) W) (N - n) = Z at h₁ h₂ ⊢
    generalize (R : ℝ) / 2 ^ W = r at hr hr0 h₁ h₂ ih₁ ih₂ ⊢
    have hj0 : 0 < j := by linarith
    have e : 2 ^ W * (1 + r * t / j) = 2 ^ W + r * (2 ^ W * t) / j := by ring
    push_cast
    rw [e]
    constructor
    · have : r * T / j ≤ r * (2 ^ W * t) / j := by gcongr
      linarith
    · have h₃ : r * (2 ^ W * t) / j ≤ r * (T + 2) / j := by gcongr
      have h₄ : r * (T + 2) / j = r * T / j + 2 * r / j := by ring
      have h₅ : 2 * r / j ≤ 1 := by
        rw [div_le_one hj0]
        linarith
      linarith

/-- The Taylor polynomial is close to the exponential when the argument is at most `2 ^ (-s)`. -/
theorem taylorR_bounds {W N s : ℕ} {r : ℝ} (hr : 0 ≤ r) (hs : r * 2 ^ s ≤ 1)
    (hN : 2 ^ W ≤ (N + 1).factorial * 2 ^ (s * (N + 1))) :
    taylorR N r N ≤ Real.exp r ∧ Real.exp r * 2 ^ W ≤ taylorR N r N * 2 ^ W + 2 := by
  rw [taylorR_eq]
  refine ⟨Real.sum_le_exp_of_nonneg hr _, ?_⟩
  have hs1 : (1 : ℝ) ≤ 2 ^ s := one_le_pow₀ (by norm_num)
  have hr1 : r ≤ 1 := by nlinarith
  have h := Real.exp_bound' hr hr1 (n := N + 1) (by omega)
  have hN' : (2 : ℝ) ^ W ≤ (N + 1).factorial * 2 ^ (s * (N + 1)) := by exact_mod_cast hN
  have hf : (0 : ℝ) < (N + 1).factorial := by positivity
  have hpow : r ^ (N + 1) * 2 ^ (s * (N + 1)) ≤ 1 := by
    rw [pow_mul, ← mul_pow]
    exact pow_le_one₀ (by positivity) hs
  have hterm : r ^ (N + 1) * (((N + 1 : ℕ) : ℝ) + 1) / ((N + 1).factorial * ((N + 1 : ℕ) : ℝ)) * 2 ^ W ≤ 2 := by
    have h2 : (((N + 1 : ℕ) : ℝ) + 1) ≤ 2 * ((N + 1 : ℕ) : ℝ) := by
      push_cast
      have : (0 : ℝ) ≤ N := Nat.cast_nonneg N
      linarith
    have hn : (0 : ℝ) < ((N + 1 : ℕ) : ℝ) := by positivity
    rw [div_mul_eq_mul_div, div_le_iff₀ (by positivity)]
    calc r ^ (N + 1) * (((N + 1 : ℕ) : ℝ) + 1) * 2 ^ W
        ≤ r ^ (N + 1) * (2 * ((N + 1 : ℕ) : ℝ)) * ((N + 1).factorial * 2 ^ (s * (N + 1))) := by gcongr
      _ = r ^ (N + 1) * 2 ^ (s * (N + 1)) * (2 * ((N + 1).factorial * ((N + 1 : ℕ) : ℝ))) := by ring
      _ ≤ 1 * (2 * ((N + 1).factorial * ((N + 1 : ℕ) : ℝ))) := mul_le_mul_of_nonneg_right hpow (by positivity)
      _ = _ := one_mul _
  have := mul_le_mul_of_nonneg_right h (by positivity : (0 : ℝ) ≤ 2 ^ W)
  linarith

end

end Transformer.Rotate90.CapriMini.Grid
