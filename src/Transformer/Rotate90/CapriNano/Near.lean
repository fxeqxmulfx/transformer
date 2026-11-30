module

public import Transformer.Rotate90.CapriNano.Adjoint
public import Transformer.Rotate90.CapriNano.Gate

/-!
# Real vectors near a list of digits

`Near p ρ D x` says that the real vector `x` is within Euclidean distance
`ρ / 2 ^ p` of the vector with digits `D`. Digits have `p` fractional bits
and bias `2 ^ (p + 10)`, so a value is below `2 ^ 10` in size.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural

/-- A fixed order on a finite index type. -/
class Enum (ι : Type*) [Fintype ι] (n : outParam ℕ) where
  equiv : ι ≃ Fin n

instance (n : ℕ) : Enum (Fin n) n := ⟨Equiv.refl _⟩

instance : Enum (Paired.Channel 16) 32 := ⟨finProdFinEquiv⟩

variable {ι κ : Type*} [Fintype ι] [Fintype κ] {n m : ℕ} [Enum ι n] [Enum κ m]

/-- Position of an index in the order. -/
def idx (i : ι) : ℕ := (Enum.equiv i : Fin n).val

theorem idx_lt (i : ι) : idx i < n := (Enum.equiv i : Fin n).isLt

theorem idx_channel (i : Paired.Channel 16) : idx i = 2 * i.1.val + i.2.val := by
  change i.2.val + 2 * i.1.val = _
  omega

theorem card_enum (ι : Type*) [Fintype ι] {n : ℕ} [Enum ι n] : Fintype.card ι = n :=
  (Fintype.card_congr (Enum.equiv (ι := ι))).trans (Fintype.card_fin n)

theorem sum_idx (f : ℕ → ℝ) : ∑ i : ι, f (idx i) = ∑ k ∈ range n, f k := by
  rw [← Fin.sum_univ_eq_sum_range]
  exact Equiv.sum_comp (Enum.equiv (ι := ι)) fun k : Fin n => f k.val

/-- One grid unit. -/
noncomputable def ulp (p : ℕ) : ℝ := 1 / 2 ^ p

theorem ulp_pos (p : ℕ) : 0 < ulp p := one_div_pos.2 (by positivity)

theorem two_pow_mul_ulp (p : ℕ) : 2 ^ p * ulp p = 1 := mul_one_div_cancel (by positivity)

/-- The vector of values of a list of digits. -/
noncomputable def vec (p : ℕ) (D : List ℕ) (i : ι) : ℝ := dec p (p + 10) (at' D (idx i))

theorem abs_dec_le {p D : ℕ} (hD : D < 2 ^ (p + 10 + 1)) : |dec p (p + 10) D| ≤ 1024 := by
  have hp : (0 : ℝ) < 2 ^ p := by positivity
  have h : (D : ℝ) < 2 ^ (p + 10 + 1) := by exact_mod_cast hD
  have h0 : (0 : ℝ) ≤ D := Nat.cast_nonneg D
  unfold dec
  rw [abs_div, abs_of_pos hp, div_le_iff₀ hp, abs_le]
  rw [pow_add, pow_add] at h
  rw [pow_add]
  constructor <;> norm_num at h ⊢ <;> linarith

structure Near (p ρ : ℕ) (D : List ℕ) (x : ι → ℝ) : Prop where
  length : D.length = n
  digits : Digits (p + 10) D
  near : nrm (fun i => x i - vec p D i) ≤ ρ * ulp p

theorem Near.abs_le {p ρ : ℕ} {D : List ℕ} {x : ι → ℝ} (h : Near p ρ D x) (i : ι) :
    |x i - vec p D i| ≤ ρ * ulp p := (abs_le_nrm _ i).trans h.near

theorem Near.mono {p ρ ρ' : ℕ} {D : List ℕ} {x : ι → ℝ} (h : Near p ρ D x) (hρ : ρ ≤ ρ') : Near p ρ' D x :=
  ⟨h.length, h.digits, h.near.trans (mul_le_mul_of_nonneg_right (by exact_mod_cast hρ) (ulp_pos p).le)⟩

/-- A number with 32 fractional bits. -/
noncomputable def fx (j : ℕ) : ℝ := j / 2 ^ 32

theorem fx_nonneg (j : ℕ) : 0 ≤ fx j := div_nonneg (Nat.cast_nonneg _) (by positivity)

theorem fx_mono {i j : ℕ} (h : i ≤ j) : fx i ≤ fx j :=
  div_le_div_of_nonneg_right (by exact_mod_cast h) (by positivity)

/-- `a j`, rounded up, for `j` with 32 fractional bits. -/
def mulUp (a j : ℕ) : ℕ := Nat.succ (Nat.shiftRight (Nat.mul a j) 32)

theorem mul_fx_le_mulUp (a j : ℕ) : (a : ℝ) * fx j ≤ mulUp a j := by
  have h := Nat.lt_mul_div_succ (a * j) (show 0 < 2 ^ 32 by norm_num)
  have e : mulUp a j = a * j / 2 ^ 32 + 1 := congrArg Nat.succ (Nat.shiftRight_eq_div_pow (a * j) 32)
  rw [e, fx, ← mul_div_assoc, div_le_iff₀ (by positivity), mul_comm]
  have : ((a * j : ℕ) : ℝ) ≤ ((2 ^ 32 * (a * j / 2 ^ 32 + 1) : ℕ) : ℝ) := by exact_mod_cast h.le
  push_cast at this ⊢
  linarith

/-- A rounded vector of 32 entries lies within six grid units. -/
theorem nrm_le_six {ι : Type*} [Fintype ι] [Enum ι 32] {v : ι → ℝ} {c : ℝ} (hc : 0 ≤ c) (h : ∀ i, |v i| ≤ c) :
    nrm v ≤ 6 * c := by
  refine (nrm_le_of_abs_le hc h).trans (mul_le_mul_of_nonneg_right ?_ hc)
  rw [card_enum ι, Real.sqrt_le_iff]
  norm_num

theorem sqrt_card_le {ι : Type*} [Fintype ι] [Enum ι 32] : Real.sqrt (Fintype.card ι) ≤ 1449 / 256 := by
  rw [card_enum ι, Real.sqrt_le_iff]
  norm_num

theorem le_sqrt_card {ι : Type*} [Fintype ι] [Enum ι 32] : 181 / 32 ≤ Real.sqrt (Fintype.card ι) := by
  rw [card_enum ι]
  apply Real.le_sqrt_of_sq_le
  norm_num

theorem abs_floor {p D : ℕ} {r : ℝ} (h : dec p (p + 10) D ≤ r ∧ r < dec p (p + 10) D + 1 / 2 ^ p) :
    |r - dec p (p + 10) D| ≤ ulp p := by
  rw [abs_of_nonneg (by linarith [h.1])]
  unfold ulp
  linarith [h.2]

end Transformer.Rotate90.CapriNano
