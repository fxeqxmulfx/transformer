module

public import Transformer.Rotate90.CapriNano.Root

/-!
# RMSNorm on the grid

`normK` returns the reciprocal RMS on the grid, a bound of it with 32
fractional bits, the error radius of the normalized vector and its digits.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Finset Landscape.Neural

noncomputable section

variable {ι : Type*} [Fintype ι] [Enum ι 32]

/-- RMSNorm at a vector with error radius `ρ`. -/
def normK (p ρ : ℕ) (D : List ℕ) (k : ℕ → ℕ → ℕ → List ℕ → Bool) : Bool :=
  force (Nat.add p 10) fun e => force (sumSq e D) fun s => force (Nat.pow 2 (Nat.add p p)) fun one =>
  force (Nat.div (Nat.add s (Nat.div (Nat.mul 32 one) 100000)) 32) fun q =>
  rootK (Nat.pow 2 p) q fun r => force (Nat.div one r) fun I =>
  force (Nat.add (Nat.shiftRight I (Nat.sub p 32)) 2) fun j =>
  force (Nat.add (mulUp ρ j) 8192) fun ρn =>
  guard (Nat.ble (Nat.pow 2 (Nat.add p 32)) (Nat.mul j (Nat.sub r ρ))) <|
  guard (Nat.ble j 4398046511104) <| guard (Nat.ble (Nat.mul ρn 1024) (Nat.pow 2 p)) <|
  scaleK p e I D fun N => k I j ρn N

/-- What `normK` establishes about RMSNorm at `x`. -/
structure Site (p I j ρn : ℕ) (N : List ℕ) (x : ι → ℝ) : Prop where
  near : Near p ρn N (rmsNorm epsilon x)
  inv : 1 / rms epsilon x ≤ fx j
  grid : I * ulp p ≤ fx j
  scale : |1 / rms epsilon x - I * ulp p| ≤ fx j * (17678 / 100000 * (ρn * ulp p))
  small : ρn * ulp p ≤ 1 / 1024

theorem rms_le_of_abs_le {x : ι → ℝ} (h : ∀ i, |x i| ≤ 1024) : rms epsilon x ≤ 1025 := by
  have hm : meanSquare x ≤ 1024 ^ 2 := by
    unfold meanSquare
    rw [div_le_iff₀ (by rw [card_enum ι]; norm_num)]
    have := sum_le_card_nsmul univ (fun i => x i ^ 2) (1024 ^ 2) fun i _ => sq_le_sq' (abs_le.1 (h i)).1 (abs_le.1 (h i)).2
    rwa [nsmul_eq_mul, mul_comm] at this
  refine Real.sqrt_le_iff.2 ⟨by norm_num, ?_⟩
  unfold epsilon
  linarith

/-- The grid root encloses the RMS. -/
theorem rms_bounds {p r q : ℕ} {D : List ℕ} (hD : D.length = 32)
    (hq : q = (sumSq (p + 10) D + 32 * 2 ^ (p + p) / 100000) / 32) (h₁ : r * r ≤ q)
    (h₂ : q < (r + 1) * (r + 1)) :
    r * ulp p ≤ rms epsilon (vec p D : ι → ℝ) ∧ rms epsilon (vec p D : ι → ℝ) < (r + 1) * ulp p := by
  set R := rms epsilon (vec p D : ι → ℝ)
  have hR : 0 < R := rms_pos epsilon_pos _
  have hT : (0 : ℝ) < 2 ^ (p + p) := by positivity
  have hsq : R ^ 2 * 2 ^ (p + p) * 32 = (sumSq (p + 10) D : ℝ) + 32 * 2 ^ (p + p) / 100000 := by
    rw [rms_sq epsilon_pos.le, meanSquare, card_enum ι, sumSq_vec (ι := ι) hD, ← two_mul, epsilon]
    push_cast
    ring
  set a := 32 * 2 ^ (p + p) / 100000
  have ha₁ : (a : ℝ) ≤ 32 * 2 ^ (p + p) / 100000 := by
    have := Nat.div_mul_le_self (32 * 2 ^ (p + p)) 100000
    rw [le_div_iff₀ (by norm_num)]
    exact_mod_cast this
  have ha₂ : 32 * 2 ^ (p + p) / 100000 < (a : ℝ) + 1 := by
    have := Nat.lt_mul_div_succ (32 * 2 ^ (p + p)) (show 0 < 100000 by norm_num)
    rw [div_lt_iff₀ (by norm_num), mul_comm ((a : ℝ) + 1)]
    exact_mod_cast this
  have hq₁ : (q : ℝ) * 32 ≤ sumSq (p + 10) D + a := by
    rw [hq]
    exact_mod_cast Nat.div_mul_le_self _ 32
  have hq₂ : (sumSq (p + 10) D : ℝ) + a + 1 ≤ 32 * (q + 1) := by
    rw [hq]
    exact_mod_cast Nat.lt_mul_div_succ (sumSq (p + 10) D + a) (show 0 < 32 by norm_num)
  have h₁' : (r : ℝ) * r ≤ q := by exact_mod_cast h₁
  have h₂' : (q : ℝ) + 1 ≤ (r + 1) * (r + 1) := by exact_mod_cast h₂
  have hu : (2 : ℝ) ^ (p + p) * (ulp p * ulp p) = 1 := by
    rw [pow_add, mul_mul_mul_comm, two_pow_mul_ulp, one_mul]
  have hu0 := ulp_pos p
  constructor
  · refine le_of_sq_le_sq ?_ hR.le
    have : (r : ℝ) * r ≤ R ^ 2 * 2 ^ (p + p) := by linarith
    calc ((r : ℝ) * ulp p) ^ 2 = r * r * (ulp p * ulp p) := by ring
      _ ≤ R ^ 2 * 2 ^ (p + p) * (ulp p * ulp p) := mul_le_mul_of_nonneg_right this (by positivity)
      _ = R ^ 2 := by rw [mul_assoc, hu, mul_one]
  · refine lt_of_pow_lt_pow_left₀ 2 (by positivity) ?_
    have : R ^ 2 * 2 ^ (p + p) < (r + 1) * (r + 1) := by linarith
    calc R ^ 2 = R ^ 2 * 2 ^ (p + p) * (ulp p * ulp p) := by rw [mul_assoc, hu, mul_one]
      _ < (r + 1) * (r + 1) * (ulp p * ulp p) := mul_lt_mul_of_pos_right this (by positivity)
      _ = ((r + 1) * ulp p) ^ 2 := by ring

theorem inv_sqrt_card_le : 1 / Real.sqrt (Fintype.card ι) ≤ 17678 / 100000 := by
  have h : (100000 / 17678 : ℝ) ≤ Real.sqrt (Fintype.card ι) := by
    rw [card_enum ι]
    apply Real.le_sqrt_of_sq_le
    norm_num
  calc 1 / Real.sqrt (Fintype.card ι) ≤ 1 / (100000 / 17678) := one_div_le_one_div_of_le (by norm_num) h
    _ = 17678 / 100000 := by norm_num

theorem one_le_fx_mul {p j r ρ : ℕ} (h : 2 ^ (p + 32) ≤ j * (r - ρ)) :
    ρ ≤ r ∧ 1 ≤ fx j * ((r - ρ) * ulp p) := by
  have hpos : 0 < j * (r - ρ) := lt_of_lt_of_le (by positivity) h
  have hr : ρ ≤ r := by
    by_contra hlt
    rw [Nat.sub_eq_zero_of_le (by omega), mul_zero] at hpos
    exact lt_irrefl 0 hpos
  refine ⟨hr, ?_⟩
  have hR : (2 : ℝ) ^ (p + 32) ≤ j * (r - ρ) := by
    rw [← Nat.cast_sub hr]
    exact_mod_cast h
  rw [fx, ulp, mul_one_div, div_mul_div_comm, le_div_iff₀ (by positivity), one_mul, mul_comm (2 ^ 32), ← pow_add]
  exact hR

theorem mul_inv_bounds {p r I j : ℕ} {R : ℝ} (hI : I = 2 ^ (p + p) / r) (hr : 0 < r) (hj : fx j ≤ 1024)
    (hIj : I * ulp p ≤ fx j) (h₁ : r * ulp p ≤ R) (h₂ : R < (r + 1) * ulp p) (hR : R ≤ 1025) :
    |1 - I * ulp p * R| ≤ 1025 * ulp p := by
  have hu0 := ulp_pos p
  have hu : (2 : ℝ) ^ (p + p) * (ulp p * ulp p) = 1 := by
    rw [pow_add, mul_mul_mul_comm, two_pow_mul_ulp, one_mul]
  have hlo : (I : ℝ) * r ≤ 2 ^ (p + p) := by
    rw [hI]
    exact_mod_cast Nat.div_mul_le_self _ r
  have hhi : (2 : ℝ) ^ (p + p) ≤ r * (I + 1) := by
    rw [hI]
    exact_mod_cast (Nat.lt_mul_div_succ (2 ^ (p + p)) hr).le
  have hI0 : (0 : ℝ) ≤ I * ulp p := by positivity
  rw [abs_le]
  constructor
  · have : I * ulp p * R ≤ 1 + I * ulp p * ulp p := by
      calc I * ulp p * R ≤ I * ulp p * ((r + 1) * ulp p) := mul_le_mul_of_nonneg_left h₂.le hI0
        _ = I * r * (ulp p * ulp p) + I * ulp p * ulp p := by ring
        _ ≤ 2 ^ (p + p) * (ulp p * ulp p) + I * ulp p * ulp p := by gcongr
        _ = _ := by rw [hu]
    nlinarith
  · have : 1 - r * ulp p * ulp p ≤ I * ulp p * R := by
      calc 1 - r * ulp p * ulp p = 2 ^ (p + p) * (ulp p * ulp p) - r * ulp p * ulp p := by rw [hu]
        _ ≤ r * (I + 1) * (ulp p * ulp p) - r * ulp p * ulp p := by gcongr
        _ = I * ulp p * (r * ulp p) := by ring
        _ ≤ _ := mul_le_mul_of_nonneg_left h₁ hI0
    nlinarith

end

end Transformer.Rotate90.CapriNano
