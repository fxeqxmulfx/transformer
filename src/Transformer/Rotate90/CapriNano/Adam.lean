module

public import Transformer.Rotate90.CapriNano.Near

/-!
# One coordinate of AdamW on the grid

The state before the update has `p` fractional bits and the state after it
`q = p - s`. The root of the second moment is kept without bias. The
claimed new digits are checked with exact integer operations.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Finset

noncomputable section

/-- The constants of one update: precisions, the rate `a / 100`, the batch
size, the number of chunks, and the bias corrections of both moments. -/
structure AdamConst where
  q : ℕ
  s : ℕ
  a : ℕ
  batch : ℕ
  chunks : ℕ
  k1 : ℕ
  k2 : ℕ

/-- The checks of the moments: the digits `M'` and the root `x'` after the update. -/
def momentK (C : AdamConst) (M x g M' x' : ℕ) : Bool :=
  guard (Nat.beq M' (Nat.div (Nat.add (Nat.add (Nat.mul (Nat.mul 9 (AdamConst.batch C)) M) g)
    (Nat.shiftLeft (Nat.sub (AdamConst.batch C) (AdamConst.chunks C)) (Nat.add (Nat.add (AdamConst.q C) (AdamConst.s C)) 10)))
    (Nat.shiftLeft (Nat.mul 10 (AdamConst.batch C)) (AdamConst.s C)))) <|
  guard (Nat.ble (Nat.succ M') (Nat.pow 2 (Nat.add (AdamConst.q C) 11))) <|
  guard (Nat.ble x' (Nat.pow 2 (Nat.add (AdamConst.q C) 10))) <|
  force (Nat.shiftLeft (AdamConst.chunks C) (Nat.add (Nat.add (AdamConst.q C) (AdamConst.s C)) 10)) fun cG =>
  force (Nat.add (Nat.sub g cG) (Nat.sub cG g)) fun Γ =>
  force (Nat.mul (AdamConst.batch C) (AdamConst.batch C)) fun B2 =>
  force (Nat.add (Nat.mul (Nat.mul 49 B2) (Nat.mul x x)) (Nat.mul Γ Γ)) fun L =>
  force (Nat.shiftLeft (Nat.mul 50 B2) (Nat.mul 2 (AdamConst.s C))) fun K =>
  guard (Nat.ble (Nat.mul K (Nat.mul x' x')) L) (Nat.ble (Nat.succ L) (Nat.mul K (Nat.mul (Nat.succ x') (Nat.succ x'))))

/-- The check of the weight's digits `W'` after the update. -/
def weightK (C : AdamConst) (E dmin qmax W M' x' W' : ℕ) : Bool :=
  force (Nat.add (Nat.mul (AdamConst.k2 C) x') E) fun den => guard (Nat.ble dmin den) <|
  force (Nat.pow 2 (Nat.add (AdamConst.q C) 10)) fun G =>
  force (Nat.div (Nat.shiftLeft (Nat.mul (Nat.mul (AdamConst.a C) (AdamConst.k1 C)) (Nat.add (Nat.sub M' G) (Nat.sub G M')))
    (AdamConst.q C)) (Nat.mul 100 den)) fun Q => guard (Nat.ble Q qmax) <|
  force (Nat.div (Nat.add (Nat.mul (Nat.sub 1000000 (AdamConst.a C)) W)
    (Nat.shiftLeft (AdamConst.a C) (Nat.add (Nat.add (AdamConst.q C) (AdamConst.s C)) 10)))
    (Nat.shiftLeft 1000000 (AdamConst.s C))) fun base =>
  Bool.rec (motive := fun _ => Bool) (Nat.beq W' (Nat.add base Q)) (Nat.beq (Nat.add W' Q) base) (Nat.ble G M')

theorem div_floor {a b : ℕ} (hb : 0 < b) : ((a / b : ℕ) : ℝ) ≤ a / b ∧ (a : ℝ) / b ≤ (a / b : ℕ) + 1 := by
  have hb' : (0 : ℝ) < b := by exact_mod_cast hb
  rw [le_div_iff₀ hb', div_le_iff₀ hb', mul_comm (_ + 1 : ℝ)]
  exact ⟨by exact_mod_cast Nat.div_mul_le_self a b, by exact_mod_cast (Nat.lt_mul_div_succ a hb).le⟩

theorem abs_sub_add_sub (a b : ℕ) : ((a - b + (b - a) : ℕ) : ℝ) = |(a : ℝ) - b| := by
  rcases le_total a b with h | h
  · have hr : (a : ℝ) ≤ b := by exact_mod_cast h
    rw [abs_of_nonpos (by linarith), Nat.sub_eq_zero_of_le h, zero_add, Nat.cast_sub h]
    ring
  · have hr : (b : ℝ) ≤ a := by exact_mod_cast h
    rw [abs_of_nonneg (by linarith), Nat.sub_eq_zero_of_le h, add_zero, Nat.cast_sub h]

/-- The value of a chunk sum: `c` biases are removed. -/
def sumDec (p c g : ℕ) : ℝ := ((g : ℝ) - c * 2 ^ (p + 10)) * ulp p

/-- Two pairs of numbers, as plane vectors with weights. -/
theorem abs_sqrt_sub_le (α β a b a' b' : ℝ) (hα : 0 ≤ α) (hβ : 0 ≤ β) :
    |Real.sqrt (α * a ^ 2 + β * b ^ 2) - Real.sqrt (α * a' ^ 2 + β * b' ^ 2)| ≤
      Real.sqrt (α * (a - a') ^ 2 + β * (b - b') ^ 2) := by
  have h (x y : ℝ) : Real.sqrt (α * x ^ 2 + β * y ^ 2) = nrm ![Real.sqrt α * x, Real.sqrt β * y] := by
    simp [nrm, Fin.sum_univ_two, mul_pow, Real.sq_sqrt hα, Real.sq_sqrt hβ]
  rw [h, h, h]
  refine (abs_nrm_sub_le _ _).trans_eq ?_
  congr 1
  funext i
  fin_cases i <;> simp [mul_sub]

variable {C : AdamConst} {p : ℕ}

theorem momentK_spec (hp : p = C.q + C.s) (hB : 0 < C.batch) (hc : C.chunks ≤ C.batch) {M x g M' x' : ℕ}
    (h : momentK C M x g M' x' = true) :
    (|9 / 10 * dec p (p + 10) M + 1 / 10 * (sumDec p C.chunks g / C.batch) - dec C.q (C.q + 10) M'| ≤ ulp C.q ∧
      |dec C.q (C.q + 10) M'| ≤ 1024) ∧
    (|Real.sqrt (98 / 100 * (x * ulp p) ^ 2 + 2 / 100 * (sumDec p C.chunks g / C.batch) ^ 2) - x' * ulp C.q| ≤ ulp C.q ∧
      x' * ulp C.q ≤ 1024) := by
  simp only [momentK, force_eq] at h
  obtain ⟨h₁, h⟩ := of_guard h
  obtain ⟨h₂, h⟩ := of_guard h
  obtain ⟨h₃, h⟩ := of_guard h
  obtain ⟨h₄, h₅⟩ := of_guard h
  have hBr : (0 : ℝ) < C.batch := by exact_mod_cast hB
  have hu := ulp_pos C.q
  have hup : ulp p = ulp C.q / 2 ^ C.s := by
    rw [ulp, ulp, hp, pow_add, div_div]
  have hqs : (2 : ℝ) ^ C.q * ulp C.q = 1 := two_pow_mul_ulp C.q
  have hs0 : (0 : ℝ) < 2 ^ C.s := by positivity
  refine ⟨⟨?_, abs_dec_le (Nat.le_of_ble_eq_true h₂)⟩, ?_, ?_⟩
  · have hM := Nat.eq_of_beq_eq_true h₁
    change M' = (9 * C.batch * M + g + (C.batch - C.chunks) <<< (C.q + C.s + 10)) / ((10 * C.batch) <<< C.s) at hM
    rw [Nat.shiftLeft_eq, Nat.shiftLeft_eq, ← hp] at hM
    obtain ⟨d₁, d₂⟩ := div_floor (a := 9 * C.batch * M + g + (C.batch - C.chunks) * 2 ^ (p + 10))
      (b := 10 * C.batch * 2 ^ C.s) (by positivity)
    rw [← hM] at d₁ d₂
    have key : 9 / 10 * dec p (p + 10) M + 1 / 10 * (sumDec p C.chunks g / C.batch) - dec C.q (C.q + 10) M' =
        (((9 * C.batch * M + g + (C.batch - C.chunks) * 2 ^ (p + 10) : ℕ) : ℝ) / ((10 * C.batch * 2 ^ C.s : ℕ) : ℝ) - M') *
          ulp C.q := by
      rw [Nat.cast_add, Nat.cast_mul (C.batch - C.chunks), Nat.cast_sub hc]
      push_cast
      unfold dec sumDec
      rw [hup, hp, ulp, pow_add 2 (C.q + C.s) 10, pow_add 2 C.q C.s, pow_add 2 C.q 10]
      field_simp
      ring
    rw [key, abs_mul, abs_of_pos hu]
    exact mul_le_of_le_one_left hu.le (abs_le.2 ⟨by linarith, by linarith⟩)
  · have g₁ := Nat.le_of_ble_eq_true h₄
    have g₂ := Nat.le_of_ble_eq_true h₅
    change (50 * (C.batch * C.batch)) <<< (2 * C.s) * (x' * x') ≤ _ at g₁
    change _ < (50 * (C.batch * C.batch)) <<< (2 * C.s) * ((x' + 1) * (x' + 1)) at g₂
    rw [Nat.shiftLeft_eq] at g₁ g₂
    set Γ := Nat.add (Nat.sub g (Nat.shiftLeft C.chunks (Nat.add (Nat.add C.q C.s) 10)))
      (Nat.sub (Nat.shiftLeft C.chunks (Nat.add (Nat.add C.q C.s) 10)) g) with hΓ
    have hΓr : (Γ : ℝ) = |(g : ℝ) - C.chunks * 2 ^ (p + 10)| := by
      have e : Nat.shiftLeft C.chunks (Nat.add (Nat.add C.q C.s) 10) = C.chunks * 2 ^ (p + 10) := by
        rw [hp]
        exact Nat.shiftLeft_eq _ _
      rw [hΓ, e]
      refine (abs_sub_add_sub g (C.chunks * 2 ^ (p + 10))).trans ?_
      push_cast
      rfl
    clear_value Γ
    have g₁' : (50 * (C.batch * C.batch) * 2 ^ (2 * C.s) * (x' * x') : ℝ) ≤ 49 * (C.batch * C.batch) * (x * x) + Γ * Γ := by
      exact_mod_cast g₁
    have g₂' : (49 * (C.batch * C.batch) * (x * x) + Γ * Γ : ℝ) ≤
        50 * (C.batch * C.batch) * 2 ^ (2 * C.s) * ((x' + 1) * (x' + 1)) := by
      exact_mod_cast (Nat.le_of_lt g₂)
    set R := 98 / 100 * (x * ulp p) ^ 2 + 2 / 100 * (sumDec p C.chunks g / C.batch) ^ 2
    have hR : R * (50 * (C.batch * C.batch) * 2 ^ (2 * C.s)) = (49 * (C.batch * C.batch) * (x * x) + Γ * Γ) * ulp C.q ^ 2 := by
      have hΓ2 : (Γ : ℝ) * Γ = ((g : ℝ) - C.chunks * 2 ^ (p + 10)) ^ 2 := by
        rw [hΓr, abs_mul_abs_self]
        ring
      rw [hΓ2]
      simp only [R]
      unfold sumDec
      rw [hup, two_mul, pow_add]
      field_simp
      ring
    have hK : (0 : ℝ) < 50 * (C.batch * C.batch) * 2 ^ (2 * C.s) := by positivity
    have lo : (x' * ulp C.q) ^ 2 ≤ R := by
      refine le_of_mul_le_mul_right ?_ hK
      rw [hR]
      have := mul_le_mul_of_nonneg_right g₁' (sq_nonneg (ulp C.q))
      linarith
    have hi : R ≤ ((x' + 1) * ulp C.q) ^ 2 := by
      refine le_of_mul_le_mul_right ?_ hK
      rw [hR]
      have := mul_le_mul_of_nonneg_right g₂' (sq_nonneg (ulp C.q))
      linarith
    have l₁ := Real.le_sqrt_of_sq_le lo
    have l₂ := Real.sqrt_le_iff.2 ⟨by positivity, hi⟩
    rw [abs_le]
    constructor <;> linarith
  · have h1 : x' ≤ 2 ^ (C.q + 10) := Nat.le_of_ble_eq_true h₃
    have h2 : (x' : ℝ) ≤ 2 ^ C.q * 1024 := by
      have : (x' : ℝ) ≤ 2 ^ (C.q + 10) := by exact_mod_cast h1
      rw [pow_add] at this
      norm_num at this
      exact this
    calc x' * ulp C.q ≤ 2 ^ C.q * 1024 * ulp C.q := mul_le_mul_of_nonneg_right h2 hu.le
      _ = 1024 := by rw [mul_right_comm, hqs, one_mul]

end

end Transformer.Rotate90.CapriNano
