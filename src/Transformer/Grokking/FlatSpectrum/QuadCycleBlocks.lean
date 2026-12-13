module

public import Transformer.Grokking.FlatSpectrum.QuadCycleTwistCount
public import Transformer.Grokking.FlatSpectrum.ScaleBlocks

/-!
# The generic four-cycle matrix through scaling blocks

Source: `review/flat_spectrum.md`, XS5 (added). For `p ≥ 5` the generic matrix `A` of
`QuadCycleEnergy` satisfies

  `|∑_{x, y} Φ(x) conj Φ(y) A(x, y)| ≤ (9 √p + 7) p ∑ |Φ|²`.

Split `A` at `Z = {x | lead(x) = 0}`, at most `4 p` points (`QuadCycleTwistCount`):

* `A_off = [x, y ∉ Z] A` is invariant under scaling. Its twisted entries are at most `4 √p + 2`,
  or `p − 1` at the at most `4 p` points `y` of a row where the discriminant vanishes
  (`QuadCycleTwist`). Rows and columns of that bound sum to at most
  `R = p² (4 √p + 2) + 4 p (p − 1)`, and `ScaleBlocks` gives `R / (p − 1) ≤ (5 √p + 7) p`.
* `A − A_off` lives on the rows and columns through `Z`, with entries of size at most `1`:
  Cauchy–Schwarz gives `2 p √|Z| ≤ 4 p √p`.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum

open Finset

variable {p : ℕ} [Fact p.Prime]

local instance instFactPrimeFiveQuadCycleBlocks : Fact (Nat.Prime 5) := ⟨by decide⟩

/-- `A_off(x, y) = [lead(x) ≠ 0, lead(y) ≠ 0] A(x, y)`. -/
noncomputable def quadCycleGenericOff (x y : ZMod p × ZMod p) : ℂ :=
  if quadCycleLead x ≠ 0 ∧ quadCycleLead y ≠ 0 then quadCycleGeneric x y else 0

/-- `A_off(c x, c y) = A_off(x, y)` for `c ≠ 0`. -/
lemma quadCycleGenericOff_smul {c : ZMod p} (hc : c ≠ 0) (x y : ZMod p × ZMod p) :
    quadCycleGenericOff (c • x) (c • y) = quadCycleGenericOff x y := by
  have hc4 : (c ^ 2) ^ 2 ≠ 0 := pow_ne_zero 2 (pow_ne_zero 2 hc)
  simp only [quadCycleGenericOff, quadCycleLead_smul, quadCycleGeneric_smul hc, ne_eq,
    mul_eq_zero, hc4, false_or]

example := quadCycleGenericOff_smul (p := 5) one_ne_zero 0 0

/-- The twisted entries of `A_off` are those of `A` off `Z`. -/
lemma scaleTwist_quadCycleGenericOff (χ : MulChar (ZMod p) ℂ) (x y : ZMod p × ZMod p) :
    scaleTwist χ quadCycleGenericOff x y =
      if quadCycleLead x ≠ 0 ∧ quadCycleLead y ≠ 0 then scaleTwist χ quadCycleGeneric x y
      else 0 := by
  have hν (ν : ZMod p) (h0 : ν ≠ 0) : quadCycleLead (ν • y) ≠ 0 ↔ quadCycleLead y ≠ 0 := by
    rw [quadCycleLead_smul]
    exact ⟨fun h h' => h (by rw [h', mul_zero]), mul_ne_zero (pow_ne_zero 2 (pow_ne_zero 2 h0))⟩
  unfold scaleTwist
  split_ifs with h
  · refine sum_congr rfl fun ν _ => ?_
    rcases eq_or_ne ν 0 with rfl | h0
    · simp only [MulChar.map_zero, zero_mul]
    · rw [quadCycleGenericOff, ite_eq_left ⟨h.1, (hν ν h0).mpr h.2⟩]
  · refine sum_eq_zero fun ν _ => ?_
    rcases eq_or_ne ν 0 with rfl | h0
    · simp only [MulChar.map_zero, zero_mul]
    · rw [quadCycleGenericOff, ite_eq_right fun h' => h ⟨h'.1, (hν ν h0).mp h'.2⟩, mul_zero]

/-- **Off `Z`**: for `p ≥ 5`, `|∑ Φ(x) conj Φ(y) A_off(x, y)| ≤ R / (p − 1) ∑ |Φ|²` with
`R = p² (4 √p + 2) + 4 p (p − 1)`. -/
theorem norm_sum_quadCycleGenericOff_le (hp5 : 5 ≤ p) (Φ : ZMod p × ZMod p → ℂ) :
    ‖∑ x, ∑ y, Φ x * star (Φ y) * quadCycleGenericOff x y‖ ≤
      (p ^ 2 * (4 * √p + 2) + 4 * p * ((p - 1 : ℕ) : ℝ)) / ((p - 1 : ℕ) : ℝ) *
        ∑ x, ‖Φ x‖ ^ 2 := by
  have hp : p ≠ 2 := by omega
  have hc : 0 ≤ 4 * √p + 2 := by positivity
  have hp1 : (0 : ℝ) ≤ ((p - 1 : ℕ) : ℝ) := Nat.cast_nonneg _
  set B : ZMod p × ZMod p → ZMod p × ZMod p → ℝ := fun x y =>
    if quadCycleLead x ≠ 0 ∧ quadCycleLead y ≠ 0 then
      (if quadCycleDiscr x y ≠ 0 then 4 * √p + 2 else ((p - 1 : ℕ) : ℝ)) else 0 with hB
  have hBsymm (x y : ZMod p × ZMod p) : B x y = B y x := by
    simp only [hB, quadCycleDiscr_comm x y, and_comm]
  have hrow (x : ZMod p × ZMod p) :
      ∑ y, B x y ≤ p ^ 2 * (4 * √p + 2) + 4 * p * ((p - 1 : ℕ) : ℝ) := by
    by_cases hx : quadCycleLead x = 0
    · simp only [hB, hx, ne_eq, not_true_eq_false, false_and, ↓reduceIte, sum_const_zero]
      positivity
    calc ∑ y, B x y ≤ ∑ y, ((4 * √p + 2) +
          (if quadCycleDiscr x y = 0 then ((p - 1 : ℕ) : ℝ) else 0)) :=
          sum_le_sum fun y _ => by
            simp only [hB]
            split_ifs <;> first | linarith | (exfalso; tauto)
      _ = p ^ 2 * (4 * √p + 2) +
          (univ.filter fun y => quadCycleDiscr x y = 0).card * ((p - 1 : ℕ) : ℝ) := by
          rw [sum_add_distrib, sum_const, card_univ, Fintype.card_prod, ZMod.card, ← sum_filter,
            sum_const, nsmul_eq_mul, nsmul_eq_mul]
          push_cast
          ring
      _ ≤ _ := by
          gcongr
          exact_mod_cast card_filter_quadCycleDiscr_le hp5 hx
  refine norm_sum_sum_mul_le_of_scaleTwist (K := quadCycleGenericOff)
    (fun c hc x y => quadCycleGenericOff_smul hc x y) B (fun χ x y => ?_) hrow
    (fun y => (sum_congr rfl fun x _ => hBsymm x y).trans_le (hrow y)) Φ
  rw [scaleTwist_quadCycleGenericOff]
  simp only [hB]
  split_ifs with h hD
  · exact norm_scaleTwist_quadCycleGeneric_le hp χ h.2 hD
  · exact norm_scaleTwist_le χ norm_quadCycleGeneric_le x y
  · simp

example := norm_sum_quadCycleGenericOff_le (p := 5) le_rfl 0

/-- **Through `Z`**: for `p` odd, `|∑ Φ(x) conj Φ(y) (A − A_off)(x, y)| ≤ 4 p √p ∑ |Φ|²`. -/
theorem norm_sum_quadCycleGeneric_sub_off_le (hp : p ≠ 2) (Φ : ZMod p × ZMod p → ℂ) :
    ‖∑ x, ∑ y, Φ x * star (Φ y) * (quadCycleGeneric x y - quadCycleGenericOff x y)‖ ≤
      4 * p * √p * ∑ x, ‖Φ x‖ ^ 2 := by
  set z : ZMod p × ZMod p → ℝ := fun x => if quadCycleLead x = 0 then 1 else 0 with hz
  have hz0 (x : ZMod p × ZMod p) : 0 ≤ z x := by simp only [hz]; split_ifs <;> norm_num
  have hentry (x y : ZMod p × ZMod p) :
      ‖quadCycleGeneric x y - quadCycleGenericOff x y‖ ≤ z x + z y := by
    have h1 := norm_quadCycleGeneric_le x y
    unfold quadCycleGenericOff
    by_cases hx : quadCycleLead x = 0 <;> by_cases hy : quadCycleLead y = 0 <;>
      simp [hz, hx, hy] <;> linarith
  set N := ∑ x, ‖Φ x‖ ^ 2
  have hN : 0 ≤ N := by positivity
  have hZ : ∑ x, z x ^ 2 ≤ 4 * p := by
    have hcard : ∑ x, z x ^ 2 =
        ((univ.filter fun x : ZMod p × ZMod p => quadCycleLead x = 0).card : ℝ) := by
      rw [card_filter]
      push_cast
      exact sum_congr rfl fun x _ => by simp only [hz]; split_ifs <;> norm_num
    rw [hcard]
    exact_mod_cast card_filter_quadCycleLead_le hp
  have hzs : √(∑ x, z x ^ 2) ≤ 2 * √p := by
    calc _ ≤ √(4 * p) := Real.sqrt_le_sqrt hZ
      _ = 2 * √p := by
        rw [Real.sqrt_mul (by norm_num), show (4 : ℝ) = 2 ^ 2 by norm_num,
          Real.sqrt_sq (by norm_num)]
  have hX : ∑ x, z x * ‖Φ x‖ ≤ 2 * √p * √N :=
    (Real.sum_mul_le_sqrt_mul_sqrt univ z fun x => ‖Φ x‖).trans
      (mul_le_mul_of_nonneg_right hzs (Real.sqrt_nonneg _))
  have hY : ∑ x, ‖Φ x‖ ≤ p * √N := by
    have h := Real.sum_mul_le_sqrt_mul_sqrt univ (fun _ => (1 : ℝ)) fun x => ‖Φ x‖
    simp only [one_mul, one_pow, sum_const, card_univ, Fintype.card_prod, ZMod.card,
      nsmul_eq_mul, mul_one] at h
    rwa [Nat.cast_mul, ← sq, Real.sqrt_sq (Nat.cast_nonneg p)] at h
  calc _ ≤ ∑ x, ∑ y, ‖Φ x‖ * ‖Φ y‖ * (z x + z y) :=
        (norm_sum_le _ _).trans (sum_le_sum fun x _ => (norm_sum_le _ _).trans
          (sum_le_sum fun y _ => by
            rw [norm_mul, norm_mul, norm_star]
            exact mul_le_mul_of_nonneg_left (hentry x y) (by positivity)))
    _ = (∑ x, z x * ‖Φ x‖) * (∑ y, ‖Φ y‖) + (∑ x, ‖Φ x‖) * (∑ y, z y * ‖Φ y‖) := by
        rw [sum_mul_sum, sum_mul_sum, ← sum_add_distrib]
        refine sum_congr rfl fun x _ => ?_
        rw [← sum_add_distrib]
        exact sum_congr rfl fun y _ => by ring
    _ = 2 * ((∑ x, z x * ‖Φ x‖) * ∑ y, ‖Φ y‖) := by ring
    _ ≤ 2 * ((2 * √p * √N) * (p * √N)) :=
        mul_le_mul_of_nonneg_left (mul_le_mul hX hY (sum_nonneg fun _ _ => norm_nonneg _)
          (by positivity)) two_pos.le
    _ = 4 * p * √p * (√N * √N) := by ring
    _ = 4 * p * √p * N := by rw [Real.mul_self_sqrt hN]

example := norm_sum_quadCycleGeneric_sub_off_le (p := 3) (by decide) 0

/-- **The generic four-cycles through scaling blocks**: for `p ≥ 5`,
`|∑_{x, y} Φ(x) conj Φ(y) A(x, y)| ≤ (9 √p + 7) p ∑ |Φ|²`. -/
theorem norm_sum_quadCycleGeneric_le_blocks (hp5 : 5 ≤ p) (Φ : ZMod p × ZMod p → ℂ) :
    ‖∑ x, ∑ y, Φ x * star (Φ y) * quadCycleGeneric x y‖ ≤
      (9 * √p + 7) * p * ∑ x, ‖Φ x‖ ^ 2 := by
  have hN : 0 ≤ ∑ x, ‖Φ x‖ ^ 2 := by positivity
  have hsplit : ∑ x, ∑ y, Φ x * star (Φ y) * quadCycleGeneric x y =
      ∑ x, ∑ y, Φ x * star (Φ y) * quadCycleGenericOff x y +
        ∑ x, ∑ y, Φ x * star (Φ y) * (quadCycleGeneric x y - quadCycleGenericOff x y) := by
    rw [← sum_add_distrib]
    refine sum_congr rfl fun x _ => ?_
    rw [← sum_add_distrib]
    exact sum_congr rfl fun y _ => by ring
  have hR : (p ^ 2 * (4 * √p + 2) + 4 * p * ((p - 1 : ℕ) : ℝ)) / ((p - 1 : ℕ) : ℝ) ≤
      (5 * √p + 7) * p := by
    have hp5' : (5 : ℝ) ≤ p := by exact_mod_cast hp5
    rw [Nat.cast_pred (by omega), div_le_iff₀ (by linarith)]
    nlinarith [mul_nonneg (mul_nonneg (Real.sqrt_nonneg (p : ℝ)) (by linarith : (0 : ℝ) ≤ p))
      (by linarith : (0 : ℝ) ≤ p - 5), mul_nonneg (by linarith : (0 : ℝ) ≤ p)
      (by linarith : (0 : ℝ) ≤ p - 3)]
  rw [hsplit]
  calc _ ≤ _ := norm_add_le _ _
    _ ≤ (5 * √p + 7) * p * ∑ x, ‖Φ x‖ ^ 2 + 4 * p * √p * ∑ x, ‖Φ x‖ ^ 2 :=
        add_le_add ((norm_sum_quadCycleGenericOff_le hp5 Φ).trans
          (mul_le_mul_of_nonneg_right hR hN)) (norm_sum_quadCycleGeneric_sub_off_le (by omega) Φ)
    _ = _ := by ring

example := norm_sum_quadCycleGeneric_le_blocks (p := 5) le_rfl 0

end Transformer.Grokking.FlatSpectrum
