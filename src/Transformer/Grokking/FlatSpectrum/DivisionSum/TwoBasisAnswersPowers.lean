module

public import Mathlib.Analysis.Normed.Module.FiniteDimension
public import Mathlib.LinearAlgebra.Vandermonde
public import Mathlib.NumberTheory.DirichletCharacter.Bounds
public import Transformer.Grokking.FlatSpectrum.DivisionSum.TwoBasisDefs
public import Transformer.Grokking.FlatSpectrum.ReadoutChoice
public import Transformer.Grokking.FlatSpectrum.Training.CharacterCode

/-!
# Two layers for `a / b + c`: powers of a near feature, and the room of the answers

Source: Field Notes, *Capri-Milli computes a / b + c in two bases*
(`experiments/rotate90_analytic/blog/src/two-bases.ts`), and the model of `TwoBasisDefs`. The
second layer reads the powers `1, z, …, z ^ 96` of the output `z` of the first layer. This file has
what carries an error of the first layer to the answers.

* If `z` is within `δ` of a number `w` of modulus at most one, `z ^ n` is within `(1 + δ) ^ n - 1`
  of `w ^ n` (`norm_pow_sub_pow_le_one_add_pow`). For `n ≤ 96` and `δ ≤ 1/96` this is at most
  `exp (96 δ) - 1 ≤ 192 δ` (`one_add_pow_sub_one_le`). The `97` powers together move a readout
  `v` by at most `97 · 192 · δ · ‖v‖ = 18624 δ ‖v‖` (`norm_sum_pow_sub_pow_mul_le`), where `‖v‖`
  is the largest modulus of an entry.
* For an injective `χ` the values at the `97` quotients are distinct, so the powers form an
  invertible Vandermonde matrix: some vector converts them to the additive wave, and they bound
  every vector from below (`exists_conversion_bounded_below`).
* The codewords `ψ q` are the corners of a regular 97-gon, whose sides have the length
  `2 sin (π/97)`. An entry nearer than half a side to the codeword of the right answer is read
  correctly (`answers_of_norm_sub_lt_sin`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix Transformer.Grokking.FlatSpectrum.Training

attribute [local instance] fact97

/-- **Powers of a near number are near**: if `|z - w| ≤ δ` and `|w| ≤ 1`, then
`|z ^ n - w ^ n| ≤ (1 + δ) ^ n - 1`, by induction from
`z ^ (n + 1) - w ^ (n + 1) = (z ^ n - w ^ n) z + w ^ n (z - w)`. -/
theorem norm_pow_sub_pow_le_one_add_pow {feature center : ℂ} {tolerance : ℝ}
    (near : ‖feature - center‖ ≤ tolerance) (center_le : ‖center‖ ≤ 1) (power : ℕ) :
    ‖feature ^ power - center ^ power‖ ≤ (1 + tolerance) ^ power - 1 := by
  have tolerance_nonneg : 0 ≤ tolerance := (norm_nonneg _).trans near
  have feature_le : ‖feature‖ ≤ 1 + tolerance := by
    calc ‖feature‖ = ‖center + (feature - center)‖ := by rw [add_sub_cancel]
      _ ≤ 1 + tolerance := (norm_add_le _ _).trans (add_le_add center_le near)
  induction power with
  | zero => simp
  | succ power hypothesis =>
    have grown : 0 ≤ (1 + tolerance) ^ power - 1 := (norm_nonneg _).trans hypothesis
    calc ‖feature ^ (power + 1) - center ^ (power + 1)‖
        = ‖(feature ^ power - center ^ power) * feature
            + center ^ power * (feature - center)‖ := by congr 1; ring
      _ ≤ ((1 + tolerance) ^ power - 1) * (1 + tolerance) + 1 * tolerance := by
          refine (norm_add_le _ _).trans (add_le_add ?_ ?_)
          · rw [norm_mul]
            exact mul_le_mul hypothesis feature_le (norm_nonneg _) grown
          · rw [norm_mul, norm_pow]
            exact mul_le_mul (pow_le_one₀ (norm_nonneg _) center_le) near (norm_nonneg _)
              zero_le_one
      _ = (1 + tolerance) ^ (power + 1) - 1 := by ring

example := norm_pow_sub_pow_le_one_add_pow (feature := 1 / 2) (center := 0) (tolerance := 1 / 2)
  (by norm_num) (by norm_num) 3

/-- For `n ≤ 96` and `0 ≤ δ ≤ 1/96`, `(1 + δ) ^ n - 1 ≤ exp (96 δ) - 1 ≤ 192 δ`. -/
lemma one_add_pow_sub_one_le {tolerance : ℝ} (nonneg : 0 ≤ tolerance)
    (small : tolerance ≤ 1 / 96) {power : ℕ} (power_le : power ≤ 96) :
    (1 + tolerance) ^ power - 1 ≤ 192 * tolerance := by
  have exponential : (1 + tolerance) ^ 96 ≤ Real.exp (96 * tolerance) := by
    rw [show (96 : ℝ) * tolerance = ((96 : ℕ) : ℝ) * tolerance by norm_num, Real.exp_natCast_mul]
    exact pow_le_pow_left₀ (by linarith) (by linarith [Real.add_one_le_exp tolerance]) 96
  have linear := (le_abs_self _).trans (Real.abs_exp_sub_one_le (x := 96 * tolerance)
    (by rw [abs_of_nonneg (by linarith)]; linarith))
  rw [abs_of_nonneg (by linarith)] at linear
  linarith [pow_le_pow_right₀ (by linarith : (1 : ℝ) ≤ 1 + tolerance) power_le]

example := one_add_pow_sub_one_le (tolerance := 1 / 100) (by norm_num) (by norm_num) le_rfl

/-- **The error of the feature moves a readout of the `97` powers by at most `18624 δ ‖v‖`**:
`97` terms, each at most `192 δ ‖v‖`. -/
theorem norm_sum_pow_sub_pow_mul_le {feature center : ℂ} {tolerance : ℝ}
    (near : ‖feature - center‖ ≤ tolerance) (center_le : ‖center‖ ≤ 1)
    (small : tolerance ≤ 1 / 96) (readout : Fin 97 → ℂ) :
    ‖∑ power : Fin 97, feature ^ (power : ℕ) * readout power -
        ∑ power : Fin 97, center ^ (power : ℕ) * readout power‖ ≤
      18624 * tolerance * ‖readout‖ := by
  have nonneg : 0 ≤ tolerance := (norm_nonneg _).trans near
  rw [← Finset.sum_sub_distrib]
  refine (norm_sum_le_of_le (n := fun _ => 192 * tolerance * ‖readout‖) _ fun power _ => ?_).trans
    (le_of_eq (by rw [Finset.sum_const, Finset.card_fin, nsmul_eq_mul]; push_cast; ring))
  rw [← sub_mul, norm_mul]
  exact mul_le_mul ((norm_pow_sub_pow_le_one_add_pow near center_le power).trans
    (one_add_pow_sub_one_le nonneg small (Nat.lt_succ_iff.mp power.isLt)))
    (norm_le_pi_norm readout power) (norm_nonneg _) (by positivity)

example := norm_sum_pow_sub_pow_mul_le (feature := 1 / 100) (center := 0) (tolerance := 1 / 100)
  (by norm_num) (by norm_num) (by norm_num) 1

/-- The witness of the two hypotheses on an injective character. Its values at the `97` quotients
are distinct, so its powers form an invertible Vandermonde matrix: some vector converts them to the
additive wave, and they bound every vector from below. -/
lemma exists_conversion_bounded_below {χ : MulChar (ZMod 97) ℂ} (faithful : Function.Injective χ) :
    ∃ conversion : Fin 97 → ℂ, (∀ quotient, ∑ power : Fin 97,
        χ quotient ^ (power : ℕ) * conversion power = ZMod.stdAddChar quotient) ∧
      ∃ lower > 0, ∀ vector : Fin 97 → ℂ, lower * ∑ power, ‖vector power‖ ^ 2 ≤
        ∑ quotient : ZMod 97, ‖∑ power : Fin 97, χ quotient ^ (power : ℕ) * vector power‖ ^ 2 := by
  let features : Matrix (ZMod 97) (Fin 97) ℂ :=
    Matrix.of fun quotient power => χ quotient ^ (power : ℕ)
  have injective : Function.Injective features.mulVecLin := by
    refine (injective_iff_map_eq_zero _).mpr fun vector zero => ?_
    exact eq_zero_of_forall_index_sum_pow_mul_eq_zero (n := 97) (f := fun quotient => χ quotient)
      faithful fun quotient => congrFun zero quotient
  have surjective := (LinearMap.injective_iff_surjective_of_finrank_eq_finrank
    (by simp [ZMod.card])).mp injective
  obtain ⟨conversion, converts⟩ := surjective fun quotient => ZMod.stdAddChar quotient
  obtain ⟨constant, constant_pos, expands⟩ :=
    features.mulVecLin.exists_antilipschitzWith (LinearMap.ker_eq_bot.mpr injective)
  refine ⟨conversion, fun quotient => congrFun converts quotient,
    1 / (97 * (constant : ℝ) ^ 2), by positivity, fun vector => ?_⟩
  have entry (power : Fin 97) : ‖vector power‖ ^ 2 ≤ (constant : ℝ) ^ 2 *
      ∑ quotient, ‖features.mulVecLin vector quotient‖ ^ 2 := by
    have image : ‖features.mulVecLin vector‖ ≤
        √(∑ quotient, ‖features.mulVecLin vector quotient‖ ^ 2) :=
      (pi_norm_le_iff_of_nonneg (Real.sqrt_nonneg _)).mpr fun quotient =>
        Real.le_sqrt_of_sq_le (Finset.single_le_sum
          (f := fun quotient => ‖features.mulVecLin vector quotient‖ ^ 2)
          (fun _ _ => sq_nonneg _) (Finset.mem_univ quotient))
    have bound := (norm_le_pi_norm vector power).trans
      ((ZeroHomClass.bound_of_antilipschitz _ expands vector).trans
        (mul_le_mul_of_nonneg_left image constant.coe_nonneg))
    refine (pow_le_pow_left₀ (norm_nonneg _) bound 2).trans_eq ?_
    rw [mul_pow, Real.sq_sqrt (by positivity)]
  have total := Finset.sum_le_card_nsmul Finset.univ _ _ fun power _ => entry power
  rw [Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, ← mul_assoc] at total
  rw [one_div_mul_eq_div, div_le_iff₀ (by positivity), mul_comm]
  exact_mod_cast total

example := (exists_injective_mulChar (p := 97)).imp fun _ => exists_conversion_bounded_below

/-- **An entry within half a side of the 97-gon is read correctly**: if
`|X(pair, summand) - ψ(a / b + c)| < sin (π/97)`, the right candidate has the strictly largest
score. With `d ≥ 2 sin (π/97)` the distance of the two codewords, the score of the right one leads
by `d² / 2` at the codeword itself, and the error takes away at most `d` times its modulus. -/
theorem answers_of_norm_sub_lt_sin {X : Matrix Pair (ZMod 97) ℂ} {question : Question}
    (close : ‖X question.1 question.2 - ZMod.stdAddChar (answer question)‖ <
      Real.sin (Real.pi / 97)) : Answers X question := by
  intro candidate different
  have apart := (isMirroredCode_stdAddChar (p := 97) (by norm_num)).2.1 (answer question) candidate
    different
  have double : Real.cos (2 * Real.pi / (97 : ℕ)) = 2 * Real.cos (Real.pi / 97) ^ 2 - 1 := by
    rw [← Real.cos_two_mul]
    congr 1
    push_cast
    ring
  rw [double] at apart
  have right_unit : ‖(ZMod.stdAddChar (answer question) : ℂ)‖ = 1 := AddChar.norm_apply _ _
  have wrong_unit : ‖(ZMod.stdAddChar candidate : ℂ)‖ = 1 := AddChar.norm_apply _ _
  simp only [score]
  generalize (ZMod.stdAddChar (answer question) : ℂ) = right at *
  generalize (ZMod.stdAddChar candidate : ℂ) = wrong at *
  generalize X question.1 question.2 = entry at *
  have side : 2 * Real.sin (Real.pi / 97) ≤ ‖right - wrong‖ :=
    le_of_sq_le_sq (by linarith [Real.sin_sq_add_cos_sq (Real.pi / 97)]) (norm_nonneg _)
  have expansion : (star right * entry).re - (star wrong * entry).re =
      ‖right - wrong‖ ^ 2 / 2 + (star (right - wrong) * (entry - right)).re := by
    have right_square := Complex.sq_norm right
    have wrong_square := Complex.sq_norm wrong
    rw [right_unit, Complex.normSq_apply] at right_square
    rw [wrong_unit, Complex.normSq_apply] at wrong_square
    simp only [Complex.sq_norm, Complex.normSq_apply, Complex.star_def, Complex.mul_re,
      Complex.sub_re, Complex.sub_im, Complex.conj_re, Complex.conj_im]
    linear_combination (wrong_square - right_square) / 2
  have reading := neg_le_of_abs_le ((Complex.abs_re_le_norm
    (star (right - wrong) * (entry - right))).trans_eq
      ((norm_mul _ _).trans (by rw [norm_star])))
  have lead : ‖right - wrong‖ * ‖entry - right‖ < ‖right - wrong‖ * (‖right - wrong‖ / 2) :=
    mul_lt_mul_of_pos_left (by linarith) (by linarith [norm_nonneg (entry - right)])
  refine sub_pos.mp ?_
  rw [expansion]
  linarith

example (question : Question) : Answers answerKernel question :=
  answers_of_norm_sub_lt_sin (by
    rw [answerKernel, of_apply, sub_self, norm_zero]
    exact Real.sin_pos_of_pos_of_lt_pi (by positivity) (by linarith [Real.pi_pos]))

end Transformer.Grokking.FlatSpectrum.DivisionSum
