module

public import Mathlib.Analysis.Complex.ExponentialBounds
public import Transformer.TwoBases.Cooldown.Count
public import Transformer.TwoBases.Cooldown.Recipe

/-!
# The numbers of the recipe: wrong answers before the cooldown, and none after it

Source: `experiments/capri_milli_convergence/tracks/cooldown.md`, *With the numbers of the recipe*. A
model of the 451,632 seen triples: each margin moves as a place near a minimum under normal draws, with
a pull between `3 / 4` and `30`, and is `7 / 2` times its spread at the minimum, as this spread is after
400,000 updates.

* `recipe_wrong_file`: after 400,000 updates between 100 and 1000 triples are wrong on the mean.
* `recipe_wrong_end`: after the last update the probability that any is wrong is at most `10⁻⁶`.
* `constant_wrong`: had the rate stayed at its peak, the mean number would stay between 100 and 1000 for
  ever.

So in this model nothing but the falling rate makes the last answers right. **It is a model with chosen
margins.** The networks have margins of all sizes, and `count_alone_does_not_tell` says that the number
of wrong answers does not tell them.
-/

@[expose] public section

namespace Transformer.TwoBases.Cooldown

open Finset MeasureTheory ProbabilityTheory Real

/-- The chance to pass three and a half spreads. -/
lemma tail_mem : 100 / 451632 ≤ tail (7 / 2) ∧ tail (7 / 2) ≤ 1000 / 451632 := by
  have power : exp (-(7 / 2 : ℝ) ^ 2 / 2) = exp (-1) ^ 6 * exp (-(1 / 8)) := by
    rw [← exp_natCast_mul, ← exp_add]
    norm_num
  have low := pow_le_pow_left₀ (by norm_num) exp_neg_one_gt_d9.le 6
  have high := pow_le_pow_left₀ (exp_pos _).le exp_neg_one_lt_d9.le 6
  constructor
  · refine le_trans ?_ (mul_density_le_tail (7 / 2))
    have eighth := add_one_le_exp (-(1 / 8) : ℝ)
    have root : √(2 * π) ≤ 25068 / 10000 := by
      rw [sqrt_le_left (by norm_num)]
      linarith [pi_lt_d4]
    have inverse : (25068 / 10000)⁻¹ ≤ (√(2 * π))⁻¹ := inv_anti₀ (by positivity) root
    have product := mul_le_mul low eighth (by norm_num) (by positivity)
    rw [density_eq, power]
    calc (100 : ℝ) / 451632 ≤ 7 / 2 / (1 + (7 / 2) ^ 2) *
          ((25068 / 10000)⁻¹ * (0.36787944116 ^ 6 * (-(1 / 8) + 1))) := by norm_num
      _ ≤ _ := by gcongr
  · refine (tail_le_exp (by norm_num)).trans ?_
    have eighth : exp (-(1 / 8) : ℝ) ≤ 8 / 9 := by
      rw [exp_neg]
      refine inv_le_of_inv_le₀ (by norm_num) ?_
      linarith [add_one_le_exp (1 / 8 : ℝ)]
    rw [power]
    calc _ ≤ (0.3678794412 : ℝ) ^ 6 * (8 / 9) := by gcongr
      _ ≤ _ := by norm_num

/-- The chance to pass it once the mean square has fallen by the factor `4.6`. -/
lemma tail_far_le {height : ℝ} (far : 23 / 5 * (7 / 2) ^ 2 ≤ height ^ 2) (nonneg : 0 ≤ height) :
    451632 * tail height ≤ 1 / 10 ^ 6 := by
  have small : tail height ≤ exp (-1) ^ 28 := by
    refine (tail_le_exp nonneg).trans ?_
    rw [← exp_natCast_mul, exp_le_exp]
    push_cast
    linarith
  have high := pow_le_pow_left₀ (exp_pos _).le exp_neg_one_lt_d9.le 28
  calc _ ≤ 451632 * (0.3678794412 : ℝ) ^ 28 := by linarith
    _ ≤ _ := by norm_num

variable {Triple Ω : Type*} [Fintype Triple] {space : MeasurableSpace Ω} {μ : Measure Ω}
  [IsProbabilityMeasure μ] {noise place : Triple → ℕ → Ω → ℝ} {pull kick margin : Triple → ℝ}
  {start : Triple → NNReal}

/-- If every margin is `7 / 2` times its spread, the mean number of wrong answers is between 100 and
1000. -/
lemma sum_tail_mem_of_margin {spread : Triple → ℝ} (card : Fintype.card Triple = 451632)
    (positive : ∀ triple, 0 < spread triple) (margins : ∀ triple, margin triple = 7 / 2 * √(spread triple)) :
    100 ≤ ∑ triple, tail (margin triple / √(spread triple)) ∧
      ∑ triple, tail (margin triple / √(spread triple)) ≤ 1000 := by
  have each : ∀ triple, margin triple / √(spread triple) = 7 / 2 := fun triple => by
    rw [margins, mul_div_assoc, div_self (sqrt_pos.2 (positive triple)).ne', mul_one]
  simp only [each, sum_const, card_univ, card, nsmul_eq_mul]
  have := tail_mem
  constructor <;> push_cast <;> linarith

section Cooldown

variable (card : Fintype.card Triple = 451632)
  (runs : ∀ triple, IsNormalRun μ (noise triple) (cooling (1 / 100) 44105) (pull triple) (kick triple)
    (start triple) (place triple))
  (pull_mem : ∀ triple, 3 / 4 ≤ pull triple ∧ pull triple ≤ 30) (kick_pos : ∀ triple, 0 < kick triple)
  (start_ge : ∀ triple,
    kick triple ^ 2 * cooling (1 / 100) 44105 0 / (2 * pull triple) ≤ start triple)
  (margins : ∀ triple, margin triple =
    7 / 2 * √(meanSquare (cooling (1 / 100) 44105) (pull triple) (kick triple) (start triple) 3058))

omit [Fintype Triple] in
include pull_mem kick_pos start_ge in
/-- The spread after 400,000 updates is that of a rate near the peak. -/
lemma recipe_spread_pos (triple : Triple) :
    0 < meanSquare (cooling (1 / 100) 44105) (pull triple) (kick triple) (start triple) 3058 := by
  have pull_pos : 0 < pull triple := by linarith [(pull_mem triple).1]
  have rate_pos := (by norm_num : (0 : ℝ) < 98 / 100 * (1 / 100)).trans_le le_cooling_file
  have := kick_pos triple
  refine lt_of_lt_of_le ?_ (rest_le_meanSquare pull_pos (cooling_nonneg (by norm_num) 44105)
    (cooling_antitone (by norm_num) 44105) (start_ge triple) 3057)
  positivity

include card runs pull_mem kick_pos start_ge margins

open scoped Classical in
/-- **After 400,000 updates between 100 and 1000 of the 451,632 triples are wrong on the mean.** -/
theorem recipe_wrong_file :
    100 ≤ ∫ ω, (#{triple | margin triple + place triple 3058 ω ≤ 0} : ℝ) ∂μ ∧
      ∫ ω, (#{triple | margin triple + place triple 3058 ω ≤ 0} : ℝ) ∂μ ≤ 1000 := by
  rw [integral_card_wrong runs (recipe_spread_pos pull_mem kick_pos start_ge)]
  exact sum_tail_mem_of_margin card (recipe_spread_pos pull_mem kick_pos start_ge) margins

omit [IsProbabilityMeasure μ] in
/-- **After the last update no answer is wrong, but for a probability of at most `10⁻⁶`.** The margins at
the minimum have not changed. -/
theorem recipe_wrong_end (start_le : ∀ triple, start triple ≤
      kick triple ^ 2 * cooling (1 / 100) 44105 0 / (pull triple * (1 - pull triple * (1 / 100)))) :
    μ.real {ω | ∃ triple, margin triple + place triple 44105 ω ≤ 0} ≤ 1 / 10 ^ 6 := by
  have found := fun triple => recipe_spread_pos pull_mem kick_pos start_ge triple
  have falls := fun triple => recipe_fall (pull_mem triple).1 (pull_mem triple).2 (start_ge triple)
    (start_le triple)
  have left := fun triple => pos_of_mul_pos_right ((found triple).trans_le (falls triple).2)
    (by norm_num)
  have each : ∀ triple, 451632 * μ.real {ω | margin triple + place triple 44105 ω ≤ 0} ≤
      1 / 10 ^ 6 := fun triple => by
    rw [(runs triple).wrong_eq (left triple), margins]
    refine tail_far_le ?_ (by positivity)
    have square : ∀ one other : ℝ, (7 / 2 * one / other) ^ 2 = (7 / 2) ^ 2 * one ^ 2 / other ^ 2 :=
      fun one other => by ring
    rw [square, sq_sqrt (found triple).le, sq_sqrt (left triple).le, le_div_iff₀ (left triple)]
    linarith [(falls triple).1]
  have union : {ω | ∃ triple, margin triple + place triple 44105 ω ≤ 0} =
      ⋃ triple ∈ (univ : Finset Triple), {ω | margin triple + place triple 44105 ω ≤ 0} := by
    ext ω
    simp
  rw [union]
  refine (measureReal_biUnion_finset_le _ _).trans ?_
  have total := sum_le_card_nsmul univ (fun triple =>
    451632 * μ.real {ω | margin triple + place triple 44105 ω ≤ 0}) (1 / 10 ^ 6) fun triple _ => each triple
  rw [← mul_sum, card_univ, card, nsmul_eq_mul] at total
  push_cast at total
  linarith

end Cooldown

open scoped Classical in
/-- **At the constant peak rate the wrong answers stay.** The same margins, `7 / 2` times the spread, and
a start at rest: after every update between 100 and 1000 triples are wrong on the mean. -/
theorem constant_wrong (card : Fintype.card Triple = 451632)
    (runs : ∀ triple, IsNormalRun μ (noise triple) (fun _ => 1 / 100) (pull triple) (kick triple)
      (start triple) (place triple)) (pull_mem : ∀ triple, 3 / 4 ≤ pull triple ∧ pull triple ≤ 30)
    (kick_pos : ∀ triple, 0 < kick triple) (at_rest : ∀ triple, (start triple : ℝ) =
      kick triple ^ 2 * (1 / 100) / (pull triple * (2 - 1 / 100 * pull triple)))
    (margins : ∀ triple, margin triple = 7 / 2 * √(start triple)) (time : ℕ) :
    100 ≤ ∫ ω, (#{triple | margin triple + place triple time ω ≤ 0} : ℝ) ∂μ ∧
      ∫ ω, (#{triple | margin triple + place triple time ω ≤ 0} : ℝ) ∂μ ≤ 1000 := by
  have steady : ∀ triple, meanSquare (fun _ => 1 / 100) (pull triple) (kick triple) (start triple) time =
      start triple := fun triple => by
    have pull_ge := (pull_mem triple).1
    have pull_le := (pull_mem triple).2
    rw [at_rest]
    exact meanSquare_const (by linarith) (by linarith) time
  have positive : ∀ triple, 0 < meanSquare (fun _ => 1 / 100) (pull triple) (kick triple)
      (start triple) time := fun triple => by
    have pull_ge := (pull_mem triple).1
    have := kick_pos triple
    have room : 0 < 2 - 1 / 100 * pull triple := by linarith [(pull_mem triple).2]
    have pull_pos : 0 < pull triple := by linarith
    rw [steady, at_rest]
    positivity
  rw [integral_card_wrong runs positive]
  exact sum_tail_mem_of_margin card positive fun triple => by rw [margins, steady]

end Transformer.TwoBases.Cooldown
