module

public import Transformer.TwoBases.Cooldown.RecipeCount
public import Transformer.TwoBases.Cooldown.Rest

/-!
# The same triples at a constant rate

Source: `experiments/capri_milli_convergence/tracks/cooldown.md`, *With the numbers of the recipe*. The
triples of `RecipeCount`, with the same pulls, kicks, starts and margins, once under the cooldown and once
at the constant rate `0.01`. The start is the rest of that rate.

* `constant_wrong`: at the constant rate the mean number of wrong answers stays between 100 and 140 after
  every update.
* `cooldown_against_constant`: both cases in one statement. In this model, and for these chosen margins,
  the falling rate alone makes the difference.
-/

@[expose] public section

namespace Transformer.TwoBases.Cooldown

open Finset MeasureTheory Real

/-- The chance to pass a height whose square is at least 97% of `(7 / 2) ^ 2`. -/
lemma tail_near_le {height : ℝ} (near : 97 / 100 * (7 / 2) ^ 2 ≤ height ^ 2) (nonneg : 0 ≤ height) :
    tail height ≤ 140 / 451632 := by
  have height_ge : 3447 / 1000 ≤ height := by
    by_contra! short
    nlinarith
  refine (tail_le_density_div (by linarith)).trans ?_
  have power : exp (-height ^ 2 / 2) ≤ exp (-1) ^ 6 * (1 - 59 / 1000)⁻¹ := by
    have small : exp (59 / 1000 : ℝ) ≤ (1 - 59 / 1000)⁻¹ := by
      rw [← neg_neg (59 / 1000 : ℝ), exp_neg]
      exact inv_anti₀ (by norm_num) (by linarith [add_one_le_exp (-(59 / 1000) : ℝ)])
    refine le_trans ?_ (mul_le_mul_of_nonneg_left small (by positivity))
    rw [← exp_natCast_mul, ← exp_add, exp_le_exp]
    push_cast
    linarith
  have high := pow_le_pow_left₀ (exp_pos _).le exp_neg_one_lt_d9.le 6
  rw [density_eq]
  calc _ ≤ (2506 / 1000)⁻¹ * ((0.3678794412 : ℝ) ^ 6 * (1 - 59 / 1000)⁻¹) / (3447 / 1000) := by
        refine div_le_div₀ (by norm_num) ?_ (by norm_num) height_ge
        refine mul_le_mul (inv_anti₀ (by norm_num) le_root) (power.trans ?_) (exp_pos _).le (by norm_num)
        exact mul_le_mul_of_nonneg_right high (by norm_num)
    _ ≤ _ := by norm_num

variable {Triple Ω Ω' : Type*} [Fintype Triple] {space : MeasurableSpace Ω} {μ : Measure Ω}
  [IsProbabilityMeasure μ] {noise place : Triple → ℕ → Ω → ℝ} {space' : MeasurableSpace Ω'}
  {μ' : Measure Ω'} [IsProbabilityMeasure μ'] {noise' place' : Triple → ℕ → Ω' → ℝ}
  {pull kick margin : Triple → ℝ} {start : Triple → NNReal}
  (card : Fintype.card Triple = 451632)
  (pull_mem : ∀ triple, 3 / 4 ≤ pull triple ∧ pull triple ≤ 30) (kick_pos : ∀ triple, 0 < kick triple)
  (at_rest : ∀ triple, (start triple : ℝ) =
    kick triple ^ 2 * (1 / 100) / (pull triple * (2 - 1 / 100 * pull triple)))
  (margins : ∀ triple, margin triple =
    7 / 2 * √(meanSquare (cooling (1 / 100) 44105) (pull triple) (kick triple) (start triple) 3058))
  (steady : ∀ triple, IsNormalRun μ (noise triple) (fun _ => 1 / 100) (pull triple) (kick triple)
    (start triple) (place triple))

include card pull_mem kick_pos at_rest margins steady

open scoped Classical in
/-- **At the constant rate the mean number of wrong answers stays.** The triples and their margins are those
of `recipe_wrong_file` and `recipe_wrong_end`, for a start at the rest of the rate `0.01`. After every
update between 100 and 140 triples are wrong on the mean. -/
theorem constant_wrong (time : ℕ) :
    100 ≤ ∫ ω, (#{triple | margin triple + place triple time ω ≤ 0} : ℝ) ∂μ ∧
      ∫ ω, (#{triple | margin triple + place triple time ω ≤ 0} : ℝ) ∂μ ≤ 140 := by
  have start_pos : ∀ triple, (0 : ℝ) < start triple := fun triple => by
    have := kick_pos triple
    have pull_pos : 0 < pull triple := by linarith [(pull_mem triple).1]
    have room : 0 < 2 - 1 / 100 * pull triple := by linarith [(pull_mem triple).2]
    rw [at_rest]
    positivity
  have still : ∀ triple, meanSquare (fun _ => 1 / 100) (pull triple) (kick triple) (start triple) time =
      start triple := fun triple => by
    rw [at_rest]
    exact meanSquare_const (by linarith [(pull_mem triple).1]) (by linarith [(pull_mem triple).2]) time
  rw [integral_card_wrong steady fun triple => (still triple).symm ▸ start_pos triple]
  simp only [still]
  have each : ∀ triple, 100 / 451632 ≤ tail (margin triple / √(start triple)) ∧
      tail (margin triple / √(start triple)) ≤ 140 / 451632 := fun triple => by
    obtain ⟨low, high⟩ := recipe_file_mem (pull_mem triple).1 (pull_mem triple).2 (at_rest triple)
    have positive := start_pos triple
    have root_pos := sqrt_pos.2 positive
    rw [margins]
    constructor
    · refine tail_mem.1.trans (tail_antitone ?_)
      rw [div_le_iff₀ root_pos]
      exact mul_le_mul_of_nonneg_left (sqrt_le_sqrt high) (by norm_num)
    · refine tail_near_le ?_ (by positivity)
      rw [div_pow (7 / 2 * _), mul_pow (7 / 2 : ℝ), sq_sqrt ((by positivity : (0 : ℝ) ≤ _).trans low),
        sq_sqrt positive.le, le_div_iff₀ positive]
      linarith
  have lower := card_nsmul_le_sum univ _ _ fun triple _ => (each triple).1
  have upper := sum_le_card_nsmul univ _ _ fun triple _ => (each triple).2
  rw [card_univ, card, nsmul_eq_mul] at lower upper
  push_cast at lower upper
  constructor <;> linarith

open scoped Classical in
/-- **The cooldown against the constant rate, with everything else the same.** The triples have the same
pulls, kicks, starts and margins. Under the cooldown between 100 and 120 are wrong on the mean after its
first 3,058 updates, and with a probability of at most `10⁻⁶` any is wrong after its last. At the constant
rate between 100 and 140 are wrong on the mean after every update. The margins are chosen by hand, `7 / 2`
times the spread after the 3,058 updates; the networks' margins and pulls are not in this. -/
theorem cooldown_against_constant
    (falling : ∀ triple, IsNormalRun μ' (noise' triple) (cooling (1 / 100) 44105) (pull triple)
      (kick triple) (start triple) (place' triple)) :
    (100 ≤ ∫ ω, (#{triple | margin triple + place' triple 3058 ω ≤ 0} : ℝ) ∂μ' ∧
      ∫ ω, (#{triple | margin triple + place' triple 3058 ω ≤ 0} : ℝ) ∂μ' ≤ 120) ∧
    μ'.real {ω | ∃ triple, margin triple + place' triple 44105 ω ≤ 0} ≤ 1 / 10 ^ 6 ∧
    ∀ time, 100 ≤ ∫ ω, (#{triple | margin triple + place triple time ω ≤ 0} : ℝ) ∂μ ∧
      ∫ ω, (#{triple | margin triple + place triple time ω ≤ 0} : ℝ) ∂μ ≤ 140 := by
  have starts := fun triple => recipe_start_mem (pull_mem triple).1 (pull_mem triple).2 (at_rest triple)
  exact ⟨recipe_wrong_file card falling pull_mem kick_pos (fun triple => (starts triple).1) margins,
    recipe_wrong_end card falling pull_mem kick_pos
      (fun triple => (starts triple).1) margins fun triple => (starts triple).2,
    constant_wrong card pull_mem kick_pos at_rest margins steady⟩

end Transformer.TwoBases.Cooldown
