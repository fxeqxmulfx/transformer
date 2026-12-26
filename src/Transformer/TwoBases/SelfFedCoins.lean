module

public import Transformer.TwoBases.SelfFedMoves
public import Mathlib.MeasureTheory.Integral.Prod

/-!
# The pulls of many pairs on one clock, and two coins

Source: `experiments/capri_milli_mixed/README.md`, § *Where the square comes from*, for the model of
`SelfFedMoves.lean`. An entry of the table is pulled by its own pair and the clock by the mean over
all pairs.

* `integral_mean_pull_sq`: if the pulls of the pairs do not go together, the mean square of their
  mean is that of one over their number. If they all go together it is that of one.
* `isAtRest_coins`: an error and a noise of two fair coins, at rest under a step of `6 / 25`. The
  examples of the files on the drift stand on it.

That the errors of the pairs, which share the clock, do not go together is an approximation: it
holds for small steps, where nearly all of a pull is noise.
-/

@[expose] public section

namespace Transformer.TwoBases

open MeasureTheory

/-- **The mean over many pairs is quieter**: if the pulls of the pairs have one mean square and do
not go together, that of their mean is as many times smaller as there are pairs. -/
theorem integral_mean_pull_sq {Ω Pair : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [Fintype Pair]
    [Nonempty Pair] {pulls : Pair → Ω → ℝ} {meanSquare : ℝ}
    (hpulls : ∀ pair, MemLp (pulls pair) 2 μ)
    (hsquare : ∀ pair, ∫ ω, pulls pair ω ^ 2 ∂μ = meanSquare)
    (hapart : ∀ pair other, pair ≠ other → ∫ ω, pulls pair ω * pulls other ω ∂μ = 0) :
    ∫ ω, ((∑ pair, pulls pair ω) / Fintype.card Pair) ^ 2 ∂μ = meanSquare / Fintype.card Pair := by
  classical
  have hcross : ∀ pair other, Integrable (fun ω => pulls pair ω * pulls other ω) μ :=
    fun pair other => (hpulls pair).integrable_mul (hpulls other)
  have hform : (fun ω => ((∑ pair, pulls pair ω) / Fintype.card Pair) ^ 2) = fun ω =>
      (∑ pair, ∑ other, pulls pair ω * pulls other ω) / (Fintype.card Pair : ℝ) ^ 2 := by
    funext ω
    rw [div_pow, sq (∑ pair, _), Finset.sum_mul_sum]
  have hone : ∀ pair, ∑ other, ∫ ω, pulls pair ω * pulls other ω ∂μ = meanSquare := fun pair => by
    rw [Finset.sum_eq_single pair (fun other _ hother => hapart pair other hother.symm)
      (fun h => absurd (Finset.mem_univ pair) h), ← hsquare pair]
    simp_rw [sq]
  have hcard : (Fintype.card Pair : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  rw [hform, integral_div, integral_finsetSum _ fun pair _ => integrable_finsetSum _ fun other _ =>
    hcross pair other]
  simp_rw [integral_finsetSum _ fun other _ => hcross _ other, hone]
  simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  field_simp

instance : IsProbabilityMeasure coin :=
  isProbabilityMeasure_iff_real.mpr (by simpa using integral_coin fun _ => 1)

/-- Two fair coins. -/
noncomputable def coins : Measure (Bool × Bool) := coin.prod coin

instance : IsProbabilityMeasure coins := by
  unfold coins
  infer_instance

lemma integral_coins (f : Bool × Bool → ℝ) : ∫ faces, f faces ∂coins =
    (f (true, true) + f (true, false) + f (false, true) + f (false, false)) / 4 := by
  rw [coins, integral_prod _ .of_finite]
  simp only [integral_coin]
  ring

/-- The error is one coin, and the noise of the batch another. -/
def coinError (faces : Bool × Bool) : ℝ := side faces.1

/-- The pull of a wall of the steepness 3 at that error, with a noise of 4. -/
def coinPull (faces : Bool × Bool) : ℝ := 3 * side faces.1 + 4 * side faces.2

lemma integral_coinPull_sq : ∫ faces, coinPull faces ^ 2 ∂coins = 5 ^ 2 := by
  rw [integral_coins]
  norm_num [coinPull, side]

/-- A step of `6 / 25` leaves the error where it is. -/
lemma isAtRest_coins : IsAtRest coins coinError coinPull (6 / 25) where
  memLp_error := .of_discrete
  memLp_pull := .of_discrete
  integral_error := by rw [integral_coins]; norm_num [coinError, side]
  integral_pull := by rw [integral_coins]; norm_num [coinPull, side]
  rest := by rw [integral_coins, integral_coins]; norm_num [coinError, coinPull, side]

example : ∫ faces, coinError faces * coinPull faces ∂coins =
    6 / 25 * (∫ faces, coinPull faces ^ 2 ∂coins) / 2 :=
  isAtRest_coins.integral_mul (by norm_num)

/-- The same step, read on a function of the slope 2 and the bend 5. -/
example := integral_change_of_rest (step := fun faces => -(6 / 25) * coinPull faces)
  isAtRest_coins.memLp_error .of_discrete (by simpa [sub_eq_add_neg] using isAtRest_coins.rest) 2 5

/-- A weight of the slope 2 and the bend 5 at the rate `3 / 25`, and a mean slope of the loss of
`1 / 10`. -/
example : ∫ faces, noisyMove (3 / 25) 2 5 (1 / 10) (coinError faces) (coinPull faces) ∂coins =
    -(3 / 25 * 2 * (1 / 10)) - (3 / 25) ^ 2 * 2 * 5 * (∫ faces, coinPull faces ^ 2 ∂coins) / 2 :=
  integral_noisyMove (by norm_num; exact isAtRest_coins) (by norm_num) (by norm_num) 5 (1 / 10)

/-- Two pairs, each with a coin of its own. -/
example : ∫ faces, ((∑ pair : Bool, side (if pair then faces.1 else faces.2)) /
    Fintype.card Bool) ^ 2 ∂coins = 1 / Fintype.card Bool := by
  refine integral_mean_pull_sq
    (pulls := fun (pair : Bool) (faces : Bool × Bool) => side (if pair then faces.1 else faces.2))
    (fun _ => .of_discrete) (fun pair => ?_) fun pair other hne => ?_
  · rw [integral_coins]
    cases pair <;> norm_num [side]
  · rw [integral_coins]
    cases pair <;> cases other <;> simp_all [side]

end Transformer.TwoBases
