module

public import Mathlib.Analysis.MeanInequalitiesPow
public import Transformer.TwoBases.Cooldown.Normal
public import Transformer.TwoBases.Cooldown.TailPower

/-!
# How many answers are wrong after the spread has fallen

Source: `experiments/capri_milli_convergence/tracks/cooldown.md`, *The number of wrong answers*. Every
triple has a margin at the minimum and a direction in which its margin moves, with a pull and a kick of
its own. The directions may hang together in any way: what is counted is a mean.

* `integral_card_wrong`: the mean number of wrong answers is the sum of the chances.
* `sum_tail_mem`: if all spreads fall by the factor `scale`, a mean number of `wrong` among `N` falls to
  at least `N / 2 * (2 * wrong / N) ^ (scale ^ 2)` and at most `wrong`.
* `card_wrong_mem`: the same for two updates of runs whose spreads fall by at most that factor.

With 5 to 6,164 wrong of the 451,632 triples, as in the recorded networks, and the falls of `recipe_fall`
the lower bound is far below `10⁻⁹⁰`. So it says no more than that the later number is somewhere between `0`
and the first. `CountAlone` shows that both ends occur.
-/

@[expose] public section

namespace Transformer.TwoBases.Cooldown

open Finset MeasureTheory ProbabilityTheory

variable {Triple : Type*} [Fintype Triple]

section Runs

variable {Ω : Type*} {space : MeasurableSpace Ω} {μ : Measure Ω} [IsProbabilityMeasure μ]
  {noise place : Triple → ℕ → Ω → ℝ} {rate : ℕ → ℝ} {pull kick margin : Triple → ℝ}
  {start : Triple → NNReal}

open scoped Classical in
/-- **The mean number of wrong answers** after an update is the sum of the chances of the triples. -/
theorem integral_card_wrong
    (runs : ∀ triple, IsNormalRun μ (noise triple) rate (pull triple) (kick triple) (start triple)
      (place triple)) {time : ℕ}
    (positive : ∀ triple, 0 < meanSquare rate (pull triple) (kick triple) (start triple) time) :
    ∫ ω, (#{triple | margin triple + place triple time ω ≤ 0} : ℝ) ∂μ = ∑ triple,
      tail (margin triple / √(meanSquare rate (pull triple) (kick triple) (start triple) time)) := by
  have events : ∀ triple, NullMeasurableSet {ω | margin triple + place triple time ω ≤ 0} μ :=
    fun triple => nullMeasurableSet_le ((runs triple).law time |>.aemeasurable.const_add _)
      aemeasurable_const
  have counted : ∀ ω, (#{triple | margin triple + place triple time ω ≤ 0} : ℝ) =
      ∑ triple, {ω | margin triple + place triple time ω ≤ 0}.indicator (fun _ => (1 : ℝ)) ω :=
    fun ω => by
      rw [Finset.card_filter]
      push_cast
      rfl
  simp only [counted]
  rw [integral_finsetSum _ fun triple _ => (integrable_const (1 : ℝ)).indicator₀ (events triple)]
  refine sum_congr rfl fun triple _ => ?_
  rw [integral_indicator₀ (events triple), setIntegral_const, smul_eq_mul, mul_one,
    (runs triple).wrong_eq (positive triple)]

end Runs

/-- **What a smaller spread makes of the number of wrong answers.** `height` is the margin of a triple
in units of its spread, and all spreads fall by the factor `scale`. The lower bound is a power: half of
the triples times the share, doubled, to the power `scale ^ 2`. -/
theorem sum_tail_mem [Nonempty Triple] {height : Triple → ℝ} (height_nonneg : ∀ triple, 0 ≤ height triple)
    {scale : ℝ} (scale_ge : 1 ≤ scale) :
    Fintype.card Triple / 2 *
        (2 * (∑ triple, tail (height triple)) / Fintype.card Triple) ^ (scale ^ 2) ≤
      ∑ triple, tail (scale * height triple) ∧
    ∑ triple, tail (scale * height triple) ≤ ∑ triple, tail (height triple) := by
  have count_pos : (0 : ℝ) < Fintype.card Triple := by exact_mod_cast Fintype.card_pos
  constructor
  · have mean := Real.rpow_arith_mean_le_arith_mean_rpow (univ : Finset Triple)
      (fun _ => (Fintype.card Triple : ℝ)⁻¹) (fun triple => 2 * tail (height triple))
      (fun _ _ => by positivity) (by simp [count_pos.ne']) (fun triple _ => by
        have := tail_nonneg (height triple)
        positivity) (one_le_pow₀ scale_ge : 1 ≤ scale ^ 2)
    rw [← mul_sum, ← mul_sum, ← mul_sum] at mean
    have each : ∑ triple, (2 * tail (height triple)) ^ (scale ^ 2) ≤
        2 * ∑ triple, tail (scale * height triple) := by
      rw [mul_sum]
      exact sum_le_sum fun triple _ => tail_rpow_le (height_nonneg triple) scale_ge
    have whole := mean.trans (mul_le_mul_of_nonneg_left each (by positivity))
    rw [show 2 * (∑ triple, tail (height triple)) / (Fintype.card Triple : ℝ) =
      (Fintype.card Triple : ℝ)⁻¹ * (2 * ∑ triple, tail (height triple)) by ring]
    refine (mul_le_mul_of_nonneg_left whole (by positivity)).trans_eq ?_
    field_simp
  · exact sum_le_sum fun triple _ =>
      tail_antitone (le_mul_of_one_le_left (height_nonneg triple) scale_ge)

/-- At exactly half of the triples the two bounds meet: every margin is `0`, and the number stays. -/
lemma sum_tail_eq_of_half [Nonempty Triple] {height : Triple → ℝ}
    (height_nonneg : ∀ triple, 0 ≤ height triple)
    (half : ∑ triple, tail (height triple) = Fintype.card Triple / 2) {scale : ℝ} (scale_ge : 1 ≤ scale) :
    ∑ triple, tail (scale * height triple) = Fintype.card Triple / 2 := by
  have count_pos : (0 : ℝ) < Fintype.card Triple := by exact_mod_cast Fintype.card_pos
  have both := sum_tail_mem height_nonneg scale_ge
  have whole : 2 * ((Fintype.card Triple : ℝ) / 2) / Fintype.card Triple = 1 := by field_simp
  rw [half, whole, Real.one_rpow, mul_one] at both
  exact le_antisymm both.2 both.1

section Runs

variable {Ω : Type*} {space : MeasurableSpace Ω} {μ : Measure Ω} [IsProbabilityMeasure μ]
  {noise place : Triple → ℕ → Ω → ℝ} {rate : ℕ → ℝ} {pull kick margin : Triple → ℝ}
  {start : Triple → NNReal}

open scoped Classical in
/-- **The mean number of wrong answers at a later update, from that at an earlier one.** No margin at the
minimum is negative, and between the two updates every mean square falls, by the factor `scale ^ 2` at
most. The upper bound is the first number itself. The lower one is a power of its share among all triples:
for the falls of the recipe's cooldown (`recipe_fall`) it is next to `0`. -/
theorem card_wrong_mem [Nonempty Triple]
    (runs : ∀ triple, IsNormalRun μ (noise triple) rate (pull triple) (kick triple) (start triple)
      (place triple)) (margin_nonneg : ∀ triple, 0 ≤ margin triple) {first later : ℕ} {scale : ℝ}
    (scale_ge : 1 ≤ scale)
    (positive : ∀ triple, 0 < meanSquare rate (pull triple) (kick triple) (start triple) first)
    (falls : ∀ triple, meanSquare rate (pull triple) (kick triple) (start triple) later ≤
      meanSquare rate (pull triple) (kick triple) (start triple) first)
    (falls_le : ∀ triple, meanSquare rate (pull triple) (kick triple) (start triple) first ≤
      scale ^ 2 * meanSquare rate (pull triple) (kick triple) (start triple) later) :
    let wrong : ℕ → ℝ := fun time =>
      ∫ ω, (#{triple | margin triple + place triple time ω ≤ 0} : ℝ) ∂μ
    Fintype.card Triple / 2 * (2 * wrong first / Fintype.card Triple) ^ (scale ^ 2) ≤ wrong later ∧
      wrong later ≤ wrong first := by
  intro wrong
  have scale_pos : 0 < scale := by linarith
  have still : ∀ triple, 0 < meanSquare rate (pull triple) (kick triple) (start triple) later :=
    fun triple => by
      have := (positive triple).trans_le (falls_le triple)
      exact pos_of_mul_pos_right this (by positivity)
  simp only [wrong]
  rw [integral_card_wrong runs positive, integral_card_wrong runs still]
  have roots := fun triple => Real.sqrt_pos.2 (positive triple)
  have later_roots := fun triple => Real.sqrt_pos.2 (still triple)
  constructor
  · refine (sum_tail_mem (fun triple => div_nonneg (margin_nonneg triple) (roots triple).le)
      scale_ge).1.trans (sum_le_sum fun triple _ => tail_antitone ?_)
    rw [← mul_div_assoc, div_le_div_iff₀ (later_roots triple) (roots triple), mul_right_comm]
    have root := Real.sqrt_le_sqrt (falls_le triple)
    rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq scale_pos.le] at root
    exact (mul_le_mul_of_nonneg_left root (margin_nonneg triple)).trans_eq (by ring)
  · refine sum_le_sum fun triple _ => tail_antitone ?_
    exact div_le_div_of_nonneg_left (margin_nonneg triple) (later_roots triple)
      (Real.sqrt_le_sqrt (falls triple))

end Runs

end Transformer.TwoBases.Cooldown
