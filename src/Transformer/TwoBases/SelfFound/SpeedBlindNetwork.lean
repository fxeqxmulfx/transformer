module

public import Transformer.TwoBases.SelfFound.SpeedBlindRates

/-!
# No number of steps is enough for almost every start

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, here how many steps are needed, for the training of `Main`.

`ae_right_from_some_step_on` of `SpeedLateNetwork` finds for almost every start a number of steps
from which on every answer is right. Here the order of the two cannot be turned round. Let the rates
be given, each `1 / (number + 1)` with `number ≥ 100000000`.

* `blindStart_wrong`: from the start `blindStart` no training gives the right answers. After every
  number of steps of every unit the score of `1` at the question `0 / 1 + 0` is larger than that of
  the right answer `0`. The rates fit this start (`blindStart_never_right`), so the null set that
  `two_bases_at_every_rate` leaves out is not empty.
* `eventually_wrong`: let numbers of steps be given too, one for each unit. Then the rates fit all
  starts near `blindStart`, and after these steps the network still gives a wrong answer.
* `no_steps_for_almost_every_start`: these starts are no null set. So no number of steps does for
  almost every start that the rates fit.
* `no_continuous_number_of_steps`: neither does a number of steps that depends on the start, if it
  does so continuously near `blindStart`, for example by a polynomial in the sizes of the units.

For the rates there is such a formula, `RatesFit`, continuous wherever the three sizes of a unit
differ. For the steps there is none. A count has to begin at an event in the run, as in
`right_after_enough_steps`, or to give up a share of the starts.

**What is not said.** How large that share is for a given number of steps. A number that grows
without bound near `blindStart` is not excluded.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset MeasureTheory Filter Topology
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

local instance fact97BlindNetwork : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- The question `0 / 1 + 0`. -/
def zeroQuestion : Question := ((0, 1), 0)

lemma answer_zeroQuestion : answer zeroQuestion = 0 := quotient_at_zero 1 0

variable {number : (Fin 97 → ℕ) × (Fin 97 → ℕ)}

/-- **From `blindStart` no training gives the right answers**: after every number of steps of every
unit the wrong answer `1` to the question `0 / 1 + 0` has a larger score than the right answer `0`.
-/
theorem blindStart_wrong (first_large : 192 ≤ number.1 0) (second_large : 73728 ≤ number.2 0)
    (stop : (Fin 97 → ℕ) × (Fin 97 → ℕ)) :
    ((descentNetworkFor number stop blindStart).scores zeroQuestion (answer zeroQuestion)).re <
      ((descentNetworkFor number stop blindStart).scores zeroQuestion 1).re := by
  obtain ⟨scale, positive, le, writes⟩ := firstOutput_blind first_large stop.1
  have cast : (73728 : ℝ) ≤ number.2 0 := by exact_mod_cast second_large
  have right : size (blindSecond 0).2.1 ^ 2 = 1 := (size_single_sq 0 1).trans (by simp)
  have out : size (blindSecond 0).2.2 ^ 2 = 4 := (size_single_sq 1 2).trans (by norm_num)
  have left := size_readThrough_second le positive.le
  have square : scale ^ 2 ≤ 1 := pow_le_one₀ positive.le le
  have other {unit : Fin 97} (unit_ne : unit ≠ 0) :
      blindSecond unit = (0, Pi.single 1 1, Pi.single 1 2) := ite_eq_right unit_ne
  obtain ⟨scale', positive', -, sums⟩ := exists_sum_blind (width := 96) (start := blindSecond)
    (number := number.2) (stop := stop.2) (isBlind_second (scale := scale))
    (fun unit unit_ne => by rw [other unit_ne]) (fun _ _ => gather_pullLeft_labels _ _)
    (fun unit unit_ne => by
      rw [other unit_ne, gather_zeroFeatures]
      have zero : pullLeft (contribution (zeroFeatures scale) (blindSecond 0)) (Pi.single 1 1)
          (Pi.single 1 2) = 0 := by
        funext pair
        simp [pullLeft, contribution, blindSecond, Pi.single_apply, apply_ite]
      rw [zero]
      funext channel
      simp)
    (by rw [right, out]; linarith) (by rw [out]; linarith) (by rw [right]; linarith)
  have score (candidate : ZMod 97) :
      (descentNetworkFor number stop blindStart).scores zeroQuestion candidate =
        ((scale' * (192 * scale) : ℝ) : ℂ) * if candidate = 1 then 1 else 0 := by
    have own := congrFun (congrFun (congrFun sums (0, 1)) 0) candidate
    rw [← writes] at own
    simp only [Finset.sum_apply] at own
    refine own.trans ?_
    have reads : ∑ channel, (blindSecond 0).1 channel * firstOutput (trainedOnData numeratorInput
        quotientLabels (descendFor number.1 stop.1 blindFirst)) (0, 1) channel = 96 * scale := by
      have h := congrFun (readThrough_zeroFeatures (scale := scale)) (0, 1)
      rw [writes]
      refine h.trans ?_
      simp [column, oddPair]
    simp only [Pi.smul_apply, smul_eq_mul, contribution]
    rw [reads]
    simp only [blindSecond, ite_true, Pi.single_apply]
    split_ifs <;> push_cast <;> ring
  rw [answer_zeroQuestion, score, score, ite_eq_right (by decide), ite_eq_left rfl, mul_zero,
    mul_one, Complex.zero_re, Complex.ofReal_re]
  positivity

/-- **The null set of starts that `two_bases_at_every_rate` leaves out is not empty.** The rates fit
`blindStart`, and no numbers of steps lead from it to the right answers. -/
theorem blindStart_never_right (first_large : ∀ j, 100000000 ≤ number.1 j)
    (second_large : ∀ unit, 100000000 ≤ number.2 unit) :
    RatesFit number blindStart ∧
      ∀ stop, ¬ (descentNetworkFor number stop blindStart).RightFirst := by
  refine ⟨(eventually_ratesFit first_large second_large).self_of_nhds, fun stop right => ?_⟩
  refine lt_asymm (blindStart_wrong ((by norm_num : 192 ≤ 100000000).trans (first_large 0))
    ((by norm_num : 73728 ≤ 100000000).trans (second_large 0)) stop) (right zeroQuestion 1 ?_)
  rw [answer_zeroQuestion]
  decide

/-- **Whatever numbers of steps are given, the starts near `blindStart` are not trained by then**,
though the rates fit them: the network gives a wrong answer. -/
theorem eventually_wrong (first_large : ∀ j, 100000000 ≤ number.1 j)
    (second_large : ∀ unit, 100000000 ≤ number.2 unit) (stop : (Fin 97 → ℕ) × (Fin 97 → ℕ)) :
    ∀ᶠ start in 𝓝 blindStart,
      RatesFit number start ∧ ¬ (descentNetworkFor number stop start).RightFirst := by
  have wrong := blindStart_wrong ((by norm_num : 192 ≤ 100000000).trans (first_large 0))
    ((by norm_num : 73728 ≤ 100000000).trans (second_large 0)) stop
  have score (candidate : ZMod 97) : Continuous fun start : ProductNetwork =>
      ((descentNetworkFor number stop start).scores zeroQuestion candidate).re :=
    Complex.continuous_re.comp
      ((continuous_scores zeroQuestion candidate).comp (continuous_descentNetworkFor number stop))
  filter_upwards [eventually_ratesFit first_large second_large,
    (score _).continuousAt.eventually_lt (score 1).continuousAt wrong] with start fits larger
  refine ⟨fits, fun right => lt_asymm larger (right zeroQuestion 1 ?_)⟩
  rw [answer_zeroQuestion]
  decide

/-- **No number of steps is enough for almost every start** that the rates fit. For almost every
start there is one, by `ae_right_from_some_step_on`. -/
theorem no_steps_for_almost_every_start (first_large : ∀ j, 100000000 ≤ number.1 j)
    (second_large : ∀ unit, 100000000 ≤ number.2 unit) (stop : (Fin 97 → ℕ) × (Fin 97 → ℕ)) :
    ¬ ∀ᵐ start ∂(volume : Measure FirstLayer).prod (volume : Measure SecondLayer),
      RatesFit number start → (descentNetworkFor number stop start).RightFirst := by
  intro all
  have dense := dense_units all
  obtain ⟨start, ⟨fits, wrong⟩, right⟩ :=
    mem_closure_iff_nhds.mp (dense blindStart) _ (eventually_wrong first_large second_large stop)
  exact wrong (right fits)

/-- **No number of steps that depends continuously on the start is enough for almost every start**
that the rates fit. It is enough to ask for this at `blindStart`. -/
theorem no_continuous_number_of_steps (first_large : ∀ j, 100000000 ≤ number.1 j)
    (second_large : ∀ unit, 100000000 ≤ number.2 unit) {enough : ProductNetwork → ℝ}
    (continuous : ContinuousAt enough blindStart) :
    ¬ ∀ᵐ start ∂(volume : Measure FirstLayer).prod (volume : Measure SecondLayer),
      RatesFit number start → ∀ step : ℕ, enough start ≤ step →
        (descentNetworkFor number (fun _ => step, fun _ => step) start).RightFirst := by
  intro all
  obtain ⟨step, large⟩ := exists_nat_gt (enough blindStart)
  obtain ⟨start, ⟨⟨fits, wrong⟩, less⟩, right⟩ :=
    mem_closure_iff_nhds.mp (dense_units all blindStart) _
      ((eventually_wrong first_large second_large (fun _ => step, fun _ => step)).and
        (continuous.eventually_lt_const large))
  exact wrong (right fits step less.le)

/-- A multiple of the squared sum of all sizes is no such number. -/
example := no_continuous_number_of_steps
  (number := (fun _ => 100000000, fun _ => 100000000)) (fun _ => le_rfl) (fun _ => le_rfl)
  (enough := fun start => 1000000 * (∑ j, totalSize (start.1 j) +
    ∑ unit, totalSize (start.2 unit)) ^ 2) (by
      unfold totalSize roleSize size
      simp only [Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
      fun_prop)

/-- All units at the rate `1 / 100000001`. -/
example := blindStart_never_right (number := (fun _ => 100000000, fun _ => 100000000))
  (fun _ => le_rfl) fun _ => le_rfl

/-- The same rates, and a thousand steps for each unit. -/
example := eventually_wrong (number := (fun _ => 100000000, fun _ => 100000000))
  (fun _ => le_rfl) (fun _ => le_rfl) (fun _ => 1000, fun _ => 1000)

example := blindStart_wrong (number := (fun _ => 100000000, fun _ => 100000000))
  (by norm_num) (by norm_num) (fun _ => 1000, fun _ => 1000)

example := no_steps_for_almost_every_start (number := (fun _ => 100000000, fun _ => 100000000))
  (fun _ => le_rfl) (fun _ => le_rfl) (fun _ => 1000, fun _ => 1000)

end Transformer.TwoBases.SelfFound
