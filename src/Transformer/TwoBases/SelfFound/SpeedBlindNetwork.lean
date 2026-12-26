module

public import Transformer.TwoBases.SelfFound.SpeedBlindNear

/-!
# No number of steps is enough for almost every start

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, here how many steps are needed, for the training of `Main`.

`ae_right_from_some_step_on` of `SpeedLateNetwork` finds for almost every start a number of steps
from which on every answer is right. Here the order of the two cannot be turned round.

* `blindStart_never_right`: from `blindStart` no training gives the right answers, at any rates and
  after any numbers of steps. At the question `0 / 1 + 0` all answers but `1` keep the score `0`, so
  the right answer `0` ties with `2`. The same holds when the functions of all units are scaled by
  any real numbers (`scaledBlindStart_never_right`).
* `exists_blind_start`: whatever the rates are, if they fit any start at all, they fit such a scaled
  start. So the null set that `two_bases_at_every_rate` leaves out is not empty. After any given
  numbers of steps the starts near this one still give a wrong answer.
* `no_steps_for_almost_every_start`: these starts are no null set. So no numbers of steps are enough
  for almost every start that the rates fit.
* `no_continuous_number_of_steps`: let all `194` units take the same number of steps. Then neither
  is a number enough that depends on the start, if it does so continuously wherever the rates fit,
  for example by a formula in the sizes of the units and in their differences.

The rates have such a formula, `RatesFit`. For the steps there is none. A count has to begin at an
event in the run, as in `right_after_enough_steps`, or to give up a share of the starts.

**What is not said.** How large that share is for a given number of steps. A number that grows
without bound near the blind starts is not excluded. Nor is it said that every start which waits
long lies near a blind one.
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

/-- **At the question `0 / 1 + 0` only the wrong answer `1` has a score**, at every choice of rates
and after every number of steps. At rates that fit the start this score is positive. -/
theorem scores_blind (scales : (Fin 97 → ℝ × ℝ × ℝ) × (Fin 97 → ℝ × ℝ × ℝ))
    (number stop : (Fin 97 → ℕ) × (Fin 97 → ℕ)) : ∃ score : ℝ,
      (RatesFit number (scaledBlindStart scales) →
        0 < (scales.1 0).1 * (scales.1 0).2.1 * (scales.1 0).2.2 →
          (scales.1 0).1 * (scales.1 0).2.1 * (scales.1 0).2.2 ≤ 1 →
            0 < (scales.2 0).1 * (scales.2 0).2.1 * (scales.2 0).2.2 → 0 < score) ∧
      ∀ candidate, (descentNetworkFor number stop (scaledBlindStart scales)).scores
        zeroQuestion candidate = (score : ℂ) * if candidate = 1 then 1 else 0 := by
  obtain ⟨scale, positive, writes⟩ := firstOutput_blind scales.1 number.1 stop.1
  set product := (scales.1 0).1 * (scales.1 0).2.1 * (scales.1 0).2.2
  have other {unit : Fin 97} (unit_ne : unit ≠ 0) :
      blindSecond unit = (0, Pi.single 1 1, Pi.single 1 2) := ite_eq_right unit_ne
  obtain ⟨scale', positive', sums⟩ := exists_sum_blind (width := 96)
    (isUnpulled_second (scale := scale * product))
    (fun unit unit_ne => by rw [other unit_ne]) (fun _ _ => gather_pullLeft_labels _ _)
    (fun unit unit_ne => by
      rw [other unit_ne, gather_zeroFeatures]
      have zero : pullLeft (contribution (zeroFeatures (scale * product)) (blindSecond 0))
          (Pi.single 1 1) (Pi.single 1 2) = 0 := by
        funext pair
        simp [pullLeft, contribution, blindSecond, Pi.single_apply, apply_ite]
      rw [zero]
      funext channel
      simp)
    scales.2 number.2 stop.2
  refine ⟨scale' * ((scales.2 0).1 * (scales.2 0).2.1 * (scales.2 0).2.2) *
    (192 * (scale * product)), fun fits first_pos first_le second_pos => ?_, fun candidate => ?_⟩
  · obtain ⟨scale_pos, scale_le⟩ := positive
      ((fits.first 0).isGentle zero_le_one (by norm_num) zero_le_one (by norm_num))
    have square : (scale * product) ^ 2 ≤ 1 :=
      pow_le_one₀ (by positivity)
        ((mul_le_mul scale_le first_le first_pos.le zero_le_one).trans_eq (one_mul 1))
    have := (positive' ((fits.second 0).isGentle (by norm_num) (by norm_num) (by positivity)
      (by linarith))).1
    positivity
  · have own := congrFun (congrFun (congrFun sums (0, 1)) 0) candidate
    rw [← writes] at own
    simp only [Finset.sum_apply] at own
    refine own.trans ?_
    have reads := congrFun (readThrough_zeroFeatures (scale := scale * product)) (0, 1)
    rw [← writes] at reads
    have value : contribution (firstOutput (trainedOnData numeratorInput quotientLabels
        (descendFor number.1 stop.1 fun j => faded (scales.1 j) (blindFirst j)))) (blindSecond 0)
          (0, 1) 0 candidate = 96 * column (scale * product) (0, 1) *
            (Pi.single 0 1 : ZMod 97 → ℂ) 0 * (Pi.single 1 2 : ZMod 97 → ℂ) candidate :=
      congrArg (· * _ * _) reads
    simp only [Pi.smul_apply, smul_eq_mul]
    rw [value]
    simp only [column, oddPair, ite_true, Pi.single_apply]
    split_ifs <;> push_cast <;> ring

/-- **From a blind start no training gives the right answers**, at any rates, after any numbers of
steps and however the functions of the units are scaled. -/
theorem scaledBlindStart_never_right (scales : (Fin 97 → ℝ × ℝ × ℝ) × (Fin 97 → ℝ × ℝ × ℝ))
    (number stop : (Fin 97 → ℕ) × (Fin 97 → ℕ)) :
    ¬ (descentNetworkFor number stop (scaledBlindStart scales)).RightFirst := by
  intro right
  obtain ⟨score, -, value⟩ := scores_blind scales number stop
  have less := right zeroQuestion 2 (by rw [answer_zeroQuestion]; decide)
  rw [answer_zeroQuestion, value, value, ite_eq_right (by decide), ite_eq_right (by decide)] at less
  exact lt_irrefl _ less

/-- **From `blindStart` no training gives the right answers**, at any rates and after any numbers of
steps. The start is written down with whole numbers. -/
theorem blindStart_never_right (number stop : (Fin 97 → ℕ) × (Fin 97 → ℕ)) :
    ¬ (descentNetworkFor number stop blindStart).RightFirst := by
  rw [blindStart_eq]
  exact scaledBlindStart_never_right _ number stop

variable {number : (Fin 97 → ℕ) × (Fin 97 → ℕ)} {fitted : ProductNetwork}

/-- **Rates that fit any start at all fit one that is never trained**: no numbers of steps lead from
it to the right answers. Whatever numbers of steps are given, the starts near it are not trained by
then either, though the rates fit them. -/
theorem exists_blind_start (fits : RatesFit number fitted) : ∃ blind, RatesFit number blind ∧
    (∀ stop, ¬ (descentNetworkFor number stop blind).RightFirst) ∧
      ∀ stop, ∀ᶠ start in 𝓝 blind,
        RatesFit number start ∧ ¬ (descentNetworkFor number stop start).RightFirst := by
  obtain ⟨scales, first_pos, first_le, second_pos, near⟩ := exists_blind_fits fits
  refine ⟨scaledBlindStart scales, near.self_of_nhds, scaledBlindStart_never_right scales number,
    fun stop => ?_⟩
  obtain ⟨score, positive, value⟩ := scores_blind scales number stop
  have wrong : ((descentNetworkFor number stop (scaledBlindStart scales)).scores zeroQuestion
      0).re < ((descentNetworkFor number stop (scaledBlindStart scales)).scores zeroQuestion
        1).re := by
    rw [value, value, ite_eq_right (by decide), ite_eq_left rfl, mul_zero, mul_one,
      Complex.zero_re, Complex.ofReal_re]
    exact positive near.self_of_nhds first_pos first_le second_pos
  have score (candidate : ZMod 97) : Continuous fun start : ProductNetwork =>
      ((descentNetworkFor number stop start).scores zeroQuestion candidate).re :=
    Complex.continuous_re.comp
      ((continuous_scores zeroQuestion candidate).comp (continuous_descentNetworkFor number stop))
  filter_upwards [near, (score 0).continuousAt.eventually_lt (score 1).continuousAt wrong]
    with start own larger
  refine ⟨own, fun right => lt_asymm larger ?_⟩
  have := right zeroQuestion 1 (by rw [answer_zeroQuestion]; decide)
  rwa [answer_zeroQuestion] at this

/-- **No numbers of steps are enough for almost every start** that the rates fit, unless the rates
fit no start at all. For almost every start there is one, by `ae_right_from_some_step_on`. -/
theorem no_steps_for_almost_every_start (fits : RatesFit number fitted)
    (stop : (Fin 97 → ℕ) × (Fin 97 → ℕ)) :
    ¬ ∀ᵐ start ∂(volume : Measure FirstLayer).prod (volume : Measure SecondLayer),
      RatesFit number start → (descentNetworkFor number stop start).RightFirst := by
  intro all
  obtain ⟨blind, -, -, near⟩ := exists_blind_start fits
  obtain ⟨start, ⟨own, wrong⟩, right⟩ :=
    mem_closure_iff_nhds.mp (dense_units all blind) _ (near stop)
  exact wrong (right own)

/-- **No number of steps that depends continuously on the start is enough for almost every start**
that the rates fit, when all `194` units take the same number of steps. Continuity is asked only
where the rates fit, so the differences of the sizes may stand in a denominator. -/
theorem no_continuous_number_of_steps (fits : RatesFit number fitted) {enough : ProductNetwork → ℝ}
    (continuous : ∀ start, RatesFit number start → ContinuousAt enough start) :
    ¬ ∀ᵐ start ∂(volume : Measure FirstLayer).prod (volume : Measure SecondLayer),
      RatesFit number start → ∀ step : ℕ, enough start ≤ step →
        (descentNetworkFor number (fun _ => step, fun _ => step) start).RightFirst := by
  intro all
  obtain ⟨blind, own, -, near⟩ := exists_blind_start fits
  obtain ⟨step, large⟩ := exists_nat_gt (enough blind)
  obtain ⟨start, ⟨⟨fits, wrong⟩, less⟩, right⟩ := mem_closure_iff_nhds.mp (dense_units all blind) _
    ((near (fun _ => step, fun _ => step)).and
      ((continuous blind own).eventually_lt_const large))
  exact wrong (right fits step less.le)

/-- All units at the rate `1 / 100000001`. -/
example := exists_blind_start ratesFit_oneRate

/-- The same rate, with a thousand steps for each unit. -/
example := no_steps_for_almost_every_start ratesFit_oneRate (fun _ => 1000, fun _ => 1000)

/-- The cube of the size of a unit over the difference of two of its sizes is no such number. -/
example := no_continuous_number_of_steps ratesFit_oneRate
  (enough := fun start => 1000000 * (totalSize (start.1 0) + 5) ^ 3 /
    |roleSize (start.1 0) 0 - roleSize (start.1 0) 1|) fun start fits => by
      have own : Continuous fun start : ProductNetwork => start.1 0 :=
        (continuous_apply 0).comp continuous_fst
      have role (role : Fin 3) := (continuous_roleSize role).comp own
      refine ContinuousAt.div (Continuous.continuousAt ?_)
        ((role 0).sub (role 1)).abs.continuousAt fun zero => ?_
      · exact continuous_const.mul (((continuous_finsetSum _ fun some _ => role some).add
          continuous_const).pow 3)
      · have apart := (fits.first 0).apart 0 1 (by decide)
        rw [zero, mul_zero, one_mul] at apart
        have := totalSize_nonneg (start.1 0)
        exact absurd apart (not_lt.mpr (by positivity))

end Transformer.TwoBases.SelfFound
