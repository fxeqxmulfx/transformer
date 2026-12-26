module

public import Transformer.TwoBases.SelfFound.Main
public import Transformer.TwoBases.SelfFound.SpeedLeft

/-!
# How many steps give the right answer the largest score at all `903264` questions

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, here how many steps are needed, for the training of `Main`.

No numbers of steps are enough for almost every start that the rates fit
(`no_steps_for_almost_every_start` of `SpeedBlindNetwork`): there are starts near which a run waits
for as long as one likes. But the run itself shows when the wait of a unit is over. Compare half the
squared error of the layer with what it was before this unit was added, that is with the weights of
the unit at zero. Call it the crossing of the unit when the error is a fixed amount below that.
`right_after_enough_steps` says how many steps are enough from then on. Let `total` bound the sum of
the three squared sizes of every unit at its start, and `W` stand for `total + 5`. Let every rate
`1 / (number + 1)` be small against its unit: `number + 1` is at least `64 * (own + 5) ^ 2`, and
`96` times as much in the second layer, where `own` is the sum for this unit. Let every unit of the
first layer take

`600 * W ^ 2 * (number + 1)` steps

or more after half the squared error of its layer is `38.4` below that without the unit, and every
unit of the second layer

`600 * W ^ 2 * (number + 1) / 96` steps

or more after half the squared error of its layer is `3724.8` below that without the unit. One
factor `W` may be replaced by `own + 5`. Then the right answer has the strictly largest score at
every one of the `903264` questions. When what the unit reads is exact, it can lower half the
squared error by at most `48` in the first layer and by `4656` in the second, so the crossing is at
four fifths of the way.

**What is said.** The numbers of steps are lower bounds: every longer training does as well, unit by
unit, as long as the units after it cross in the training as it then runs. The condition is about
numbers that anybody who trains the network can read off: the starts, the rates and the errors. It
names no wave, and it asks nothing about the differences of the sizes.

**What is not said.** The amounts are not to be measured from the error at the first step of the
unit. A unit may start far above the error without it, fall by more than `38.4` and have won nothing
(`blindFirst_falls` of `SpeedBlindSecond`). Nor is it said when a unit crosses. That almost every
run does, at rates that fit the start, is `ae_enough_steps` of `SpeedLateNetwork`.

**How large the count is.** When every unit has the squared sizes `1`, `2` and `3` and the largest
rate that `RatesFit` allows, `W` is `11` and the count is `600 * 11 ^ 2 * 7744`, that is
`562214400` steps for every unit after its crossing, in both layers. So the theorem says that a
bound exists that can be written down. It is no estimate for a real run. The number `600` pays for
the worst case, in which every unit multiplies the errors of all units before it.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset MeasureTheory
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

/-- **Every unit of both layers has had enough steps**, by the run itself: `crossing` is a step at
which the error of the layer is far enough below the error without the unit. -/
structure EnoughForBoth (total : ℝ) (number crossing stop : (Fin 97 → ℕ) × (Fin 97 → ℕ))
    (start : ProductNetwork) : Prop where
  /-- In the first layer, on the questions with `c = 0`. -/
  first : EnoughSteps 1 96 total numeratorInput quotientLabels number.1 crossing.1 stop.1 start.1
  /-- In the second, on all questions, with the outputs of the first layer as it then is. -/
  second : EnoughSteps 96 97 total (firstOutput (descentNetworkFor number stop start).1) allLabels
    number.2 crossing.2 stop.2 start.2

lemma layerNumbers_first : LayerNumbers ((1 : ℕ) : ℝ) 96 :=
  ⟨by norm_num, by norm_num, by norm_num, by norm_num⟩

lemma layerNumbers_second : LayerNumbers ((96 : ℕ) : ℝ) 97 :=
  ⟨by norm_num, by norm_num, by norm_num, by norm_num⟩

/-- What a layer leaves is the labels less what its units add. -/
lemma leftOnData_last {A B C D : Type*} [Fintype A] {width : ℕ} (features : D → A → ℂ)
    (labels : D → B → C → ℂ)
    (find : Fin width → (D → A → ℂ) → (D → B → C → ℂ) → ProductUnit A B C) :
    leftOnData features labels find (Fin.last width) =
      labels - ∑ j, contribution features (trainedOnData features labels find j) := by
  rw [leftOnData_eq]
  simp only [Fin.castSucc_lt_last, filter_true]

/-- **What the first layer writes is as far from the quotients as what it leaves of its labels.** -/
lemma featureSize_firstOutput (find : Fin 97 → (ZMod 97 → ZMod 97 → ℂ) →
      (ZMod 97 → (ZMod 97)ˣ → ZMod 97 → ℂ) → ProductUnit (ZMod 97) (ZMod 97)ˣ (ZMod 97)) :
    featureSize (firstOutput (trainedOnData numeratorInput quotientLabels find) - exactOutput) =
      ‖tensorOf (leftOnData numeratorInput quotientLabels find (Fin.last 97))‖ := by
  have entry (pair : Pair) (channel : ZMod 97) :
      ‖(firstOutput (trainedOnData numeratorInput quotientLabels find) - exactOutput) pair
          channel‖ =
        ‖leftOnData numeratorInput quotientLabels find (Fin.last 97) pair.1 pair.2 channel‖ := by
    rw [← norm_neg]
    refine congrArg norm ?_
    simp only [leftOnData_last, Pi.sub_apply, Finset.sum_apply, firstOutput, exactOutput,
      quotientLabels, answer, add_zero, contribution, numeratorInput, mul_ite, mul_one, mul_zero,
      sum_ite_eq', mem_univ, ite_true]
    ring
  rw [featureSize, ← Real.sqrt_sq (norm_nonneg (tensorOf _)), norm_tensorOf_sq]
  simp only [entry, Fintype.sum_prod_type]

/-- **After enough steps the right answer has the largest score at all `903264` questions.** The
steps of a unit are counted from its crossing, where the error of its layer is `38.4` or `3724.8`
below the error without this unit. -/
theorem right_after_enough_steps {total : ℝ} {number crossing stop : (Fin 97 → ℕ) × (Fin 97 → ℕ)}
    {start : ProductNetwork} (enough : EnoughForBoth total number crossing stop start) :
    (descentNetworkFor number stop start).RightFirst := by
  have total_nonneg : 0 ≤ total := (totalSize_nonneg _).trans (enough.first.start_le 0)
  obtain ⟨large, below⟩ := growth_facts total_nonneg
  obtain ⟨-, positive, -⟩ := reach_facts total_nonneg
  have first := enough.first
  have second := enough.second
  set network := descentNetworkFor number stop start with network_eq
  set growth := growthOf (reachOf total 5) with growth_eq
  set cube := reachOf total 5 ^ 3 with cube_eq
  have growth_pos : 0 < growth := by linarith
  have cube_pos : 0 < cube := by positivity
  have own : growth = 6 * cube := rfl
  have power (few : ℕ) (le : few ≤ 196) : growth ^ few * (1 / growth ^ 196) ≤ 1 := by
    rw [mul_one_div]
    exact div_le_one_of_le₀ (pow_le_pow_right₀ (by linarith) le) (by positivity)
  set rest := 1 / growth ^ 196 with rest_eq
  have rest_pos : 0 < rest := by positivity
  have begin_first : beginOf 0 (reachOf total 5) = rest := by
    rw [beginOf, zero_mul, zero_add]
  rw [quotientLabels_eq, ← Nat.cast_one] at first
  have left_first := norm_leftOnData_le (gap := 0) first isParts_quotient isOrthogonal_denominator
    isOrthogonal_numeratorInput layerNumbers_first total_nonneg sum_trace_quotientPart le_rfl
    (by rw [sub_self]; simp [featureSize]) (by
      rw [begin_first]
      calc growth ^ 97 * rest * cube ≤ growth ^ 97 * rest * growth :=
            mul_le_mul_of_nonneg_left below (by positivity)
        _ = growth ^ 98 * rest := by ring
        _ ≤ 1 := power 98 (by norm_num))
  rw [begin_first, ← quotientLabels_eq, ← featureSize_firstOutput] at left_first
  set gap := growth ^ 97 * rest with gap_eq
  have gap_nonneg : 0 ≤ gap := by positivity
  have begin_second : beginOf gap (reachOf total 5) ≤ growth ^ 98 * rest := by
    have one : (1 : ℝ) ≤ growth ^ 97 := one_le_pow₀ (by linarith)
    have two : gap * cube = growth ^ 98 * rest / 6 := by
      rw [gap_eq, own]
      ring
    have three : rest ≤ growth ^ 98 * rest / 186 := by
      have : (186 : ℝ) ≤ growth ^ 98 := by
        rw [pow_succ]
        nlinarith
      rw [le_div_iff₀ (by norm_num), mul_comm]
      exact mul_le_mul_of_nonneg_right this rest_pos.le
    have four : beginOf gap (reachOf total 5) = gap * cube + rest := rfl
    rw [four, two]
    have : 0 ≤ growth ^ 98 * rest := by positivity
    linarith
  rw [allLabels_eq] at second
  have left_second := norm_leftOnData_le (gap := gap) (mass := 97) second isParts_sum
    (by simpa only [ZMod.card, Nat.cast_ofNat] using isOrthogonal_character (G := ZMod 97))
    isOrthogonal_exactOutput layerNumbers_second total_nonneg sum_trace_sumPart gap_nonneg
    left_first (by
      calc growth ^ 97 * beginOf gap (reachOf total 5) * cube
          ≤ growth ^ 97 * (growth ^ 98 * rest) * growth := by gcongr
        _ = growth ^ 196 * rest := by ring
        _ ≤ 1 := power 196 le_rfl)
  rw [← allLabels_eq] at left_second
  have tiny : ‖tensorOf (leftOnData (firstOutput network.1) allLabels
      (descendFor number.2 stop.2 start.2) (Fin.last 97))‖ ≤ 1 / 186 := by
    refine left_second.trans ?_
    calc growth ^ 97 * beginOf gap (reachOf total 5) ≤ growth ^ 97 * (growth ^ 98 * rest) := by
          gcongr
      _ = 1 / growth := by
        rw [rest_eq]
        field_simp
      _ ≤ 1 / 186 := one_div_le_one_div_of_le (by norm_num) large
  have near (question : Question) (candidate : ZMod 97) :
      ‖allLabels question.1 question.2 candidate - network.scores question candidate‖ ≤
        1 / 186 := by
    refine le_trans (le_of_eq ?_) ((PiLp.norm_apply_le (tensorOf (leftOnData
      (firstOutput network.1) allLabels (descendFor number.2 stop.2 start.2) (Fin.last 97)))
        (question.1, question.2, candidate)).trans tiny)
    refine congrArg norm ?_
    simp only [leftOnData_last, tensorOf, Pi.sub_apply, Finset.sum_apply]
    rfl
  intro question candidate wrong
  have one := (abs_le.mp ((Complex.abs_re_le_norm _).trans (near question candidate))).1
  have two := (abs_le.mp ((Complex.abs_re_le_norm _).trans (near question (answer question)))).2
  simp only [allLabels, Complex.sub_re, ite_true] at one two
  rw [ite_eq_right wrong, Complex.zero_re] at one
  rw [Complex.one_re] at two
  linarith

end Transformer.TwoBases.SelfFound
