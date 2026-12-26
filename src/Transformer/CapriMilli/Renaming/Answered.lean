module

public import Transformer.CapriMilli.Renaming.Multiplied
public import Transformer.CapriMilli.V3.ExistsTrained

/-!
# Capri-Milli v3: a network answers one of the tasks `m (a / b) + c` at most

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `train_division`, for the network and its
training. The theorems are not in the source.

The checkpoints that answer all triples of a task right are an open set (`isOpen_allRight`), and no
checkpoint answers two of the `96` tasks `m (a / b) + c` (`eq_of_allRight`). The weights after an
update are a continuous function of the start, so the chances that they answer the tasks sum to at
most `1` (`sum_trainedChance_le_one`).

The event can happen: at the recorded shape some weights answer `a / b + c` right
(`exists_allRight`, by hand from `V3.ExistsTrained`, for the bounded SiLU).

`answeredWaves` gives a network that answers `m (a / b) + c` the wave `1 / m`, and none to any other
network. It moves with the names (`mem_answeredWaves_scaled`). It is no clock and says nothing about
one: its "wave" is a label for the task that the network answers. `Uneven` uses it.
-/

@[expose] public section

open MeasureTheory Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Renaming

open Capri (Token)
open Grokking.FlatSpectrum.DivisionSum (Question answer fact97)
open Landscape.Neural (analyticAt_parameter analyticAt_silu silu)
open TwoBases (quotientOf)

variable {shape : Shape} {position : Type*} [Fintype position]

/-- The checkpoints that answer all triples of a task right are an open set. -/
theorem isOpen_allRight {activation : ℝ → ℝ} (smooth : ∀ value, AnalyticAt ℝ activation value)
    (target : Question → ZMod 97) :
    IsOpen {weights : Weights (divisionShape shape) | AllRight activation target weights} := by
  have logit (question : Question) (token : Token (divisionShape shape).toShape) :
      Continuous fun weights : Weights (divisionShape shape) =>
        lessonLogits activation weights (questionLesson target question) token :=
    (continuous_iff_continuousAt.2 fun
      point : EuclideanSpace ℝ (Coordinate (divisionShape shape)) => (analyticAt_logitsWith smooth
        (analyticAt_parameter · point) (questionTokens question) (Fin.last 2)
          token).continuousAt).comp (PiLp.continuous_toLp 2 _)
  simp only [AllRight, RightOn, Set.ofPred_forall]
  exact isOpen_iInter_of_finite fun question => isOpen_iInter_of_finite fun token =>
    isOpen_iInter_of_finite fun _ => isOpen_lt (logit question token) (logit question _)

attribute [local instance] fact97 in
/-- **A network answers at most one of the tasks `m (a / b) + c` right.** -/
theorem eq_of_allRight {activation : ℝ → ℝ} {first second : (ZMod 97)ˣ}
    {weights : Weights (divisionShape shape)}
    (one : AllRight activation (multipliedAnswer first) weights)
    (other : AllRight activation (multipliedAnswer second) weights) : first = second := by
  by_contra different
  have value (factor : (ZMod 97)ˣ) : multipliedAnswer factor ((1, 1), 0) = factor := by
    simp only [multipliedAnswer, quotientOf, Units.val_one, div_one, mul_one, add_zero]
  have tokens : (residueToken (multipliedAnswer first ((1, 1), 0)) :
      Token (divisionShape shape).toShape) ≠
        residueToken (multipliedAnswer second ((1, 1), 0)) := by
    rw [value, value]
    exact residueToken_injective.ne fun same => different (Units.ext same)
  exact lt_asymm (one ((1, 1), 0) _ tokens.symm) (other ((1, 1), 0) _ tokens)

/-- **Some weights at the recorded shape answer every triple of `a / b + c` right.** They are
written by hand and not from a run. -/
theorem exists_allRight {activationBound : ℝ} (bound_pos : 0 < activationBound) :
    ∃ weights : Weights trainedShape,
      AllRight (shape := trainedShape) (boundedSilu activationBound) answer weights := by
  obtain ⟨weights, _, _, right⟩ :=
    exists_trained_weights_margin bound_pos (margin := 0) (by norm_num)
  exact ⟨weights, fun question token wrong =>
    (add_zero _).symm.trans_lt (right question token wrong)⟩

/-- Of events that exclude each other the chances sum to at most `1`. -/
theorem sum_trainedChance_le_one {index : Type*} [Fintype index] {recipe : Recipe position}
    (smooth : ∀ value, AnalyticAt ℝ recipe.activation value) (eps_pos : 0 < recipe.hyper.eps)
    {length : ℕ} (lesson : Question → Lesson shape length) (step : ℕ)
    {property : index → Weights shape → Prop}
    (measurable : ∀ one, MeasurableSet {weights | property one weights})
    (exclusive : ∀ one other weights, property one weights → property other weights →
      one = other) :
    ∑ one, trainedChance recipe lesson step (property one) ≤ 1 := by
  have each (draw : Shuffle × PairShuffle) : ∑ one, programStart shape
      {start | property one (trainedPath recipe lesson draw start step)} ≤ 1 := by
    have path : Measurable fun start => trainedPath recipe lesson draw start step :=
      (continuous_weightPath smooth recipe.rates eps_pos _ step).measurable
    exact (measure_biUnion_finset (f := fun one =>
      {start | property one (trainedPath recipe lesson draw start step)})
        (fun one _ other _ different => Set.disjoint_left.2 fun start first second => different
          (exclusive _ _ _ first second)) fun one _ => path (measurable one)).symm.trans_le
            (measure_univ (μ := programStart shape) ▸ measure_mono (Set.subset_univ _))
  unfold trainedChance evenChance
  simp only [div_eq_mul_inv]
  rw [← Finset.sum_mul, Finset.sum_comm, ← div_eq_mul_inv]
  refine ENNReal.div_le_of_le_mul ?_
  rw [one_mul]
  refine (Finset.sum_le_card_nsmul Finset.univ _ 1 fun draw _ => each draw).trans_eq ?_
  rw [nsmul_eq_mul, mul_one, Finset.card_univ]

/-- The waves `k = 1 / m` for the task `m (a / b) + c` that the network answers right, if there is
one. -/
def answeredWaves (activation : ℝ → ℝ) (weights : Weights (divisionShape shape)) :
    Set (ZMod 97) :=
  {frequency | ∃ factor : (ZMod 97)ˣ, factor * frequency = 1 ∧
    AllRight activation (multipliedAnswer factor) weights}

/-- The checkpoints that this rule gives a wave are a measurable set. -/
theorem measurableSet_answeredWaves {activation : ℝ → ℝ}
    (smooth : ∀ value, AnalyticAt ℝ activation value) (frequency : ZMod 97) :
    MeasurableSet {weights : Weights (divisionShape shape) |
      frequency ∈ answeredWaves activation weights} := by
  have parts : {weights : Weights (divisionShape shape) | frequency ∈ answeredWaves activation
      weights} = ⋃ factor : (ZMod 97)ˣ, {weights | factor * frequency = 1} ∩
        {weights | AllRight activation (multipliedAnswer factor) weights} := by
    ext weights
    simp [answeredWaves]
  rw [parts]
  exact .iUnion fun factor => (MeasurableSet.const _).inter
    (isOpen_allRight smooth (multipliedAnswer factor)).measurableSet

/-- This rule moves with the names. -/
theorem mem_answeredWaves_scaled (activation : ℝ → ℝ) (multiplier : (ZMod 97)ˣ)
    (weights : Weights (divisionShape shape)) (frequency : ZMod 97) :
    frequency ∈ answeredWaves activation (renamed (scaledNames multiplier) weights) ↔
      multiplier * frequency ∈ answeredWaves activation weights := by
  unfold answeredWaves
  rw [Set.mem_ofPred_eq, ← (Equiv.mulLeft multiplier).exists_congr_right]
  refine exists_congr fun factor => and_congr ?_ (allRight_scaled multiplier factor activation _)
  rw [Equiv.coe_mulLeft, Units.val_mul, mul_right_comm, mul_comm, ← mul_assoc, mul_comm _ frequency,
    ← mul_assoc]

theorem mem_answeredWaves (activation : ℝ → ℝ) (weights : Weights (divisionShape shape))
    (frequency : (ZMod 97)ˣ) : (frequency : ZMod 97) ∈ answeredWaves activation weights ↔
      AllRight activation (multipliedAnswer frequency⁻¹) weights := by
  constructor
  · rintro ⟨factor, one, right⟩
    rwa [← eq_inv_of_mul_eq_one_left (Units.ext one)]
  · exact fun right => ⟨frequency⁻¹, frequency.inv_mul, right⟩

/-! The witnesses: the weights of `exists_allRight`, which answer no other task, and the chances of
the `96` tasks after the last update of the recorded recipe. -/

example : ∃ weights : Weights trainedShape, ∀ factor : (ZMod 97)ˣ,
    AllRight (shape := trainedShape) (boundedSilu 6) (multipliedAnswer factor) weights →
      factor = 1 :=
  let ⟨weights, right⟩ := exists_allRight (activationBound := 6) (by norm_num)
  ⟨weights, fun _ other => eq_of_allRight other (multipliedAnswer_one ▸ right)⟩

example (places : ℕ → Fin 2048 → ℕ) := sum_trainedChance_le_one (shape := trainedShape)
  (recipe := recordedRecipe places) analyticAt_silu (by norm_num [recordedRecipe, trainedHyper])
  (questionLesson (shape := trainedShape) answer) 441047
  (property := fun (factor : (ZMod 97)ˣ) weights =>
    AllRight (shape := trainedShape) silu (multipliedAnswer factor) weights)
  (fun factor => (isOpen_allRight (shape := trainedShape) analyticAt_silu
    (multipliedAnswer factor)).measurableSet)
  fun _ _ _ => eq_of_allRight

example (frequency : ZMod 97) := measurableSet_answeredWaves (shape := trainedShape) analyticAt_silu
  frequency

end Transformer.CapriMilli.Renaming
