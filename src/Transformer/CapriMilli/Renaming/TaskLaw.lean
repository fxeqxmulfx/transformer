module

public import Transformer.CapriMilli.Renaming.EvenDraws
public import Transformer.CapriMilli.Renaming.FirstStep
public import Transformer.Grokking.Protocol.AdamConvergence.RegionLaw

/-!
# Capri-Milli v3: the law of the weights after the first update

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `train_division`, with `initial` and `adamw`
of `experiments/capri_milli_v2/capri_milli_v2.cu`. The theorems are not in the source.

`taskLaw` is the law of the weights after the first update of the training on a task, from the
program's start and summed over the shuffles, as a function of the first rate. If the tasks
`a / b + c` and `m (a / b) + c` have different laws, then multiplying the rows by `m` changes the
law of the training on `a / b + c` (`exists_property_of_taskLaw_ne`), for the training on
`m (a / b) + c` is the renamed one (`Multiplied`). `FirstUpdate` shows that the laws differ.
-/

@[expose] public section

open Filter MeasureTheory Topology Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Renaming

open Grokking.FlatSpectrum.DivisionSum (Question answer)
open Grokking.Protocol.AdamConvergence (coordinateDecay initialLaw_pos_of_mem_nhds undecayedStart)
open Landscape.Neural (analyticAt_silu)
open Wide (programVariance_pos)

variable {shape : Shape} {position : Type*} [Fintype position]

/-- The start can be near every checkpoint with offsets `0` and gains `1`. -/
theorem programStart_pos_of_mem_nhds {point : Weights shape}
    (agrees : ∀ place, ¬ decays place → point place = undecayedStart shape place)
    {near : Set (Weights shape)} (inside : near ∈ 𝓝 point) : 0 < programStart shape near := by
  have units : 0 < shape.projectedWidth := by
    have width_pos : 0 < shape.width :=
      Nat.mul_pos shape.heads.pos (Nat.mul_pos two_pos shape.bands.pos)
    unfold Capri.Shape.projectedWidth
    cases shape.ffnWidth with
    | none => exact width_pos
    | some units => exact units.pos
  exact initialLaw_pos_of_mem_nhds decays (fun place _ => programVariance_pos units place) agrees
    inside

/-- The recipe with other rates. -/
def Recipe.withRates (recipe : Recipe position) (rates : ℕ → ℝ) : Recipe position :=
  { recipe with rates := rates }

/-- The gradient that the first update on a task sees, for a draw of the shuffles. -/
noncomputable def firstField (recipe : Recipe position) (target : Question → ZMod 97)
    (draw : Shuffle × PairShuffle) :
    Weights (divisionShape shape) → Weights (divisionShape shape) :=
  batchField recipe.activation
    (trainingBatches (questionLesson target) recipe.hiddenPairs recipe.places draw 1)

theorem continuous_firstField {recipe : Recipe position}
    (smooth : ∀ value, AnalyticAt ℝ recipe.activation value) (target : Question → ZMod 97)
    (draw : Shuffle × PairShuffle) :
    Continuous (firstField (shape := shape) recipe target draw) :=
  continuous_batchField smooth _

/-- The law of the weights after the first update on a task, summed over the draws. -/
noncomputable def taskLaw (shape : Shape) (recipe : Recipe position)
    (target : Question → ZMod 97) (rate : ℝ) : Measure (Weights (divisionShape shape)) :=
  firstUpdateLaw (programStart (divisionShape shape)) recipe.hyper.eps
    (coordinateDecay recipe.hyper.decay decays) (firstField recipe target) rate

/-- **The first update of the program in one formula**: the moments and their corrections cancel. -/
theorem trainedPath_one (recipe : Recipe position) (beta1_ne : recipe.hyper.beta1 ≠ 1)
    (beta2_ne : recipe.hyper.beta2 ≠ 1) (target : Question → ZMod 97)
    (draw : Shuffle × PairShuffle) (start : Weights (divisionShape shape)) :
    trainedPath recipe (questionLesson target) draw start 1 =
      firstUpdate (recipe.rates 1) recipe.hyper.eps (coordinateDecay recipe.hyper.decay decays)
        (firstField recipe target draw start) start :=
   scheduledAdamRun_one _ _ beta1_ne beta2_ne _ _ start

/-- Two trainings with different laws after a first update have an event with different chances. -/
theorem exists_evenChance_ne {index draws : Type*} [Fintype index] [Fintype draws] [Nonempty draws]
    {law : Measure (index → ℝ)} {eps rate : ℝ} (eps_pos : 0 < eps) {decay : index → ℝ}
    {first second path other : draws → (index → ℝ) → index → ℝ}
    (first_continuous : ∀ draw, Continuous (first draw))
    (second_continuous : ∀ draw, Continuous (second draw))
    (path_eq : ∀ draw start, path draw start = firstUpdate rate eps decay (first draw start) start)
    (other_eq : ∀ draw start,
      other draw start = firstUpdate rate eps decay (second draw start) start)
    (different : firstUpdateLaw law eps decay first rate ≠
      firstUpdateLaw law eps decay second rate) :
    ∃ weights : Set (index → ℝ), MeasurableSet weights ∧
      evenChance law (fun draw start => path draw start ∈ weights) ≠
        evenChance law fun draw start => other draw start ∈ weights := by
  by_contra kept
  push Not at kept
  refine different (Measure.ext fun weights measurable => ?_)
  have same := kept weights measurable
  simp only [evenChance, path_eq, other_eq, div_eq_mul_inv] at same
  rw [firstUpdateLaw_apply law eps_pos decay first_continuous rate measurable,
    firstUpdateLaw_apply law eps_pos decay second_continuous rate measurable]
  exact (ENNReal.mul_left_inj (ENNReal.inv_ne_zero.2 (ENNReal.natCast_ne_top _))
    (ENNReal.inv_ne_top.2 (Nat.cast_ne_zero.2 Fintype.card_ne_zero))).1 same

/-- When the laws of the two tasks differ, multiplying the names changes the law. -/
theorem exists_property_of_taskLaw_ne {recipe : Recipe position}
    (smooth : ∀ value, AnalyticAt ℝ recipe.activation value) (eps_pos : 0 < recipe.hyper.eps)
    (beta1_ne : recipe.hyper.beta1 ≠ 1) (beta2_ne : recipe.hyper.beta2 ≠ 1)
    {multiplier : (ZMod 97)ˣ} {rates : ℕ → ℝ} (different : taskLaw shape recipe answer (rates 1) ≠
      taskLaw shape recipe (multipliedAnswer multiplier) (rates 1)) :
    ∃ property : Weights (divisionShape shape) → Prop, MeasurableSet {weights | property weights} ∧
      trainedChance (recipe.withRates rates) (questionLesson answer) 1
          (fun weights => property (renamed (scaledNames multiplier) weights)) ≠
        trainedChance (recipe.withRates rates) (questionLesson answer) 1 property := by
  obtain ⟨weights, measurable, unequal⟩ := exists_evenChance_ne eps_pos
    (continuous_firstField smooth answer)
      (continuous_firstField smooth (multipliedAnswer multiplier))
      (trainedPath_one (recipe.withRates rates) beta1_ne beta2_ne answer)
        (trainedPath_one (recipe.withRates rates) beta1_ne beta2_ne (multipliedAnswer multiplier))
          different
  refine ⟨(· ∈ weights), measurable, fun same => unequal ?_⟩
  have law := trainedChance_multiplied (shape := shape) multiplier 1 (recipe.withRates rates) 1
    (· ∈ weights)
  rw [mul_one, multipliedAnswer_one] at law
  exact same.symm.trans law.symm

/-! The witnesses: the recipe of the ten seeds at the rate `0.01`, and the checkpoint `glancePoint`
is a place near which the program can start (`FirstUpdate`). -/

example (places : ℕ → Fin 2048 → ℕ) (draw : Shuffle × PairShuffle) (start : Weights trainedShape) :=
  trainedPath_one (shape := trainedShape) ((recordedRecipe places).withRates fun _ => 1 / 100)
    (by norm_num [Recipe.withRates, recordedRecipe, trainedHyper])
    (by norm_num [Recipe.withRates, recordedRecipe, trainedHyper]) answer draw start

example (places : ℕ → Fin 2048 → ℕ) (draw : Shuffle × PairShuffle) :=
  continuous_firstField (shape := trainedShape) (recipe := recordedRecipe places) analyticAt_silu
    answer draw

example := programStart_pos_of_mem_nhds (shape := trainedShape) (point := undecayedStart _)
  (fun _ _ => rfl) (Metric.ball_mem_nhds _ one_pos)

example (draw : Shuffle × PairShuffle) (question : Question) :=
  isHidden_moved (pairOf_scaled (-1)) 500 draw question

example := exists_evenChance_ne (law := Measure.dirac (0 : Fin 1 → ℝ)) (eps := 1) (rate := 2)
  one_pos (decay := 0) (first := fun (_ : Unit) _ _ => 0) (second := fun _ _ _ => 1)
  (fun _ => continuous_const) (fun _ => continuous_const) (fun _ _ => rfl) (fun _ _ => rfl)
  fun same => by
    have origin := congrArg (fun law : Measure (Fin 1 → ℝ) => law {0}) same
    rw [firstUpdateLaw_apply _ one_pos _ (fun _ => continuous_const) _ (measurableSet_singleton _),
      firstUpdateLaw_apply _ one_pos _ (fun _ => continuous_const) _
        (measurableSet_singleton _)] at origin
    simp [firstUpdate, firstStep, funext_iff] at origin

end Transformer.CapriMilli.Renaming
