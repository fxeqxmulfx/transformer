module

public import Transformer.CapriMilli.Renaming.EntireRate
public import Transformer.CapriMilli.Renaming.Field
public import Transformer.CapriMilli.Renaming.FullBatch
public import Transformer.CapriMilli.Renaming.SmallRate
public import Transformer.CapriMilli.Renaming.TaskLaw

/-!
# Capri-Milli v3: the first update breaks the symmetry of the multiplied names

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `train_division`, with `initial` and `adamw`
of `experiments/capri_milli_v2/capri_milli_v2.cu`; `experiments/capri_milli_mixed/src/data.rs` for
the halves, the hidden pairs and the batches; the page `clock-waves` for the question (`Tasks` has
the quotation). The theorems are not in the source.

The start has one law under all names (`trainedChance_zero_renamed`). After one update of the
training on `a / b + c` that is over: for every `m ≠ 1` the law of the weights changes when the rows
are multiplied by `m` (`first_update_moves_law`). This is proved for every recipe, with hidden pairs
or without, with any number of windows in a batch at any places of the seen half, and for every
first rate but some exceptional ones, of which a bounded interval has finitely many. For all other
first rates the sentence "the law of the whole run is the same after the map" is false.

The proof. If the law were kept, the first updates on `a / b + c` and on `m (a / b) + c` would have
one law (`Multiplied`). If that were so at rates as small as one likes, the slopes of a gain of the
two tasks, summed over the shuffles, would agree at every checkpoint with offsets `0` and gains `1`
(`SmallRate`). These sums are the slopes on the full table (`EvenDraws`), and at the checkpoint
`glancePoint` they differ (`Field`). So the laws differ at some rate, and then at all rates but
isolated ones (`EntireRate`).

What is not proved: that the first rate of the recorded runs is no exception; how large the change
of the law is; anything about a later update; and whether the leading waves of the clock are as
likely as each other.
-/

@[expose] public section

open Filter MeasureTheory Topology Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Renaming

open Capri (Layer)
open Grokking.FlatSpectrum.DivisionSum (Question answer)
open Grokking.Protocol.AdamConvergence (undecayedStart)
open Landscape.Neural (analyticAt_silu silu)
open Wide (ae_agrees programVariance)

variable {shape : Shape} {position : Type*} [Fintype position]

/-- **At small rates the first updates on `a / b + c` and `m (a / b) + c` have different laws.** -/
theorem eventually_taskLaw_ne [Nonempty position] (recipe : Recipe position)
    (smooth : ∀ value, AnalyticAt ℝ recipe.activation value) (eps_pos : 0 < recipe.hyper.eps)
    {multiplier : (ZMod 97)ˣ} (moved : multiplier ≠ 1) :
    ∀ᶠ rate in 𝓝[>] 0, taskLaw shape recipe answer rate ≠
      taskLaw shape recipe (multipliedAnswer multiplier) rate := by
  by_contra often
  have same := (not_eventually.1 often).mono fun rate equal => not_not.1 equal
  let block : Layer (divisionShape shape).toShape := ⟨0, shape.layers.pos⟩
  have fixed : ∀ᵐ start ∂programStart (divisionShape shape),
      start (.gain block (firstHead _)) = 1 :=
    (ae_agrees decays (programVariance _) (undecayedStart _)).mono fun start agrees =>
      agrees (.gain block (firstHead _)) Bool.false_ne_true
  have possible : ∀ near ∈ 𝓝 (glancePoint shape), 0 < programStart (divisionShape shape) near :=
    fun near inside => programStart_pos_of_mem_nhds glancePoint_agrees inside
  have sums := sum_slope_eq_of_frequently eps_pos (continuous_firstField smooth answer)
    (continuous_firstField smooth (multipliedAnswer multiplier))
      (place := .gain block (firstHead _)) rfl fixed same possible
  have read (target : Question → ZMod 97) (draw : Shuffle × PairShuffle) :
      firstField recipe target draw (glancePoint shape) (.gain block (firstHead _)) =
        gradient (batchLoss recipe.activation (trainingBatches (questionLesson target)
          recipe.hiddenPairs recipe.places draw 1)) (WithLp.toLp 2 (glancePoint shape))
            (.gain block (firstHead _)) := one_mul _
  simp only [read, sum_draws_gradient smooth] at sums
  exact (gradient_fullTable_gain_lt smooth moved block).ne'
    (mul_left_cancel₀ (Nat.cast_ne_zero.2 card_draws_pos.ne') sums)

/-- **The first update breaks the symmetry of the multiplied names.** Take any recipe with an
analytic activation, `ε > 0`, `β ≠ 1` and at least one window in a batch. There is a set of
exceptional first rates, finite in every bounded interval, so that for every other first rate and
every `m ≠ 1` some property of the weights after the first update on `a / b + c` gets another chance
when the rows of the table are multiplied by `m`. The rate `0` is an exception, for it moves
nothing. The theorem does not say which others there are, nor how much the chance changes. -/
theorem first_update_moves_law [Nonempty position] (recipe : Recipe position)
    (smooth : ∀ value, AnalyticAt ℝ recipe.activation value) (eps_pos : 0 < recipe.hyper.eps)
    (beta1_ne : recipe.hyper.beta1 ≠ 1) (beta2_ne : recipe.hyper.beta2 ≠ 1) :
    ∃ exceptions : Set ℝ, (∀ size, (exceptions ∩ Set.Icc (-size) size).Finite) ∧
      ∀ rates : ℕ → ℝ, rates 1 ∉ exceptions → ∀ multiplier : (ZMod 97)ˣ, multiplier ≠ 1 →
        ∃ property : Weights (divisionShape shape) → Prop,
          MeasurableSet {weights | property weights} ∧
          trainedChance (recipe.withRates rates) (questionLesson answer) 1
              (fun weights => property (renamed (scaledNames multiplier) weights)) ≠
            trainedChance (recipe.withRates rates) (questionLesson answer) 1 property := by
  refine ⟨{rate | ∃ multiplier : (ZMod 97)ˣ, multiplier ≠ 1 ∧ taskLaw shape recipe answer rate =
    taskLaw shape recipe (multipliedAnswer multiplier) rate}, fun size => ?_,
      fun rates free multiplier moved => exists_property_of_taskLaw_ne smooth eps_pos beta1_ne
        beta2_ne fun same => free ⟨multiplier, moved, same⟩⟩
  by_contra infinite
  obtain ⟨rate, _, near⟩ := Set.Infinite.exists_accPt_of_subset_isCompact infinite isCompact_Icc
    Set.inter_subset_right
  have apart : ∀ᶠ close in 𝓝[≠] rate, ∀ multiplier : (ZMod 97)ˣ, multiplier ≠ 1 →
      taskLaw shape recipe answer close ≠
        taskLaw shape recipe (multipliedAnswer multiplier) close := by
    refine eventually_all.2 fun multiplier => eventually_imp_distrib_left.2 fun moved => ?_
    obtain ⟨other, different⟩ := (eventually_taskLaw_ne (shape := shape) recipe smooth eps_pos
      moved).exists
    exact eventually_firstUpdateLaw_ne (law := programStart (divisionShape shape)) eps_pos
      (integrable_exp_initialLaw _ _ _) (continuous_firstField smooth answer)
        (continuous_firstField smooth (multipliedAnswer multiplier)) different rate
  obtain ⟨close, inside, free⟩ :=
    ((accPt_iff_frequently_nhdsNE.1 near).and_eventually apart).exists
  obtain ⟨multiplier, moved, same⟩ := inside.1
  exact free multiplier moved same

/-- **For every small enough first rate the law changes.** It is not said how small. -/
theorem first_update_moves_law_of_small [Nonempty position] (recipe : Recipe position)
    (smooth : ∀ value, AnalyticAt ℝ recipe.activation value) (eps_pos : 0 < recipe.hyper.eps)
    (beta1_ne : recipe.hyper.beta1 ≠ 1) (beta2_ne : recipe.hyper.beta2 ≠ 1) :
    ∃ largest > 0, ∀ rates : ℕ → ℝ, 0 < rates 1 → rates 1 < largest →
      ∀ multiplier : (ZMod 97)ˣ, multiplier ≠ 1 →
        ∃ property : Weights (divisionShape shape) → Prop,
          MeasurableSet {weights | property weights} ∧
          trainedChance (recipe.withRates rates) (questionLesson answer) 1
              (fun weights => property (renamed (scaledNames multiplier) weights)) ≠
            trainedChance (recipe.withRates rates) (questionLesson answer) 1 property := by
  have apart : ∀ᶠ rate in 𝓝[>] 0, ∀ multiplier : (ZMod 97)ˣ, multiplier ≠ 1 →
      taskLaw shape recipe answer rate ≠
        taskLaw shape recipe (multipliedAnswer multiplier) rate :=
    eventually_all.2 fun multiplier => eventually_imp_distrib_left.2
      (eventually_taskLaw_ne (shape := shape) recipe smooth eps_pos)
  obtain ⟨largest, positive, inside⟩ := mem_nhdsGT_iff_exists_Ioo_subset.1 apart
  exact ⟨largest, positive, fun rates above below multiplier moved => exists_property_of_taskLaw_ne
    smooth eps_pos beta1_ne beta2_ne (inside ⟨above, below⟩ multiplier moved)⟩

/-! The witnesses: the recipe of the ten seeds, with `2048` windows at any places and `500` hidden
pairs, and the full batch on a random half without hidden pairs. -/

example (places : ℕ → Fin 2048 → ℕ) := eventually_taskLaw_ne (shape := trainedShape)
  (recordedRecipe places) analyticAt_silu (by norm_num [recordedRecipe, trainedHyper])
  (multiplier := -1) (by decide)

example (places : ℕ → Fin 2048 → ℕ) :=
  (eventually_taskLaw_ne (shape := trainedShape) (recordedRecipe places) analyticAt_silu
    (by norm_num [recordedRecipe, trainedHyper]) (multiplier := -1) (by decide)).exists.imp
    fun rate different => exists_property_of_taskLaw_ne (rates := fun _ => rate) analyticAt_silu
      (by norm_num [recordedRecipe, trainedHyper]) (by norm_num [recordedRecipe, trainedHyper])
      (by norm_num [recordedRecipe, trainedHyper]) different

example (places : ℕ → Fin 2048 → ℕ) := first_update_moves_law (shape := trainedShape)
  (recordedRecipe places) analyticAt_silu (by norm_num [recordedRecipe, trainedHyper])
  (by norm_num [recordedRecipe, trainedHyper]) (by norm_num [recordedRecipe, trainedHyper])

example (places : ℕ → Fin 2048 → ℕ) := first_update_moves_law_of_small (shape := trainedShape)
  (recordedRecipe places) analyticAt_silu (by norm_num [recordedRecipe, trainedHyper])
  (by norm_num [recordedRecipe, trainedHyper]) (by norm_num [recordedRecipe, trainedHyper])

example := first_update_moves_law (shape := trainedShape)
  (fullBatch silu (fun _ => 1 / 100) (trainedHyper (1 / 100)) 0) analyticAt_silu
  (by norm_num [fullBatch, trainedHyper]) (by norm_num [fullBatch, trainedHyper])
  (by norm_num [fullBatch, trainedHyper])

end Transformer.CapriMilli.Renaming
