module

public import Transformer.CapriMilli.Wide.StageBest

/-!
# A stage of the much wider Capri-Milli: from almost every start each write is nearly the best

Target T9b. In a stage the features of the questions, the rows of the stream and the rows of the
classes are fixed, and gradient descent with a small weight decay trains the matrix `down` of the
normalized write on the mean cross-entropy over all questions. If the features are independent and
there are more channels than classes, then for every small weight decay, every level and every small
rate, gradient descent from almost every start below the level

* converges, by the Łojasiewicz inequality of an analytic loss with compact sublevel sets, and not
  to a strict saddle (`exists_rate_tendsto`);
* from some step on gives every question a write whose cross-entropy is within `tolerance` of the
  least one that any write of mean square at most `1` can give it (`exists_decayBound` at the limit,
  and continuity).

`stage_nearly_best` has one bound of the weight decay for all rows of the stream and all targets,
which a training block by block needs: the rows of a stage are made by the stages before it.
`target_stage` is the target T9b. Two things differ from the text of `WideTargets.lean`. The rate is
a real number here; there `rate` has no written type and is read as a natural number, for which
`rateBound = 1` leaves no rate at all. And the scale of the write need not be positive, so that
hypothesis is gone.

What this does not say: how small the rate or the weight decay must be in numbers, or after how many
steps the training may stop.
-/

@[expose] public section

open Filter MeasureTheory Topology
open Transformer.Landscape.Neural (analyticAt_crossEntropy crossEntropy meanSquare)

namespace Transformer.CapriMilli.Wide

variable {question unit channel category : Type*} [Fintype question] [Fintype unit]
  [Fintype channel] [Fintype category]

/-- **One stage has no bad place to rest**, with one bound of the weight decay for all rows of the
stream and all targets. -/
theorem stage_nearly_best {features : question → unit → ℝ}
    (independent : LinearIndependent ℝ features)
    (room : Fintype.card category < Fintype.card channel) (rows : category → channel → ℝ)
    (scale : ℝ) {eps : ℝ} (eps_pos : 0 < eps) {tolerance : ℝ} (tolerance_pos : 0 < tolerance) :
    ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound →
      ∀ (base : question → channel → ℝ) (target : question → category) (level : ℝ),
      ∃ rateBound > (0 : ℝ), ∀ rate : ℝ, 0 < rate → rate < rateBound →
        ∀ᵐ start : EuclideanSpace ℝ (unit × channel),
          stageLoss eps scale decay features base rows target start ≤ level →
          let run : ℕ → EuclideanSpace ℝ (unit × channel) := fun step =>
            (fun down => down - rate •
              gradient (stageLoss eps scale decay features base rows target) down)^[step] start
          (∃ limit, Tendsto run atTop (𝓝 limit)) ∧
          ∀ᶠ step in atTop, ∀ item, ∀ write : channel → ℝ, meanSquare write ≤ 1 →
            crossEntropy (scoresAfter scale rows (base item) (written eps features (run step) item))
                (target item) ≤
              crossEntropy (scoresAfter scale rows (base item) write) (target item) +
                tolerance := by
  obtain ⟨decayBound, bound_pos, best⟩ :=
    exists_decayBound (unit := unit) independent room rows scale eps_pos (half_pos tolerance_pos)
  refine ⟨decayBound, bound_pos, fun decay decay_pos decay_lt base target level => ?_⟩
  obtain ⟨rateBound, rateBound_pos, converges⟩ := exists_rate_tendsto (unit := unit) features scale
    base rows target eps_pos decay_pos level
  refine ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt => ?_⟩
  filter_upwards [converges rate rate_pos rate_lt] with start reaches below
  obtain ⟨limit, rests, regular, tends⟩ := reaches below
  refine ⟨⟨limit, tends⟩, eventually_all.2 fun item => ?_⟩
  have continuous := (analyticAt_crossEntropy (analyticAt_scoresAfter_written features limit scale
    base rows eps_pos item) (target item)).continuousAt
  filter_upwards [(continuous.tendsto.comp tends).eventually_lt_const
    (lt_add_of_pos_right _ (half_pos tolerance_pos))] with step near write bounded
  have nearly := best decay decay_pos decay_lt base target limit rests regular item write bounded
  exact near.le.trans (by linarith)

/-- **T9b, one stage has no bad place to rest.** Fixed features that are independent over the
questions, a normalized write, and more channels than classes. For small weight decay and rate,
gradient descent on the matrix of the write converges from almost every start, and from some step on
every question has nearly the least loss that any write of mean square at most `1` can give it. -/
theorem target_stage {features : question → unit → ℝ} (independent : LinearIndependent ℝ features)
    (room : Fintype.card category < Fintype.card channel) (base : question → channel → ℝ)
    (rows : category → channel → ℝ) (target : question → category) {eps scale : ℝ}
    (eps_pos : 0 < eps) {tolerance : ℝ} (tolerance_pos : 0 < tolerance) :
    ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound → ∀ level : ℝ,
      ∃ rateBound > (0 : ℝ), ∀ rate : ℝ, 0 < rate → rate < rateBound →
        ∀ᵐ start : EuclideanSpace ℝ (unit × channel),
          stageLoss eps scale decay features base rows target start ≤ level →
          let run : ℕ → EuclideanSpace ℝ (unit × channel) := fun step =>
            (fun down => down - rate •
              gradient (stageLoss eps scale decay features base rows target) down)^[step] start
          (∃ limit, Tendsto run atTop (𝓝 limit)) ∧
          ∀ᶠ step in atTop, ∀ item, ∀ write : channel → ℝ, meanSquare write ≤ 1 →
            crossEntropy (scoresAfter scale rows (base item) (written eps features (run step) item))
                (target item) ≤
              crossEntropy (scoresAfter scale rows (base item) write) (target item) + tolerance :=
  (stage_nearly_best independent room rows scale eps_pos tolerance_pos).imp
    fun _ => And.imp_right fun nearly decay decay_pos decay_lt =>
      nearly decay decay_pos decay_lt base target

/-! The witnesses: two questions with the features `(1, 0)` and `(0, 1)`, two classes with different
rows of three channels, a zero stream, the `eps` of the recorded program. -/

example := stage_nearly_best witness_independent (by simp) ![![1, 0, 0], ![0, 1, 0]] 1 (eps := 1e-5)
  (by norm_num) (tolerance := 1e-3) (by norm_num)

example := target_stage witness_independent (by simp) 0 ![![1, 0, 0], ![0, 1, 0]] id (eps := 1e-5)
  (scale := 1) (by norm_num) (tolerance := 1e-3) (by norm_num)

end Transformer.CapriMilli.Wide
