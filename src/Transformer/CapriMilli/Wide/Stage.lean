module

public import Transformer.CapriMilli.Wide.StageBest
public import Transformer.CapriMilli.Wide.StageRate

/-!
# A stage of the much wider Capri-Milli: from almost every start each write is nearly the best

Target T9b. In a stage the features of the questions, the rows of the stream and the rows of the
classes are fixed, and gradient descent with a small weight decay trains the matrix `down` of the
normalized write on the mean cross-entropy over all questions. If the features are independent and
there are more channels than classes, then for every small weight decay and every small rate
gradient descent from almost every start

* converges, by the Łojasiewicz inequality of an analytic loss with compact sublevel sets, and not
  to a strict saddle (`exists_rate_tendsto`);
* from some step on gives every question a write whose cross-entropy is within `tolerance` of the
  least one that any write of mean square at most `1` can give it (`exists_decayBound` at the limit,
  and continuity).

`stage_nearly_best` is made for a training block by block, where the features and the rows of the
stream in a stage come from the random start and the stages before. Its bound of the rate depends on
none of them, only on bounds of the features and of the class rows, on the scale, on `eps` and on
the shape; `StageNetwork` has these two bounds for all weights of the network. Its bound of the
weight decay is the same for all rows of the stream and all targets, but it does depend on the
features, so in the network on the random matrix `Up` and on the rows that enter the block.
`target_stage` is the target T9b in its own form, for one stage and the starts below a level.

Two things in `target_stage` differ from the first text of `WideTargets.lean`. The rate is a real
number here; there `rate` had no written type and was read as a natural number, for which
`rateBound = 1` leaves no rate at all. And the scale of the write need not be positive, so that
hypothesis is gone.

What is chosen by hand and is not the recorded training (`experiments/capri_milli_v3`):

* one matrix is trained at a time and the rest stands still; the program trains all numbers at once;
* the step is plain gradient descent at a constant rate on a loss that contains the weight decay;
  the program runs AdamW with the decay outside of the gradient, a warmup and a cooldown;
* every step reads all questions; the program draws `2048` questions an update, and only from its
  training half, `451632` of the `903264`. So nothing here is about held-out questions;
* the size: independent features need at least one unit for each question, so `903264` units for the
  whole table. The recorded network has `128`. More channels than classes it has, `128` and `97`;
* the arithmetic is that of the real numbers, with no rounding.

What this does not say: how small the rate or the weight decay must be in numbers, or after how many
steps the training may stop. That step depends on the start, on the features and on everything else.
Nor does it say that the best write answers a question right; that takes several stages.
-/

@[expose] public section

open Filter MeasureTheory Topology
open Transformer.Landscape.Neural (analyticAt_crossEntropy crossEntropy meanSquare)

namespace Transformer.CapriMilli.Wide

variable {question unit channel category : Type*} [Fintype question] [Fintype unit]
  [Fintype channel] [Fintype category]

/-- **One stage has no bad place to rest**, with one bound of the rate for all stages whose features
and class rows stay below given bounds, and one bound of the weight decay for all rows of the stream
and all targets. Gradient descent from almost every start converges, and from some step on every
question has nearly the least loss that any write of mean square at most `1` can give it. -/
theorem stage_nearly_best (room : Fintype.card category < Fintype.card channel) {eps : ℝ}
    (eps_pos : 0 < eps) (scale featureBound rowBound : ℝ) :
    ∃ rateBound > (0 : ℝ), ∀ (features : question → unit → ℝ) (rows : category → channel → ℝ),
      LinearIndependent ℝ features → (∀ item input, |features item input| ≤ featureBound) →
      (∀ answer index, |rows answer index| ≤ rowBound) → ∀ tolerance : ℝ, 0 < tolerance →
      ∃ decayBound > (0 : ℝ), ∀ decay, 0 < decay → decay < decayBound →
      ∀ (base : question → channel → ℝ) (target : question → category) (rate : ℝ), 0 < rate →
        rate < rateBound → ∀ᵐ start : EuclideanSpace ℝ (unit × channel),
          let run : ℕ → EuclideanSpace ℝ (unit × channel) := fun step =>
            (fun down => down - rate •
              gradient (stageLoss eps scale decay features base rows target) down)^[step] start
          (∃ limit, Tendsto run atTop (𝓝 limit)) ∧
          ∀ᶠ step in atTop, ∀ item, ∀ write : channel → ℝ, meanSquare write ≤ 1 →
            crossEntropy (scoresAfter scale rows (base item) (written eps features (run step) item))
                (target item) ≤
              crossEntropy (scoresAfter scale rows (base item) write) (target item) +
                tolerance := by
  obtain ⟨rateBound, rateBound_pos, converges⟩ := exists_rate_tendsto (question := question)
    (unit := unit) (channel := channel) (category := category) eps_pos scale featureBound rowBound 1
  refine ⟨rateBound, rateBound_pos, fun features rows independent feature_le row_le tolerance
    tolerance_pos => ?_⟩
  obtain ⟨decayBound, bound_pos, best⟩ :=
    exists_decayBound (unit := unit) independent room rows scale eps_pos (half_pos tolerance_pos)
  refine ⟨min decayBound 1, lt_min bound_pos one_pos, fun decay decay_pos decay_lt base target rate
    rate_pos rate_lt => ?_⟩
  filter_upwards [converges features rows feature_le row_le base target decay decay_pos
    (decay_lt.le.trans (min_le_right _ _)) rate rate_pos rate_lt] with start reaches
  obtain ⟨limit, rests, regular, tends⟩ := reaches
  refine ⟨⟨limit, tends⟩, eventually_all.2 fun item => ?_⟩
  have continuous := (analyticAt_crossEntropy (analyticAt_scoresAfter_written features limit scale
    base rows eps_pos item) (target item)).continuousAt
  filter_upwards [(continuous.tendsto.comp tends).eventually_lt_const
    (lt_add_of_pos_right _ (half_pos tolerance_pos))] with step near write bounded
  have nearly := best decay decay_pos (decay_lt.trans_le (min_le_left _ _)) base target limit rests
    regular item write bounded
  exact near.le.trans (by linarith)

/-- **T9b, one stage has no bad place to rest.** Fixed features that are independent over the
questions, a normalized write, and more channels than classes. For small weight decay and rate,
gradient descent on the matrix of the write converges from almost every start below a level fixed
before the rate, and from some step on every question has nearly the least loss that any write of
mean square at most `1` can give it. By `stage_nearly_best` the level is not needed. -/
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
              crossEntropy (scoresAfter scale rows (base item) write) (target item) +
                tolerance := by
  obtain ⟨featureBound, feature_le⟩ :=
    Finite.exists_le fun entry : question × unit => |features entry.1 entry.2|
  obtain ⟨rowBound, row_le⟩ :=
    Finite.exists_le fun entry : category × channel => |rows entry.1 entry.2|
  obtain ⟨rateBound, rateBound_pos, nearly⟩ := stage_nearly_best (question := question)
    (unit := unit) room eps_pos scale featureBound rowBound
  obtain ⟨decayBound, bound_pos, reaches⟩ := nearly features rows independent
    (fun item input => feature_le (item, input)) (fun answer index => row_le (answer, index))
    tolerance tolerance_pos
  exact ⟨decayBound, bound_pos, fun decay decay_pos decay_lt _ => ⟨rateBound, rateBound_pos,
    fun rate rate_pos rate_lt => (reaches decay decay_pos decay_lt base target rate rate_pos
      rate_lt).mono fun _ found _ => found⟩⟩

/-! The witnesses: two questions with the features `(1, 0)` and `(0, 1)`, two classes with different
rows of three channels, a zero stream, the `eps` of the recorded program. The first example
discharges the conditions inside the statement too. -/

example : ∃ rate > (0 : ℝ), ∃ decay > (0 : ℝ), ∀ᵐ start : EuclideanSpace ℝ (Fin 2 × Fin 3), ∃ limit,
    Tendsto (fun step => (fun down => down - rate • gradient (stageLoss 1e-5 1 decay
      (fun item input : Fin 2 => (if item = input then 1 else 0 : ℝ)) 0
        ![![1, 0, 0], ![0, 1, 0]] id) down)^[step] start) atTop (𝓝 limit) := by
  obtain ⟨rateBound, rateBound_pos, nearly⟩ := stage_nearly_best (question := Fin 2)
    (unit := Fin 2) (channel := Fin 3) (category := Fin 2) (by simp) (eps := 1e-5) (by norm_num)
    1 1 1
  obtain ⟨decayBound, bound_pos, reaches⟩ := nearly _ _ witness_independent (witness_feature_le ())
    (witness_row_le ()) 1e-3 (by norm_num)
  exact ⟨rateBound / 2, half_pos rateBound_pos, decayBound / 2, half_pos bound_pos,
    (reaches _ (half_pos bound_pos) (half_lt_self bound_pos) 0 id _ (half_pos rateBound_pos)
      (half_lt_self rateBound_pos)).mono fun _ => And.left⟩

example := target_stage witness_independent (by simp) 0 ![![1, 0, 0], ![0, 1, 0]] id (eps := 1e-5)
  (scale := 1) (by norm_num) (tolerance := 1e-3) (by norm_num)

end Transformer.CapriMilli.Wide
