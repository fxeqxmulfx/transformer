module

public import Transformer.CapriMilli.Wide.JointBlocksFrozen

/-!
# A much wider Capri-Milli, all weights trained together: one timetable for most draws

`exists_timetable`: in the training block by block of target T9, for every small rate and every
`chance > 0`, there are one weight decay and one number of steps for each stage with which, for all
draws outside of a set of a probability below `chance`, every block ends with a write within
`tolerance` of the best. They are chosen before anything is drawn. `training_answers_every_question`
in `Main.lean` has them chosen after the draw, stage by stage, and in return allows every small
weight decay and every long enough stage.

The proof is an induction over the stages. If the draws are good up to a stage except with a
probability below `chance`, then for almost all of these every small weight decay and every long
stage will do (`ae_next_stage`), so one weight decay and one length do for so many of them that the
probability of the others is still below `chance`.

Everything but one matrix `Down` is frozen here. `MainOneDraw.lean` draws the conclusion for this
training. `JointBlocksNear.lean` goes from it to trainings in which the other weights are slow.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, in the real arithmetic
of `CapriMilli.V3`; the training is chosen here. The numbers exist and are not computed.
-/

@[expose] public section

open Filter MeasureTheory
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question card_question)
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw isProbabilityMeasure_initialLaw
  undecayedStart)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape}

/-- **One timetable for most draws.** -/
theorem exists_timetable (one_pass : shape.passes = 1) (room : 97 < shape.width)
    (units : 903264 ≤ shape.projectedWidth) {activationBound : ℝ}
    (bound_pos : 0 < activationBound) :
    ∃ rateBound > (0 : ℝ), ∀ rate, 0 < rate → rate < rateBound → ∀ tolerance > (0 : ℝ),
      ∀ variance : Coordinate (divisionShape shape) → NNReal,
      (∀ coordinate, decays coordinate → 0 < variance coordinate) →
      ∀ chance : ENNReal, 0 < chance → ∀ stage ≤ (shape.layers : ℕ),
      ∃ decay : ℕ → ℝ, (∀ past, 0 < decay past) ∧ ∃ steps : ℕ → ℕ,
        initialLaw decays variance (undecayedStart (divisionShape shape)) {draw |
          TrainedUpTo activationBound tolerance
            (frozenState activationBound ⟨rate, decay, steps⟩ draw stage) stage}ᶜ < chance := by
  obtain ⟨rateBound, rateBound_pos, one_stage⟩ := ae_next_stage one_pass room bound_pos
  refine ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt tolerance tolerance_pos variance
    variance_pos chance chance_pos stage => ?_⟩
  set law := initialLaw decays variance (undecayedStart (divisionShape shape)) with law_eq
  have := isProbabilityMeasure_initialLaw decays variance (undecayedStart (divisionShape shape))
  induction stage with
  | zero =>
    refine fun _ => ⟨fun _ => 1, fun _ => one_pos, fun _ => 0, ?_⟩
    have ready := ae_stageReady_silenced (card_question.trans_le units) bound_pos variance_pos
    refine (le_of_eq ?_).trans_lt chance_pos
    exact measure_mono_null (fun draw => mt fun first =>
      ⟨first, fun block before => absurd before (Nat.not_lt_zero _)⟩) (ae_iff.1 ready)
  | succ stage previous =>
    intro inside
    obtain ⟨decay, decay_pos, steps, earlier⟩ := previous (Nat.le_of_succ_le inside)
    set plan : Timetable := ⟨rate, decay, steps⟩ with plan_eq
    set after : ℕ → ℕ → Set (Weights (divisionShape shape)) := fun count stop => {draw |
      TrainedUpTo activationBound tolerance (frozenState activationBound
        (plan.with stage (1 / ((count : ℝ) + 1)) stop) draw (stage + 1)) (stage + 1)} with after_eq
    have measurable (count stop : ℕ) : MeasurableSet (after count stop) :=
      measurableSet_frozen _ _ _ _
    have late (count : ℕ) : MeasurableSet {draw | ∀ᶠ stop in atTop, draw ∈ after count stop} := by
      simp only [eventually_atTop, Set.ofPred_exists, Set.ofPred_forall]
      exact .iUnion fun start => .iInter fun stop => .iInter fun _ => measurable count stop
    obtain ⟨count, small_decay⟩ := exists_measure_compl_lt (law := law) (chance := chance)
      (sets := fun first => {draw | ∀ count ≥ first, ∀ᶠ stop in atTop, draw ∈ after count stop})
      (fun _ _ le _ good count later => good count (le.trans later)) (fun first => by
        simp only [Set.ofPred_forall]
        exact .iInter fun count => .iInter fun _ => late count) (by
        refine (measure_mono_ae ?_).trans_lt earlier
        filter_upwards [one_stage plan rate_pos rate_lt tolerance tolerance_pos variance_pos
          (undecayedStart (divisionShape shape)) inside] with draw good outside trained
        obtain ⟨first, always⟩ := eventually_atTop.1 (good trained)
        exact outside (Set.mem_iUnion.2 ⟨first, always⟩))
    obtain ⟨stop, long⟩ := exists_measure_compl_lt (law := law) (chance := chance)
      (sets := fun first => {draw | ∀ stop ≥ first, draw ∈ after count stop})
      (fun _ _ le _ good stop later => good stop (le.trans later)) (fun first => by
        simp only [Set.ofPred_forall]
        exact .iInter fun stop => .iInter fun _ => measurable count stop) (by
        refine (measure_mono fun draw => mt fun good => ?_).trans_lt small_decay
        obtain ⟨first, always⟩ := eventually_atTop.1 (good count le_rfl)
        exact Set.mem_iUnion.2 ⟨first, always⟩)
    refine ⟨Function.update decay stage (1 / ((count : ℝ) + 1)), fun past => ?_,
      Function.update steps stage stop,
        (measure_mono fun draw => mt fun good => good stop le_rfl).trans_lt long⟩
    rcases eq_or_ne past stage with rfl | other
    · rw [Function.update_self]
      exact Nat.one_div_pos_of_nat
    · rw [Function.update_of_ne other]
      exact decay_pos past

/-! The witnesses: the recorded shape with one unit for each question. -/

/-- The shape of the recorded runs with one unit of the feed-forward layer for each question. -/
abbrev wideRecordedShape : Shape := ⟨⟨97, 4, 16, 4, 3, some 903264⟩, 1⟩

example := ae_next_stage (shape := wideRecordedShape) rfl (by decide) (activationBound := 6)
  (by norm_num)

example : ∃ rate > (0 : ℝ), ∃ decay : ℕ → ℝ, (∀ past, 0 < decay past) ∧ ∃ steps : ℕ → ℕ,
    initialLaw decays 1 (undecayedStart (divisionShape wideRecordedShape)) {draw |
      TrainedUpTo 6 (1 / 100) (frozenState 6 ⟨rate, decay, steps⟩ draw 4) 4}ᶜ < 1 / 100 := by
  obtain ⟨rateBound, rateBound_pos, rates⟩ := exists_timetable (shape := wideRecordedShape) rfl
    (by decide) le_rfl (activationBound := 6) (by norm_num)
  exact ⟨rateBound / 2, half_pos rateBound_pos, rates _ (half_pos rateBound_pos)
    (half_lt_self rateBound_pos) (1 / 100) (by norm_num) 1 (fun _ _ => one_pos) _ (by simp) 4
      le_rfl⟩

end Transformer.CapriMilli.Wide
