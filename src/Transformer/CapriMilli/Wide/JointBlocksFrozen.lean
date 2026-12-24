module

public import Transformer.CapriMilli.Wide.JointBlocksRun
public import Transformer.CapriMilli.Wide.JointBlocksState
public import Transformer.CapriMilli.Wide.JointPaceFresh
public import Transformer.CapriMilli.Wide.JointPaceVariance

/-!
# A much wider Capri-Milli, all weights trained together: one stage for most draws

The training block by block of target T9 chooses the weight decay and the length of a stage after
it has seen the network before the stage (`StagesAnswer` in `Training.lean`). Here all draws are
made at once and the numbers are chosen before them. `ae_next_stage`: for almost every draw that is
ready for a stage, every small weight decay and every long stage leave it ready for the next one,
with a write within `tolerance` of the best. It comes from `exists_rate_stage`, because `Down` of
the block is drawn independently of everything that the earlier stages have read
(`initialLaw_eq_zero_of_down`).

The draws for which a given weight decay and a given length do are a measurable set
(`measurableSet_frozen`). So `JointBlocksTimetable.lean` can choose the numbers for all but a small
part of the draws at once.

This is still the training in which everything but one matrix `Down` is frozen. It is a tool of the
proof: `JointBlocksNear.lean` goes from it to trainings in which the other weights are slow.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, in the real arithmetic
of `CapriMilli.V3`; the training is chosen here.
-/

@[expose] public section

open Filter MeasureTheory Topology
open Transformer.Capri (Channel Inner Layer)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question card_question)
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw isProbabilityMeasure_initialLaw
  undecayedStart)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape}

theorem downOf_withDown (weights : Weights shape) (block : Layer shape.toShape)
    (down : EuclideanSpace ℝ (Inner shape.toShape × Channel shape.toShape)) :
    downOf (withDown weights block down) block = down := by
  ext entry
  simp [downOf, withDown]

/-- What the matrices `Down` do not change holds after every stage of the training block by block if
it holds at the beginning. -/
theorem frozenState_property {property : Weights (divisionShape shape) → Prop}
    (stays : ∀ weights block down, property weights → property (withDown weights block down))
    (activationBound : ℝ) (plan : Timetable) {draw : Weights (divisionShape shape)}
    (begins : property (silenced draw)) (stage : ℕ) :
    property (frozenState activationBound plan draw stage) := by
  induction stage with
  | zero => exact begins
  | succ stage previous =>
    by_cases inside : stage < shape.layers
    · rw [frozenState_succ _ _ _ inside]
      exact stays _ _ _ previous
    · rw [frozenState, releasedRun, dite_eq_right inside]
      exact previous

/-- The timetable with another weight decay and another length of one stage. -/
noncomputable def Timetable.with (plan : Timetable) (stage : ℕ) (decay : ℝ) (steps : ℕ) :
    Timetable :=
  ⟨plan.rate, Function.update plan.decay stage decay, Function.update plan.steps stage steps⟩

/-- The state after a stage with another weight decay and another length. -/
theorem frozenState_with (activationBound : ℝ) (plan : Timetable)
    (draw : Weights (divisionShape shape)) {stage : ℕ} (inside : stage < shape.layers) (decay : ℝ)
    (steps : ℕ) :
    frozenState activationBound (plan.with stage decay steps) draw (stage + 1) =
      withDown (frozenState activationBound plan draw stage) ⟨stage, inside⟩
        (trainedDown activationBound decay plan.rate (frozenState activationBound plan draw stage)
          ⟨stage, inside⟩ (downOf draw ⟨stage, inside⟩) steps) := by
  have before : frozenState activationBound (plan.with stage decay steps) draw stage =
      frozenState activationBound plan draw stage :=
    releasedRun_congr activationBound (plan := plan.with stage decay steps) (other := plan) rfl
      (pace := fun stage _ => stagePace stage) (replaced := fun stage _ => stagePace stage) draw
      (fun _ early => Function.update_of_ne (f := plan.decay) early.ne _)
      (fun _ early => Function.update_of_ne (f := plan.steps) early.ne _) fun _ _ _ _ _ => rfl
  rw [frozenState_succ _ _ _ inside, before]
  simp only [Timetable.with, Function.update_self]

/-- The draws with which a stage leaves the network ready for the next one are a measurable set. -/
theorem measurableSet_frozen (activationBound tolerance : ℝ) (plan : Timetable) (stage : ℕ) :
    MeasurableSet {draw : Weights (divisionShape shape) | TrainedUpTo activationBound tolerance
      (frozenState activationBound plan draw stage) stage} :=
  (measurableSet_trainedUpTo activationBound tolerance stage).preimage
    ((continuous_releasedRun activationBound plan stage).comp
      (continuous_const.prodMk continuous_id)).measurable

/-- **For almost every draw every small weight decay and every long stage do.** The weight decays
are `1 / (count + 1)`. -/
theorem ae_next_stage (one_pass : shape.passes = 1) (room : 97 < shape.width)
    {activationBound : ℝ} (bound_pos : 0 < activationBound) :
    ∃ rateBound > (0 : ℝ), ∀ plan : Timetable, 0 < plan.rate → plan.rate < rateBound →
      ∀ tolerance > (0 : ℝ), ∀ {variance : Coordinate (divisionShape shape) → NNReal},
      (∀ coordinate, decays coordinate → 0 < variance coordinate) →
      ∀ (fixed : Coordinate (divisionShape shape) → ℝ) {stage : ℕ}, stage < shape.layers →
      ∀ᵐ draw ∂initialLaw decays variance fixed,
        TrainedUpTo activationBound tolerance (frozenState activationBound plan draw stage) stage →
        ∀ᶠ count : ℕ in atTop, ∀ᶠ stop in atTop, TrainedUpTo activationBound tolerance
          (frozenState activationBound (plan.with stage (1 / ((count : ℝ) + 1)) stop) draw
            (stage + 1)) (stage + 1) := by
  obtain ⟨rateBound, rateBound_pos, one_stage⟩ := exists_rate_stage one_pass room bound_pos
  refine ⟨rateBound, rateBound_pos, fun plan rate_pos rate_lt tolerance tolerance_pos variance
    variance_pos fixed stage inside => ?_⟩
  have late : MeasurableSet {draw : Weights (divisionShape shape) | ∀ᶠ count : ℕ in atTop,
      ∀ᶠ stop in atTop, TrainedUpTo activationBound tolerance (frozenState activationBound
        (plan.with stage (1 / ((count : ℝ) + 1)) stop) draw (stage + 1)) (stage + 1)} := by
    simp only [eventually_atTop, Set.ofPred_exists, Set.ofPred_forall]
    exact .iUnion fun first => .iInter fun count => .iInter fun _ => .iUnion fun start =>
      .iInter fun stop => .iInter fun _ => measurableSet_frozen _ _ _ _
  have null := initialLaw_eq_zero_of_down (shape := divisionShape shape) (block := ⟨stage, inside⟩)
    (fun entry => variance_pos _ rfl) fixed
    ((measurableSet_frozen (shape := shape) activationBound tolerance plan stage).inter late.compl)
    fun weights => ?_
  · rw [ae_iff]
    exact measure_mono_null (fun draw failed => Classical.not_imp.1 failed) null
  · set before := frozenState activationBound plan weights stage with before_eq
    have same (down : DownMatrix shape) : frozenState activationBound plan
        (withDown weights ⟨stage, inside⟩ down) stage = before :=
      frozenState_withDown activationBound plan weights ⟨stage, inside⟩ down le_rfl
    by_cases trained : TrainedUpTo activationBound tolerance before stage
    · obtain ⟨decayBound, decayBound_pos, reaches⟩ :=
        one_stage before ⟨stage, inside⟩ trained.ready tolerance tolerance_pos
      obtain ⟨first, first_lt⟩ := exists_nat_one_div_lt decayBound_pos
      have each : ∀ᵐ down : DownMatrix shape, ∀ count : ℕ, first ≤ count → ∀ᶠ stop in atTop,
          StageReady activationBound (withDown before ⟨stage, inside⟩ (trainedDown activationBound
            (1 / ((count : ℝ) + 1)) plan.rate before ⟨stage, inside⟩ down stop)) (stage + 1) ∧
          NearlyBest activationBound tolerance (withDown before ⟨stage, inside⟩ (trainedDown
            activationBound (1 / ((count : ℝ) + 1)) plan.rate before ⟨stage, inside⟩ down stop))
              ⟨stage, inside⟩ := by
        refine ae_all_iff.2 fun count => ?_
        by_cases later : first ≤ count
        · refine (reaches _ Nat.one_div_pos_of_nat (lt_of_le_of_lt ?_ first_lt) _ rate_pos
            rate_lt).mono fun down found _ => found.2
          exact one_div_le_one_div_of_le (by positivity) (by gcongr)
        · exact .of_forall fun down after => absurd after later
      filter_upwards [each] with down found bad
      refine bad.2 (eventually_atTop.2 ⟨first, fun count later =>
        (found count later).mono fun stop after => ?_⟩)
      rw [frozenState_with _ _ _ inside, same, downOf_withDown]
      refine ⟨after.1, fun block earlier => ?_⟩
      rcases Nat.lt_succ_iff_lt_or_eq.1 earlier with old | new
      · exact (trained.nearly block old).withDown_later old _
      · obtain rfl : block = ⟨stage, inside⟩ := Fin.ext new
        exact after.2
    · refine .of_forall fun down bad => trained ?_
      have := bad.1
      rwa [Set.mem_ofPred_eq, same] at this

/-! The witness: a weight that starts at `0`. `ae_next_stage` is applied in
`JointBlocksTimetable.lean`. -/

example := frozenState_property (shape := trainedShape)
  (property := fun weights => weights (.table 0 (0, 0, 0)) = 0) (fun _ _ _ still => still) 6
    ⟨1, 1, 1⟩ (draw := 0) rfl 3

end Transformer.CapriMilli.Wide
