module

public import Transformer.CapriMilli.Wide.FeaturesReady
public import Transformer.CapriMilli.Wide.JointBlocksStep

/-!
# A much wider Capri-Milli, all weights trained together: stages in which every weight may move

`releasedRun`: all weights of the network are drawn at once (`draw`). `Out` of the blocks after the
first and `Down` of all blocks are set to `0` at the beginning (`silenced`). There is one stage for
each block, in their order. At the beginning of its stage the matrix `Down` of the block is replaced
by the one that was drawn, and then all weights of the network make `steps stage` steps of gradient
descent on the loss of all weights with the weight decay `decay stage`. At each step each weight has
its own pace, a factor of the rate.

With the pace `1` for `Down` of the block of the stage and `0` for every other weight this is the
training block by block of `Training.lean` (`frozenState`, `frozenState_succ`). With positive paces
no weight is ever frozen: the table, the attention, all `Up`, the matrices `Down` of earlier and
later blocks, `Out` of the later blocks, the offsets and the gains train at every step.

The run is a continuous function of all paces and of the draw (`continuous_releasedRun`).

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, in the real arithmetic
of `CapriMilli.V3`. The stages, the paces and what is set to `0` are chosen here. The program draws
everything at random, trains everything from the first update on and has one rate for all weights.
-/

@[expose] public section

open Transformer.Capri (Channel Inner Layer)
open Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Wide

variable {shape : Shape}

/-- The numbers of a training in stages: one rate, and for each stage a weight decay and a number of
steps. -/
structure Timetable where
  rate : ℝ
  decay : ℕ → ℝ
  steps : ℕ → ℕ

/-- **The weights after `stage` stages** of a training in which every weight has its own pace.
`pace stage step` are the paces at a step of a stage. The pace `0` freezes a weight. -/
noncomputable def releasedRun (activationBound : ℝ) (plan : Timetable)
    (pace : ℕ → ℕ → Coordinate (divisionShape shape) → ℝ) (draw : Weights (divisionShape shape)) :
    ℕ → Weights (divisionShape shape)
  | 0 => silenced draw
  | stage + 1 => if inside : stage < shape.layers then
      WithLp.ofLp (pacedRun (jointLoss (shape := shape) activationBound (plan.decay stage))
        plan.rate (pace stage) (WithLp.toLp 2 (withDown (releasedRun activationBound plan pace draw
          stage) ⟨stage, inside⟩ (downOf draw ⟨stage, inside⟩))) (plan.steps stage))
    else releasedRun activationBound plan pace draw stage

theorem releasedRun_succ (activationBound : ℝ) (plan : Timetable)
    (pace : ℕ → ℕ → Coordinate (divisionShape shape) → ℝ) (draw : Weights (divisionShape shape))
    {stage : ℕ} (inside : stage < shape.layers) :
    releasedRun activationBound plan pace draw (stage + 1) =
      WithLp.ofLp (pacedRun (jointLoss (shape := shape) activationBound (plan.decay stage))
        plan.rate (pace stage) (WithLp.toLp 2 (withDown (releasedRun activationBound plan pace draw
          stage) ⟨stage, inside⟩ (downOf draw ⟨stage, inside⟩))) (plan.steps stage)) := by
  rw [releasedRun, dite_eq_left inside]

/-- Only the stages that are made and the paces of their steps matter. -/
theorem releasedRun_congr (activationBound : ℝ) {plan other : Timetable}
    (rate_eq : plan.rate = other.rate)
    {pace replaced : ℕ → ℕ → Coordinate (divisionShape shape) → ℝ}
    (draw : Weights (divisionShape shape)) {stage : ℕ}
    (decay_eq : ∀ past < stage, plan.decay past = other.decay past)
    (steps_eq : ∀ past < stage, plan.steps past = other.steps past)
    (pace_eq : ∀ past < stage, past < shape.layers → ∀ step < plan.steps past,
      pace past step = replaced past step) :
    releasedRun activationBound plan pace draw stage =
      releasedRun activationBound other replaced draw stage := by
  induction stage with
  | zero => rfl
  | succ stage previous =>
    have before := previous (fun past early => decay_eq past (by omega))
      (fun past early => steps_eq past (by omega)) fun past early => pace_eq past (by omega)
    by_cases inside : stage < shape.layers
    · rw [releasedRun_succ _ _ _ _ inside, releasedRun_succ _ _ _ _ inside, before,
        decay_eq stage (Nat.lt_succ_self _), ← steps_eq stage (Nat.lt_succ_self _), rate_eq,
        pacedRun_congr _ _ _ (pace_eq stage (Nat.lt_succ_self _) inside)]
    · rw [releasedRun, releasedRun, dite_eq_right inside, dite_eq_right inside, before]

theorem continuous_silenced : Continuous (silenced : Weights shape → Weights shape) := by
  refine continuous_pi fun coordinate => ?_
  cases coordinate with
  | out block input output =>
    change Continuous fun weights : Weights shape =>
      if block.val = 0 then weights (.out block input output) else 0
    split_ifs
    exacts [continuous_apply _, continuous_const]
  | down block input output => exact continuous_const
  | _ => exact continuous_apply _

theorem continuous_downOf (block : Layer shape.toShape) :
    Continuous fun weights : Weights shape => downOf weights block :=
  (PiLp.continuous_toLp 2 _).comp (continuous_pi fun _ => continuous_apply _)

theorem continuous_withDown {source : Type*} [TopologicalSpace source]
    {weights : source → Weights shape} (weights_continuous : Continuous weights)
    (block : Layer shape.toShape)
    {down : source → EuclideanSpace ℝ (Inner shape.toShape × Channel shape.toShape)}
    (down_continuous : Continuous down) :
    Continuous fun point => withDown (weights point) block (down point) := by
  refine continuous_pi fun coordinate => ?_
  cases coordinate with
  | down other input output =>
    change Continuous fun point => if other = block then down point (input, output) else
      weights point (.down other input output)
    split_ifs
    exacts [(PiLp.continuous_apply 2 (fun _ => ℝ) (input, output)).comp down_continuous,
      (continuous_apply _).comp weights_continuous]
  | _ => exact (continuous_apply _).comp weights_continuous

/-- **The training is continuous in all paces and the draw together.** -/
theorem continuous_releasedRun (activationBound : ℝ) (plan : Timetable) (stage : ℕ) :
    Continuous fun pair : (ℕ → ℕ → Coordinate (divisionShape shape) → ℝ) ×
      Weights (divisionShape shape) =>
        releasedRun activationBound plan pair.1 pair.2 stage := by
  induction stage with
  | zero => exact continuous_silenced.comp continuous_snd
  | succ stage previous =>
    by_cases inside : stage < shape.layers
    · simp only [releasedRun_succ _ _ _ _ inside]
      refine (PiLp.continuous_ofLp 2 _).comp ((continuous_pacedRun (contDiff_jointLoss
        (shape := shape) activationBound (plan.decay stage)) plan.rate (plan.steps stage)).comp
          (Continuous.prodMk (by fun_prop) ((PiLp.continuous_toLp 2 _).comp ?_)))
      exact continuous_withDown previous _ ((continuous_downOf _).comp continuous_snd)
    · simp only [releasedRun, dite_eq_right inside]
      exact previous

/-- The training block by block, in which everything but `Down` of the block of the stage is
frozen. -/
noncomputable def frozenState (activationBound : ℝ) (plan : Timetable)
    (draw : Weights (divisionShape shape)) (stage : ℕ) : Weights (divisionShape shape) :=
  releasedRun activationBound plan (fun stage _ => stagePace stage) draw stage

/-- **One stage of it is gradient descent on `Down` of its block.** -/
theorem frozenState_succ (activationBound : ℝ) (plan : Timetable)
    (draw : Weights (divisionShape shape)) {stage : ℕ} (inside : stage < shape.layers) :
    frozenState activationBound plan draw (stage + 1) =
      withDown (frozenState activationBound plan draw stage) ⟨stage, inside⟩
        (trainedDown activationBound (plan.decay stage) plan.rate
          (frozenState activationBound plan draw stage) ⟨stage, inside⟩
            (downOf draw ⟨stage, inside⟩) (plan.steps stage)) := by
  rw [frozenState, releasedRun_succ _ _ _ _ inside]
  exact congrArg WithLp.ofLp (pacedRun_stagePace activationBound (plan.decay stage) plan.rate
    (frozenState activationBound plan draw stage) ⟨stage, inside⟩ _ _)

/-- The state before a stage does not depend on what was drawn for `Down` of its block. -/
theorem frozenState_withDown (activationBound : ℝ) (plan : Timetable)
    (draw : Weights (divisionShape shape)) (block : Layer (divisionShape shape).toShape)
    (down : DownMatrix shape) {stage : ℕ} (early : stage ≤ block.val) :
    frozenState activationBound plan (withDown draw block down) stage =
      frozenState activationBound plan draw stage := by
  induction stage with
  | zero =>
    funext coordinate
    cases coordinate <;> rfl
  | succ stage previous =>
    have inside : stage < shape.layers := (Nat.lt_of_succ_le early).trans block.isLt
    have unchanged : downOf (withDown draw block down) ⟨stage, inside⟩ =
        downOf draw ⟨stage, inside⟩ := by
      have other : (⟨stage, inside⟩ : Layer (divisionShape shape).toShape) ≠ block :=
        fun same => (Nat.lt_of_succ_le early).ne (congrArg Fin.val same)
      simp only [downOf, withDown, ite_eq_right other]
    rw [frozenState_succ _ _ _ inside, frozenState_succ _ _ _ inside,
      previous (Nat.le_of_succ_le early), unchanged]

/-! The witnesses, at the recorded shape: the first of two stages at the zero start. -/

example (pace : ℕ → ℕ → Coordinate (divisionShape trainedShape) → ℝ) :=
  releasedRun_succ (shape := trainedShape) 6 ⟨1, 1, 1⟩ pace 0 (stage := 3) (by decide)

example (pace : ℕ → ℕ → Coordinate (divisionShape trainedShape) → ℝ) :=
  releasedRun_congr (shape := trainedShape) 6 (plan := ⟨1, 1, 1⟩)
    (other := ⟨1, 1, fun stage => stage + 1⟩) rfl (pace := pace) (replaced := pace) 0 (stage := 1)
    (fun _ _ => rfl) (fun past early => by simp [Nat.lt_one_iff.1 early]) fun _ _ _ _ _ => rfl

example := continuous_withDown (shape := trainedShape) (source := ℝ)
  (weights := fun number _ => number) (by fun_prop) 1 (down := fun _ => 0) continuous_const

example := frozenState_succ (shape := trainedShape) 6 ⟨1, 1, 1⟩ 0 (stage := 3) (by decide)

example := frozenState_withDown (shape := trainedShape) 6 ⟨1, 1, 1⟩ 0 2 0 (stage := 1) (by decide)

end Transformer.CapriMilli.Wide
