module

public import Transformer.CapriMilli.Wide.JointPaceFresh
public import Transformer.CapriMilli.Wide.JointPacePrepared
public import Transformer.CapriMilli.Wide.JointPaceSchedule

/-!
# A much wider Capri-Milli, all weights trained together: the limit run from almost every start

The run in which only the last matrix `Down` moves, under the law of the start of the whole network
with one block and one pass (`exists_rate_limit_run`). For almost every start that is prepared
(`JointPacePrepared.lean`), from some step on the loss of all weights is below
`96 exp (-C / 32) + tolerance`, for `C` channels. The bound of the rate depends on the shape and on
the bound of the activation only.

`exists_rate_lastPace_lt` says this for almost every last matrix and fixed other weights. The last
matrix is drawn independently of the others (`initialLaw_eq_zero_of_last`), and whether the other
weights are prepared does not depend on it.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, in the real arithmetic
of `CapriMilli.V3`; the training is chosen here.
-/

@[expose] public section

open Filter MeasureTheory Topology
open Transformer.Capri (Channel Inner)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question)
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape}

/-- The loss of all weights after `step` steps from the start, along a schedule of paces. -/
noncomputable def pacedLoss (activationBound decay rate : ℝ)
    (pace : ℕ → Coordinate (divisionShape shape) → ℝ) (step : ℕ)
    (start : Weights (divisionShape shape)) : ℝ :=
  jointLoss (shape := shape) activationBound decay
    (pacedRun (jointLoss (shape := shape) activationBound decay) rate pace (WithLp.toLp 2 start)
      step)

/-- The loss after a number of steps is continuous in the schedule and the start. -/
theorem continuous_pacedLoss (activationBound decay rate : ℝ) (step : ℕ) :
    Continuous fun pair : (ℕ → Coordinate (divisionShape shape) → ℝ) ×
      Weights (divisionShape shape) => pacedLoss activationBound decay rate pair.1 step pair.2 :=
  (contDiff_jointLoss (shape := shape) activationBound decay (order := 0)).continuous.comp
    ((continuous_pacedRun (contDiff_jointLoss (shape := shape) activationBound decay)
      rate step).comp (continuous_fst.prodMk ((PiLp.continuous_toLp 2 _).comp continuous_snd)))

/-- **From almost every prepared start the limit run ends with a small loss.** -/
theorem exists_rate_limit_run (one_block : shape.layers = 1) (one_pass : shape.passes = 1)
    (room : 97 < (divisionShape shape).width) {activationBound : ℝ}
    (bound_pos : 0 < activationBound) :
    ∃ rateBound > 0, ∀ gap > 0, ∀ size : ℝ, ∀ tolerance > 0, ∃ decayBound > 0,
      ∀ decay, 0 < decay → decay < decayBound → ∀ rate, 0 < rate → rate < rateBound →
      ∀ {variance : Coordinate (divisionShape shape) → NNReal},
      (∀ entry, 0 < variance (lastEntry _ entry)) → ∀ fixed : Coordinate (divisionShape shape) → ℝ,
      ∀ᵐ start ∂initialLaw decays variance fixed, Prepared activationBound gap size start →
        ∀ᶠ step in atTop, pacedLoss activationBound decay rate (fun _ => lastPace _) step start <
          96 * Real.exp (-((divisionShape shape).width / 32)) + tolerance := by
  obtain ⟨rateBound, rateBound_pos, ends⟩ := exists_rate_lastPace_lt one_pass room bound_pos
  refine ⟨rateBound, rateBound_pos, fun gap gap_pos size tolerance tolerance_pos => ?_⟩
  obtain ⟨decayBound, decayBound_pos, reaches⟩ := ends gap gap_pos size tolerance tolerance_pos
  refine ⟨decayBound, decayBound_pos, fun decay decay_pos decay_lt rate rate_pos rate_lt variance
    variance_pos fixed => ?_⟩
  have low (step : ℕ) : MeasurableSet {start : Weights (divisionShape shape) |
      pacedLoss activationBound decay rate (fun _ => lastPace _) step start <
        96 * Real.exp (-((divisionShape shape).width / 32)) + tolerance} :=
    (isOpen_lt ((continuous_pacedLoss activationBound decay rate step).comp
      (continuous_const.prodMk continuous_id)) continuous_const).measurableSet
  have stays_low : MeasurableSet {start : Weights (divisionShape shape) | ∀ᶠ step in atTop,
      pacedLoss activationBound decay rate (fun _ => lastPace _) step start <
        96 * Real.exp (-((divisionShape shape).width / 32)) + tolerance} := by
    simp only [eventually_atTop, Set.ofPred_exists, Set.ofPred_forall]
    exact .iUnion fun first => .iInter fun step => .iInter fun _ => low step
  have late :=
    (isClosed_prepared one_block activationBound gap size).measurableSet.inter stays_low.compl
  have null := initialLaw_eq_zero_of_last variance_pos fixed late fun weights => by
    by_cases some_down : ∃ down, Prepared activationBound gap size (withLast weights down)
    · obtain ⟨first, prepared⟩ := some_down
      filter_upwards [reaches decay decay_pos decay_lt rate rate_pos rate_lt
        (WithLp.toLp 2 (withLast weights first)) _ prepared.apart
        (prepared.reaches one_block one_pass) prepared.othersAtMost] with down small bad
      refine bad.2 ?_
      have again : embedLast (WithLp.toLp 2 (withLast weights first)) down =
          WithLp.toLp 2 (withLast weights down) :=
        embedLast_embedLast (WithLp.toLp 2 weights) first down
      rw [again] at small
      exact small.mono fun step low => by
        rw [pacedLoss, pacedRun_const]
        exact low
    · exact .of_forall fun down bad => some_down ⟨down, bad.1⟩
  rw [ae_iff]
  refine measure_mono_null (fun start failed => ?_) null
  exact Classical.not_imp.1 failed

/-! The witness: the recorded shape with one block, which has `128` channels, and the variance
`1`. -/

example : ∃ rate > 0, ∃ decay > 0, ∀ᵐ start ∂initialLaw decays 1 (0 : Weights oneBlockShape),
    Prepared (shape := oneBlockShape) 6 1 1 start → ∀ᶠ step in atTop,
      pacedLoss (shape := oneBlockShape) 6 decay rate (fun _ => lastPace _) step start <
        96 * Real.exp (-((divisionShape oneBlockShape).width / 32)) + 1 := by
  obtain ⟨rateBound, rateBound_pos, ends⟩ := exists_rate_limit_run (shape := oneBlockShape) rfl rfl
    (by decide) (activationBound := 6) (by norm_num)
  obtain ⟨decayBound, decayBound_pos, reaches⟩ := ends 1 one_pos 1 1 one_pos
  exact ⟨rateBound / 2, half_pos rateBound_pos, decayBound / 2, half_pos decayBound_pos,
    reaches _ (half_pos decayBound_pos) (half_lt_self decayBound_pos) _ (half_pos rateBound_pos)
      (half_lt_self rateBound_pos) (variance := 1) (fun _ => one_pos) 0⟩

end Transformer.CapriMilli.Wide
