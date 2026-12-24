module

public import Transformer.CapriMilli.Wide.JointPace

/-!
# A much wider Capri-Milli, all weights trained together: a schedule of paces

The paces of the weights (`JointPace.lean`) may change from step to step: `pacedRun` follows a
schedule of paces.

* The run depends continuously on the schedule and on the start (`continuous_pacedRun`), so what a
  run with some paces `0` has reached after a fixed number of steps, up to a strict inequality, is
  also reached with all paces positive and small.
* If the weight decay bounds only some of the weights, then below a bound of the rate the loss does
  not rise along a run with any schedule of paces between `0` and `1`, for as long as the other
  weights stay below a bound (`exists_rate_pacedRun_le_or_escapes`).

The schedules are chosen here. The program of `experiments/capri_milli_v3` has one rate for all
weights at every step, with a warmup and a cooldown.
-/

@[expose] public section

open Filter Topology Set Metric
open Transformer.Landscape.SaddleAvoidance

namespace Transformer.CapriMilli.Wide

variable {index : Type*} [Fintype index] {loss : EuclideanSpace ℝ index → ℝ}
  {decayed : index → Bool}

/-- The run along a schedule of paces: step `step` is made at the paces `pace step`. -/
noncomputable def pacedRun (loss : EuclideanSpace ℝ index → ℝ) (rate : ℝ) (pace : ℕ → index → ℝ)
    (start : EuclideanSpace ℝ index) : ℕ → EuclideanSpace ℝ index
  | 0 => start
  | step + 1 => pacedStep loss rate (pace step) (pacedRun loss rate pace start step)

/-- With the same paces at all steps the run repeats one step. -/
theorem pacedRun_const (loss : EuclideanSpace ℝ index → ℝ) (rate : ℝ) (pace : index → ℝ)
    (start : EuclideanSpace ℝ index) (step : ℕ) :
    pacedRun loss rate (fun _ => pace) start step = (pacedStep loss rate pace)^[step] start := by
  induction step with
  | zero => rfl
  | succ step previous => rw [Function.iterate_succ_apply', pacedRun, previous]

/-- The run after `first` steps goes on with the rest of the schedule. -/
theorem pacedRun_add (loss : EuclideanSpace ℝ index → ℝ) (rate : ℝ) (pace : ℕ → index → ℝ)
    (start : EuclideanSpace ℝ index) (first step : ℕ) :
    pacedRun loss rate pace start (first + step) =
      pacedRun loss rate (fun later => pace (first + later)) (pacedRun loss rate pace start first)
        step := by
  induction step with
  | zero => rfl
  | succ step previous => rw [← add_assoc, pacedRun, pacedRun, previous]

/-- Only the paces of the steps that are made matter. -/
theorem pacedRun_congr (loss : EuclideanSpace ℝ index → ℝ) (rate : ℝ) {pace other : ℕ → index → ℝ}
    (start : EuclideanSpace ℝ index) {step : ℕ} (same : ∀ past < step, pace past = other past) :
    pacedRun loss rate pace start step = pacedRun loss rate other start step := by
  induction step with
  | zero => rfl
  | succ step previous =>
    rw [pacedRun, pacedRun, previous fun past before => same past (by omega), same step (by omega)]

/-- A weight whose pace is always `0` stays where it is. -/
theorem pacedRun_of_held (loss : EuclideanSpace ℝ index → ℝ) (rate : ℝ) {pace : ℕ → index → ℝ}
    (start : EuclideanSpace ℝ index) {coordinate : index}
    (held : ∀ step, pace step coordinate = 0) (step : ℕ) :
    pacedRun loss rate pace start step coordinate = start coordinate := by
  induction step with
  | zero => rfl
  | succ step previous =>
    rw [pacedRun, pacedStep]
    simp [held, previous]

/-- **The run is continuous in the schedule and the start together**, after any number of steps. -/
theorem continuous_pacedRun (smooth : ContDiff ℝ 2 loss) (rate : ℝ) (step : ℕ) :
    Continuous fun pair : (ℕ → index → ℝ) × EuclideanSpace ℝ index =>
      pacedRun loss rate pair.1 pair.2 step := by
  have slope : Continuous (gradient loss) := (contDiff_gradient smooth).continuous
  induction step with
  | zero => exact continuous_snd
  | succ step previous =>
    simp only [pacedRun]
    refine (PiLp.continuous_toLp 2 _).comp (continuous_pi fun coordinate => ?_)
    have speed : Continuous fun pair : (ℕ → index → ℝ) × EuclideanSpace ℝ index =>
        pair.1 step coordinate := by fun_prop
    exact ((PiLp.continuous_apply 2 (fun _ : index => ℝ) coordinate).comp previous).sub
      ((continuous_const.mul speed).mul
        ((PiLp.continuous_apply 2 (fun _ : index => ℝ) coordinate).comp (slope.comp previous)))

/-- **The loss does not rise until an undecayed weight escapes.** The loss is not negative and
bounds a multiple of the square of every decayed weight. For every level and every `bound` there is
a bound of the rate for all schedules of paces between `0` and `1`: along the run from a start with
a loss at most `level`, at every step the loss is at most that of the start, or some undecayed
weight has passed `bound` in size by then. -/
theorem exists_rate_pacedRun_le_or_escapes (smooth : ContDiff ℝ 2 loss)
    (nonneg : ∀ point, 0 ≤ loss point) {pull : ℝ} (pull_pos : 0 < pull)
    (pulls : ∀ point coordinate, decayed coordinate → pull * point coordinate ^ 2 ≤ loss point)
    (level bound : ℝ) :
    ∃ rateBound > 0, ∀ rate, 0 ≤ rate → rate < rateBound → ∀ pace : ℕ → index → ℝ,
      (∀ step coordinate, 0 ≤ pace step coordinate ∧ pace step coordinate ≤ 1) →
      ∀ start, loss start ≤ level → ∀ step,
        (∃ past ≤ step, ∃ coordinate, ¬ decayed coordinate ∧
          bound < |pacedRun loss rate pace start past coordinate|) ∨
        loss (pacedRun loss rate pace start step) ≤ loss start := by
  obtain ⟨rateBound, rateBound_pos, lowers⟩ := exists_rate_pacedStep_le
    (contDiff_guarded smooth decayed bound)
    (isCompact_guarded_le smooth nonneg pull_pos pulls bound level)
  refine ⟨rateBound, rateBound_pos, fun rate rate_nonneg rate_lt pace pace_mem start below step =>
    or_iff_not_imp_left.2 fun free => ?_⟩
  push Not at free
  have same (past : ℕ) (before : past ≤ step) :=
    guarded_eventuallyEq (loss := loss) (decayed := decayed) (bound := bound)
      fun coordinate decays => free past before coordinate decays
  have reached : ∀ past ≤ step, loss (pacedRun loss rate pace start past) ≤ loss start := by
    intro past before
    induction past with
    | zero => exact le_rfl
    | succ past previous =>
      have earlier := previous (Nat.le_of_succ_le before)
      have here := same past (Nat.le_of_succ_le before)
      have next := same (past + 1) before
      set point := pacedRun loss rate pace start past
      have step_eq : pacedStep (guarded loss decayed bound) rate (pace past) point =
          pacedStep loss rate (pace past) point := by
        simp only [pacedStep, here.gradient_eq]
      have lower := lowers rate rate_nonneg rate_lt (pace past) (pace_mem past) point
        (here.self_of_nhds.trans_le (earlier.trans below))
      rw [step_eq, here.self_of_nhds] at lower
      exact (next.self_of_nhds.symm.trans_le lower).trans earlier
  exact reached step le_rfl

/-! The witnesses: two weights, of which the first is decayed, and the loss `x₀²`. -/

private theorem contDiff_first : ContDiff ℝ 2 fun point : EuclideanSpace ℝ (Fin 2) => point 0 ^ 2 :=
  (PiLp.proj (𝕜 := ℝ) 2 (fun _ : Fin 2 => ℝ) 0).contDiff.pow 2

example := continuous_pacedRun contDiff_first (1 / 4) 3

example := pacedRun_congr (fun point : EuclideanSpace ℝ (Fin 2) => point 0 ^ 2) (1 / 4)
  (pace := fun _ => 1) (other := fun step => if step < 5 then 1 else 0) 0 (step := 5)
  fun _ before => (ite_eq_left before).symm

example := pacedRun_of_held (fun point : EuclideanSpace ℝ (Fin 2) => point 0 ^ 2) (1 / 4)
  (pace := 0) 0 (coordinate := 1) (fun _ => rfl) 5

example := exists_rate_pacedRun_le_or_escapes (decayed := fun coordinate => coordinate = 0)
  contDiff_first (fun point => sq_nonneg _) one_pos
  (fun point coordinate decays => by simp_all) 1 1

end Transformer.CapriMilli.Wide
