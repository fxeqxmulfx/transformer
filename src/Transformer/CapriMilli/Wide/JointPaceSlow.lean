module

public import Transformer.CapriMilli.Wide.JointPaceLimit
public import Transformer.CapriMilli.Wide.JointPaceNear

/-!
# A much wider Capri-Milli, all weights trained together: schedules that are slow at first

`SlowAtFirst paceBound last` are the schedules of paces in which, at the steps before `last`, the
last matrix `Down` has the pace `1` and every other weight a pace between `0` and `paceBound`. From
the step `last` on the paces are any numbers between `0` and `1`. So all weights may train at every
step, and from `last` on at one common rate.

`exists_pace_of_lastPace`: if the run in which `Down` alone moves brings the loss of all weights
below a threshold from the step `first` on, for most starts, then for every later step `last` there
is a `paceBound` with which all schedules that are slow at first do so from `first` to `last`, for
nearly as many starts. The bound comes from continuity (`JointPaceNear.lean`) and is not computed.

The schedules are chosen here. The program of `experiments/capri_milli_v3` has one rate for all
weights at every step.
-/

@[expose] public section

open MeasureTheory Metric
open Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Wide

variable {shape : Shape}

/-- The schedules in which, before the step `last`, the last matrix moves at the full rate and every
other weight at no more than `paceBound` times the rate. From `last` on all rates up to the full one
are allowed. -/
structure SlowAtFirst (paceBound : ℝ) (last : ℕ) (pace : ℕ → Coordinate shape → ℝ) : Prop where
  own : ∀ step < last, ∀ entry, pace step (lastEntry shape entry) = 1
  slow : ∀ step < last, ∀ coordinate ∉ Set.range (lastEntry shape),
    0 ≤ pace step coordinate ∧ pace step coordinate ≤ paceBound
  rest : ∀ step ≥ last, ∀ coordinate, 0 ≤ pace step coordinate ∧ pace step coordinate ≤ 1

/-- A schedule for the first `last` steps, continued with the pace of the last matrix alone. -/
def continued {last : ℕ} (pace : Fin last → Coordinate shape → ℝ) (step : ℕ) :
    Coordinate shape → ℝ :=
  if early : step < last then pace ⟨step, early⟩ else lastPace shape

/-- **What the run of the last matrix alone reaches for most starts, all schedules reach that are
slow enough at first.** The bound of the paces depends on the number `last` of the steps at which
they have to be slow. -/
theorem exists_pace_of_lastPace (activationBound decay rate threshold : ℝ)
    {law : Measure (Weights (divisionShape shape))} [IsFiniteMeasure law] {first last : ℕ}
    {chance : ENNReal} (reached : law {start | ∀ step ≥ first, pacedLoss activationBound decay rate
      (fun _ => lastPace _) step start < threshold}ᶜ < chance) :
    ∃ paceBound > 0, paceBound ≤ 1 ∧ law {start | ∀ pace, SlowAtFirst paceBound last pace →
      ∀ step ≥ first, step ≤ last →
        pacedLoss activationBound decay rate pace step start < threshold}ᶜ ≤ chance := by
  set center : Fin last → Coordinate (divisionShape shape) → ℝ := fun _ => lastPace _
  have center_eq : continued center = fun _ => lastPace _ := by
    funext step
    rw [continued]
    split_ifs <;> rfl
  have continuous := continuous_pacedLoss (shape := shape) activationBound decay rate
  have extends_continuous : Continuous fun pair : (Fin last → Coordinate (divisionShape shape) →
      ℝ) × Weights (divisionShape shape) => (continued pair.1, pair.2) := by
    refine Continuous.prodMk (continuous_pi fun step => ?_) continuous_snd
    simp only [continued]
    split_ifs <;> fun_prop
  let value (step : ℕ) (pair : (Fin last → Coordinate (divisionShape shape) → ℝ) ×
      Weights (divisionShape shape)) : ℝ :=
    pacedLoss activationBound decay rate (continued pair.1) step pair.2
  have value_continuous (step : ℕ) : Continuous (value step) := by
    have both := (continuous step).comp extends_continuous
    exact both
  have window : law {start | ∀ step ∈ Finset.Icc first last, value step (center, start) <
      threshold}ᶜ < chance := by
    refine (measure_mono fun start => mt fun below step chosen => ?_).trans_lt reached
    change pacedLoss activationBound decay rate (continued center) step start < threshold
    rw [center_eq]
    exact below step (Finset.mem_Icc.1 chosen).1
  obtain ⟨radius, radius_pos, near⟩ := exists_radius_measure_compl_lt value_continuous center
    threshold (Finset.Icc first last) window
  refine ⟨min radius 1, lt_min radius_pos one_pos, min_le_right _ _, ?_⟩
  refine (measure_mono fun start => mt fun below pace slow step late early => ?_).trans near.le
  have member : (fun past : Fin last => pace past) ∈ closedBall center radius := by
    refine mem_closedBall.2 ((dist_pi_le_iff radius_pos.le).2 fun past =>
      (dist_pi_le_iff radius_pos.le).2 fun coordinate => ?_)
    change dist (pace past coordinate) (lastPace _ coordinate) ≤ radius
    by_cases inside : coordinate ∈ Set.range (lastEntry (divisionShape shape))
    · obtain ⟨entry, rfl⟩ := inside
      rw [slow.own past past.isLt, lastPace_lastEntry, dist_self]
      exact radius_pos.le
    · have pace_mem := slow.slow past past.isLt coordinate inside
      rw [lastPace_of_notMem inside, dist_zero_right, Real.norm_of_nonneg pace_mem.1]
      exact pace_mem.2.trans (min_le_left _ _)
  have low : pacedLoss activationBound decay rate (continued fun past : Fin last => pace past) step
      start < threshold := below _ member step (Finset.mem_Icc.2 ⟨late, early⟩)
  rw [pacedLoss] at low ⊢
  rwa [pacedRun_congr (other := continued fun past : Fin last => pace past) _ _ _
    fun past before => by rw [continued, dite_eq_left_of_eq_true (eq_true (before.trans_le early))]]

/-! The witnesses: a schedule in which all weights have the pace `1 / 2` for three steps, the last
matrix excepted, and the pace `1` after that; and the threshold `1` at a law without mass. -/

example : SlowAtFirst (shape := divisionShape oneBlockShape) (1 / 2) 3 fun step coordinate =>
    if step < 3 then max (1 / 2) (lastPace _ coordinate) else 1 where
  own step early entry := by
    rw [ite_eq_left early, lastPace_lastEntry]
    norm_num
  slow step early coordinate outside := by
    rw [ite_eq_left early, lastPace_of_notMem outside]
    norm_num
  rest step late coordinate := by
    rw [ite_eq_right (not_lt.2 late)]
    norm_num

example := exists_pace_of_lastPace (shape := oneBlockShape) 6 1 1 1 (law := 0) (first := 2)
  (last := 5) (chance := 1) (by simp)

end Transformer.CapriMilli.Wide
