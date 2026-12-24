module

public import Transformer.CapriMilli.Wide.JointBlocksRun
public import Transformer.CapriMilli.Wide.JointPaceNear

/-!
# A much wider Capri-Milli, all weights trained together: from frozen weights to slow ones

`SlowOthers paceBound pace`: at every step of a stage the matrix `Down` of the block of the stage
has the pace `1`, and every other weight of the network any pace between `0` and `paceBound`. The
paces may change from step to step.

`exists_paceBound`: if the training block by block, in which all other weights are frozen, ends in
an open set of weights for most draws, then for some `paceBound > 0` every training with slow other
weights ends there too, for nearly as many draws and for all these schedules of paces at once. The
training is a continuous function of the finitely many paces that it uses
(`continuous_releasedRun`), and the bound comes from compactness (`JointPaceNear.lean`). It depends
on the timetable and is not computed.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, in the real arithmetic
of `CapriMilli.V3`. The paces are chosen here; the program has one rate for all weights.
-/

@[expose] public section

open MeasureTheory Metric
open Transformer.Capri (Layer)
open Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Wide

variable {shape : Shape}

/-- At each step of a stage `Down` of its block moves at the full rate and every other weight at a
pace between `0` and `paceBound`. -/
structure SlowOthers (paceBound : ℝ) (pace : ℕ → ℕ → Coordinate shape → ℝ) : Prop where
  own : ∀ (block : Layer shape.toShape) step input output,
    pace block.val step (.down block input output) = 1
  slow : ∀ stage step coordinate,
    (∀ block input output, coordinate = .down block input output → block.val ≠ stage) →
      0 ≤ pace stage step coordinate ∧ pace stage step coordinate ≤ paceBound

/-- There are such schedules in which every weight moves at every step: those in which the other
weights have the pace `paceBound`. -/
theorem slowOthers_even {paceBound : ℝ} (positive : 0 < paceBound) :
    SlowOthers (shape := shape) paceBound fun stage _ coordinate =>
      paceBound + (1 - paceBound) * stagePace stage coordinate where
  own block step input output := by
    have full : stagePace block.val (Coordinate.down (shape := shape) block input output) = 1 :=
      ite_eq_left rfl
    rw [full]
    ring
  slow stage step coordinate other := by
    have still : stagePace stage coordinate = 0 := by
      cases coordinate with
      | down block input output => exact ite_eq_right (other block input output rfl)
      | _ => rfl
    rw [still, mul_zero, add_zero]
    exact ⟨positive.le, le_rfl⟩

/-- Paces for the first `most` steps of the first `last` stages, continued with the pace of the
matrix `Down` of the stage alone. -/
def staged {last most : ℕ} (pace : Fin last → Fin most → Coordinate shape → ℝ)
    (stage step : ℕ) : Coordinate shape → ℝ :=
  if inside : stage < last ∧ step < most then pace ⟨stage, inside.1⟩ ⟨step, inside.2⟩
  else stagePace stage

theorem continuous_staged {last most : ℕ} :
    Continuous (staged : (Fin last → Fin most → Coordinate shape → ℝ) → _) := by
  refine continuous_pi fun stage => continuous_pi fun step => ?_
  unfold staged
  split_ifs <;> fun_prop

/-- **What the training of one matrix at a time reaches for most draws, every training reaches in
which the other weights are slow enough.** -/
theorem exists_paceBound (activationBound : ℝ) (plan : Timetable) (last : ℕ)
    {region : Set (Weights (divisionShape shape))} (region_open : IsOpen region)
    {law : Measure (Weights (divisionShape shape))} [IsFiniteMeasure law] {chance : ENNReal}
    (reached : law {draw | frozenState activationBound plan draw last ∈ region}ᶜ < chance) :
    ∃ paceBound > 0, paceBound ≤ 1 ∧ law {draw | ∀ pace, SlowOthers paceBound pace →
      releasedRun activationBound plan pace draw last ∈ region}ᶜ < chance := by
  set most := (Finset.range last).sup plan.steps with most_eq
  set center : Fin last → Fin most → Coordinate (divisionShape shape) → ℝ :=
    fun stage _ => stagePace stage
  have center_eq : staged center = fun stage _ => stagePace stage := by
    funext stage step
    rw [staged]
    split_ifs <;> rfl
  have continuous : Continuous fun pair : (Fin last → Fin most →
      Coordinate (divisionShape shape) → ℝ) × Weights (divisionShape shape) =>
        releasedRun activationBound plan (staged pair.1) pair.2 last :=
    (continuous_releasedRun activationBound plan last).comp
      ((continuous_staged.comp continuous_fst).prodMk continuous_snd)
  obtain ⟨radius, radius_pos, near⟩ := exists_radius_measure_open
    (region_open.preimage continuous) center (law := law) (chance := chance) (by
      refine (measure_mono fun draw => mt fun ends => ?_).trans_lt reached
      change releasedRun activationBound plan (staged center) draw last ∈ region
      rwa [center_eq])
  refine ⟨min radius 1, lt_min radius_pos one_pos, min_le_right _ _,
    (measure_mono fun draw => mt fun ends pace slow => ?_).trans_lt near⟩
  have member : (fun (stage : Fin last) (step : Fin most) => pace stage step) ∈
      closedBall center radius := by
    refine mem_closedBall.2 ((dist_pi_le_iff radius_pos.le).2 fun stage =>
      (dist_pi_le_iff radius_pos.le).2 fun step => (dist_pi_le_iff radius_pos.le).2
        fun coordinate => ?_)
    change dist (pace stage step coordinate) (stagePace stage coordinate) ≤ radius
    by_cases own : ∀ block input output, coordinate = .down block input output →
        block.val ≠ stage
    · have still : stagePace (stage : ℕ) coordinate = 0 := by
        cases coordinate with
        | down block input output => exact ite_eq_right (own block input output rfl)
        | _ => rfl
      have bounds := slow.slow stage step coordinate own
      rw [still, dist_zero_right, Real.norm_of_nonneg bounds.1]
      exact bounds.2.trans (min_le_left _ _)
    · push Not at own
      obtain ⟨block, input, output, rfl, same⟩ := own
      have full : stagePace (stage : ℕ) (Coordinate.down block input output) = 1 :=
        ite_eq_left same
      rw [full, ← same, slow.own, dist_self]
      exact radius_pos.le
  have low : releasedRun activationBound plan
      (staged fun (stage : Fin last) (step : Fin most) => pace stage step) draw last ∈ region :=
    ends _ member
  rwa [releasedRun_congr activationBound (plan := plan) (other := plan) rfl
    (replaced := staged fun (stage : Fin last) (step : Fin most) => pace stage step) draw
    (fun _ _ => rfl) (fun _ _ => rfl) fun past early _ step before => by
      have inside : step < most :=
        before.trans_le (Finset.le_sup (f := plan.steps) (Finset.mem_range.2 early))
      rw [staged, dite_eq_left ⟨early, inside⟩]]

/-! The witnesses: the pace `1 / 2` of the other weights, and the open set of all weights. -/

example := slowOthers_even (shape := trainedShape) (paceBound := 1 / 2) (by norm_num)

example := exists_paceBound (shape := trainedShape) 6 ⟨1, fun _ => 1, fun _ => 2⟩ 4 isOpen_univ
  (law := Measure.dirac 0) (chance := 1) (by simp)

end Transformer.CapriMilli.Wide
