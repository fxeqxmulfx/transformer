module

public import Transformer.CapriMilli.Wide.JointPaceSchedule
public import Transformer.CapriMilli.Wide.JointRateDescent

/-!
# A much wider Capri-Milli at one learning rate: gradient descent near its start

Gradient descent on all weights, for a loss that bounds the decayed weights only. Each weight may
move at its own pace between `0` and `1` times the rate, by any schedule, and the rate may change
from step to step (`ratedRun`). With all paces `1` and one rate it is plain gradient descent.

* Below a bound of the rate every step from a point with undecayed weights of at most `bound` lowers
  the loss by half the rate times the paced squares of the gradient (`exists_rate_lowers`).
* After the time `t`, the sum of the rates of the steps made, the run is within `√(2 t E₀)` of its
  start, for the loss `E₀` there. So no undecayed weight can pass a bound in a time that is short
  for this bound (`near_of_lowers`).

In `JointRateFall.lean` the time is a fixed number divided by the number of units, and one bound
does for all steps. In `JointFallRates.lean` the bound grows with the time, and the rate falls.
-/

@[expose] public section

namespace Transformer.CapriMilli.Wide

variable {index : Type*} [Fintype index] {loss : EuclideanSpace ℝ index → ℝ}
  {decayed : index → Bool}

/-- The squares of the numbers of a gradient, each times the pace of its weight. -/
def pacedSquares (pace : index → ℝ) (slope : EuclideanSpace ℝ index) : ℝ :=
  ∑ coordinate, pace coordinate * slope coordinate ^ 2

theorem pacedSquares_nonneg {pace : index → ℝ} (pace_nonneg : ∀ coordinate, 0 ≤ pace coordinate)
    (slope : EuclideanSpace ℝ index) : 0 ≤ pacedSquares pace slope :=
  Finset.sum_nonneg fun coordinate _ => mul_nonneg (pace_nonneg coordinate) (sq_nonneg _)

/-- A step is at most as long as the rate times the root of the paced squares. -/
theorem norm_pacedStep_sub_le {rate : ℝ} (rate_nonneg : 0 ≤ rate) {pace : index → ℝ}
    (pace_mem : ∀ coordinate, 0 ≤ pace coordinate ∧ pace coordinate ≤ 1)
    (point : EuclideanSpace ℝ index) :
    ‖pacedStep loss rate pace point - point‖ ≤
      rate * √(pacedSquares pace (gradient loss point)) := by
  refine le_of_sq_le_sq ?_ (by positivity)
  rw [mul_pow, Real.sq_sqrt (pacedSquares_nonneg (fun other => (pace_mem other).1) _),
    EuclideanSpace.real_norm_sq_eq, pacedSquares, Finset.mul_sum]
  refine Finset.sum_le_sum fun coordinate _ => ?_
  have moved : (pacedStep loss rate pace point - point) coordinate =
      -(rate * pace coordinate * gradient loss point coordinate) := by simp [pacedStep]
  rw [moved, neg_sq, mul_pow, mul_pow, mul_assoc]
  have slower : pace coordinate ^ 2 ≤ pace coordinate := by nlinarith [pace_mem coordinate]
  gcongr

/-- **Every step lowers the loss as long as the undecayed weights are bounded.** -/
theorem exists_rate_lowers (smooth : ContDiff ℝ 2 loss) (nonneg : ∀ point, 0 ≤ loss point)
    {pull : ℝ} (pull_pos : 0 < pull)
    (pulls : ∀ point coordinate, decayed coordinate → pull * point coordinate ^ 2 ≤ loss point)
    (level bound : ℝ) :
    ∃ rateBound > 0, ∀ rate, 0 ≤ rate → rate < rateBound → ∀ pace : index → ℝ,
      (∀ coordinate, 0 ≤ pace coordinate ∧ pace coordinate ≤ 1) → ∀ point, loss point ≤ level →
      (∀ coordinate, ¬ decayed coordinate → |point coordinate| ≤ bound) →
        loss (pacedStep loss rate pace point) + rate / 2 * pacedSquares pace (gradient loss point) ≤
          loss point := by
  obtain ⟨rateBound, rateBound_pos, lowers⟩ := exists_rate_pacedStep_add_le
    (contDiff_guarded smooth decayed bound)
    (isCompact_guarded_le smooth nonneg pull_pos pulls bound level)
  refine ⟨rateBound, rateBound_pos, fun rate rate_nonneg rate_lt pace pace_mem point below
    inside => ?_⟩
  have same := guarded_eventuallyEq (loss := loss) (decayed := decayed) (bound := bound) inside
  have lower := lowers rate rate_nonneg rate_lt pace pace_mem point
    (same.self_of_nhds.trans_le below)
  have step_eq : pacedStep (guarded loss decayed bound) rate pace point =
      pacedStep loss rate pace point := by simp only [pacedStep, same.gradient_eq]
  rw [same.gradient_eq, step_eq, same.self_of_nhds] at lower
  refine le_trans (add_le_add_left ?_ _) lower
  refine le_add_of_nonneg_right (Finset.sum_nonneg fun coordinate _ => ?_)
  split_ifs
  exacts [le_rfl, guard_nonneg _ _]

/-- The run in which step `step` is made at the rate `rates step` times the paces `pace step`. -/
noncomputable def ratedRun (loss : EuclideanSpace ℝ index → ℝ) (rates : ℕ → ℝ)
    (pace : ℕ → index → ℝ) (start : EuclideanSpace ℝ index) : ℕ → EuclideanSpace ℝ index
  | 0 => start
  | step + 1 => pacedStep loss (rates step) (pace step) (ratedRun loss rates pace start step)

/-- At one rate it is the run along the schedule of the paces. -/
theorem ratedRun_const (loss : EuclideanSpace ℝ index → ℝ) (rate : ℝ) (pace : ℕ → index → ℝ)
    (start : EuclideanSpace ℝ index) :
    ratedRun loss (fun _ => rate) pace start = pacedRun loss rate pace start := by
  funext step
  induction step with
  | zero => rfl
  | succ step previous => rw [ratedRun, pacedRun, previous]

/-- **The run stays near its start for as long as the bound of the undecayed weights leaves room**,
and every step lowers the loss. At step `step` the loss falls wherever the undecayed weights are at
most `bound step`; the rates are such that no weight can have come that far by then. -/
theorem near_of_lowers (nonneg : ∀ point, 0 ≤ loss point) {level size : ℝ} {rates bound : ℕ → ℝ}
    (rates_nonneg : ∀ step, 0 ≤ rates step) {last : ℕ}
    (lowers : ∀ step < last, ∀ pace : index → ℝ,
      (∀ coordinate, 0 ≤ pace coordinate ∧ pace coordinate ≤ 1) →
      ∀ point, loss point ≤ level →
      (∀ coordinate, ¬ decayed coordinate → |point coordinate| ≤ bound step) →
        loss (pacedStep loss (rates step) pace point) +
          rates step / 2 * pacedSquares pace (gradient loss point) ≤ loss point)
    {pace : ℕ → index → ℝ}
    (pace_mem : ∀ step coordinate, 0 ≤ pace step coordinate ∧ pace step coordinate ≤ 1)
    {start : EuclideanSpace ℝ index} (below : loss start ≤ level)
    (inside : ∀ coordinate, ¬ decayed coordinate → |start coordinate| ≤ size)
    (room : ∀ step < last, size + √(2 * elapsed rates step * level) ≤ bound step) :
    (∀ step ≤ last, loss (ratedRun loss rates pace start step) ≤ loss start ∧
        ‖ratedRun loss rates pace start step - start‖ ^ 2 ≤ 2 * elapsed rates step * level) ∧
      ∀ step < last, loss (ratedRun loss rates pace start (step + 1)) + rates step / 2 *
        pacedSquares (pace step) (gradient loss (ratedRun loss rates pace start step)) ≤
          loss (ratedRun loss rates pace start step) := by
  set run := ratedRun loss rates pace start with run_eq
  have next (step : ℕ) : run (step + 1) = pacedStep loss (rates step) (pace step) (run step) := rfl
  have near (count : ℕ) (lowered : ∀ step < count, loss (run (step + 1)) +
      rates step / 2 * pacedSquares (pace step) (gradient loss (run step)) ≤ loss (run step))
      (step : ℕ) (before : step ≤ count) : loss (run step) ≤ loss start ∧
        ‖run step - start‖ ^ 2 ≤ 2 * elapsed rates step * level := by
    obtain ⟨lower, close⟩ := norm_sub_sq_le_of_descent (run := run)
      (energy := fun step => loss (run step))
      (slope := fun step => √(pacedSquares (pace step) (gradient loss (run step)))) rates_nonneg
      (fun step _ => norm_pacedStep_sub_le (rates_nonneg step) (pace_mem step) (run step))
      (fun step inside => by
        rw [Real.sq_sqrt (pacedSquares_nonneg (fun other => (pace_mem step other).1) _)]
        exact lowered step inside) step before
    refine ⟨lower, close.trans ?_⟩
    have := elapsed_nonneg rates_nonneg step
    have : loss (run 0) - loss (run step) ≤ level :=
      (sub_le_self _ (nonneg _)).trans below
    gcongr
  have all : ∀ count ≤ last, ∀ step < count, loss (run (step + 1)) +
      rates step / 2 * pacedSquares (pace step) (gradient loss (run step)) ≤ loss (run step) := by
    intro count
    induction count with
    | zero => exact fun _ step absurd_step => absurd absurd_step (Nat.not_lt_zero step)
    | succ count previous =>
      intro before step earlier
      have lowered := previous (Nat.le_of_succ_le before)
      rcases Nat.lt_succ_iff_lt_or_eq.1 earlier with old | rfl
      · exact lowered step old
      · obtain ⟨lower, close⟩ := near step lowered step le_rfl
        rw [next]
        refine lowers _ before _ (pace_mem step) _ (lower.trans below)
          fun coordinate undecayed => ?_
        have moved := (PiLp.norm_apply_le (run step - start) coordinate).trans
          (Real.le_sqrt_of_sq_le close)
        rw [PiLp.sub_apply, Real.norm_eq_abs] at moved
        have := abs_sub_abs_le_abs_sub (run step coordinate) (start coordinate)
        linarith [inside coordinate undecayed, room step before]
  exact ⟨near last (all last le_rfl), all last le_rfl⟩

/-! The witnesses: two weights of which the first is decayed, the loss `x₀²`, and the zero start at
the rate `0`. -/

example := exists_rate_lowers (loss := fun point : EuclideanSpace ℝ (Fin 2) => point 0 ^ 2)
  (decayed := fun coordinate => coordinate = 0)
  ((PiLp.proj (𝕜 := ℝ) 2 (fun _ : Fin 2 => ℝ) 0).contDiff.pow 2) (fun _ => sq_nonneg _) one_pos
  (fun point coordinate decays => by simp_all) 1 1

example := near_of_lowers (loss := fun point : EuclideanSpace ℝ (Fin 2) => point 0 ^ 2)
  (decayed := fun coordinate => coordinate = 0) (fun _ => sq_nonneg _) (level := 1)
  (rates := fun _ => 0) (bound := fun _ => 1) (fun _ => le_rfl) (last := 3)
  (fun _ _ pace _ point _ _ => by simp [pacedStep]) (pace := fun _ => 1) (by simp)
  (start := 0) (by simp) (size := 1) (by simp) (by simp)

end Transformer.CapriMilli.Wide
