module

public import Transformer.CapriMilli.Wide.JointPaceSchedule
public import Transformer.CapriMilli.Wide.JointRateDescent

/-!
# A much wider Capri-Milli at one learning rate: gradient descent near its start

Plain gradient descent on all weights at one rate, for a loss that bounds the decayed weights only.

* Below a bound of the rate every step from a point with undecayed weights of at most `bound` lowers
  the loss by half the rate times the squared length of the gradient (`exists_rate_lowers`).
* In a time `k r` in which `2 k r` times the loss at the start is at most `1`, no weight moves by
  more than `1`, so no undecayed weight reaches the bound, and the run stays within
  `√(2 k r E₀)` of its start (`near_of_lowers`).

The time is what the width controls: in `JointRateRun.lean` it is a fixed number divided by the
number of units.
-/

@[expose] public section

open Transformer.Landscape.SaddleAvoidance

namespace Transformer.CapriMilli.Wide

variable {index : Type*} [Fintype index] {loss : EuclideanSpace ℝ index → ℝ}
  {decayed : index → Bool}

/-- **Every step lowers the loss as long as the undecayed weights are bounded.** -/
theorem exists_rate_lowers (smooth : ContDiff ℝ 2 loss) (nonneg : ∀ point, 0 ≤ loss point)
    {pull : ℝ} (pull_pos : 0 < pull)
    (pulls : ∀ point coordinate, decayed coordinate → pull * point coordinate ^ 2 ≤ loss point)
    (level bound : ℝ) :
    ∃ rateBound > 0, ∀ rate, 0 ≤ rate → rate < rateBound → ∀ point, loss point ≤ level →
      (∀ coordinate, ¬ decayed coordinate → |point coordinate| ≤ bound) →
        loss (gradientStep loss rate point) + rate / 2 * ‖gradient loss point‖ ^ 2 ≤
          loss point := by
  obtain ⟨rateBound, rateBound_pos, lowers⟩ := exists_rate_pacedStep_add_le
    (contDiff_guarded smooth decayed bound)
    (isCompact_guarded_le smooth nonneg pull_pos pulls bound level)
  refine ⟨rateBound, rateBound_pos, fun rate rate_nonneg rate_lt point below inside => ?_⟩
  have same := guarded_eventuallyEq (loss := loss) (decayed := decayed) (bound := bound) inside
  have lower := lowers rate rate_nonneg rate_lt 1 (fun _ => by simp) point
    (same.self_of_nhds.trans_le below)
  have squares : ∑ coordinate, (1 : index → ℝ) coordinate *
      gradient (guarded loss decayed bound) point coordinate ^ 2 = ‖gradient loss point‖ ^ 2 := by
    rw [EuclideanSpace.real_norm_sq_eq, same.gradient_eq]
    simp
  have step_eq : pacedStep (guarded loss decayed bound) rate 1 point =
      gradientStep loss rate point := by
    rw [pacedStep_one]
    simp only [gradientStep, same.gradient_eq]
  rw [squares, step_eq, same.self_of_nhds] at lower
  refine le_trans (add_le_add_left ?_ _) lower
  refine le_add_of_nonneg_right (Finset.sum_nonneg fun coordinate _ => ?_)
  split_ifs
  exacts [le_rfl, guard_nonneg _ _]

/-- **In a short time the run stays near its start**, and every step lowers the loss. -/
theorem near_of_lowers (nonneg : ∀ point, 0 ≤ loss point) {level rate : ℝ}
    (rate_nonneg : 0 ≤ rate)
    (lowers : ∀ point, loss point ≤ level →
      (∀ coordinate, ¬ decayed coordinate → |point coordinate| ≤ 2) →
        loss (gradientStep loss rate point) + rate / 2 * ‖gradient loss point‖ ^ 2 ≤ loss point)
    {start : EuclideanSpace ℝ index} (below : loss start ≤ level)
    (inside : ∀ coordinate, ¬ decayed coordinate → |start coordinate| ≤ 1) {last : ℕ}
    (short : 2 * (last * rate) * level ≤ 1) :
    (∀ step ≤ last, loss ((gradientStep loss rate)^[step] start) ≤ loss start ∧
        ‖(gradientStep loss rate)^[step] start - start‖ ^ 2 ≤ 2 * (step * rate) * level) ∧
      ∀ step < last, loss ((gradientStep loss rate)^[step + 1] start) +
        rate / 2 * ‖gradient loss ((gradientStep loss rate)^[step] start)‖ ^ 2 ≤
          loss ((gradientStep loss rate)^[step] start) := by
  set run : ℕ → EuclideanSpace ℝ index := fun step => (gradientStep loss rate)^[step] start
    with run_eq
  have level_nonneg : 0 ≤ level := (nonneg start).trans below
  have next (step : ℕ) : run (step + 1) = gradientStep loss rate (run step) :=
    Function.iterate_succ_apply' _ _ _
  have moves (step : ℕ) : ‖run (step + 1) - run step‖ ≤ rate * ‖gradient loss (run step)‖ := by
    rw [next, gradientStep, sub_sub_cancel_left, norm_neg, norm_smul,
      Real.norm_of_nonneg rate_nonneg]
  have near (count : ℕ) (lowered : ∀ step < count, loss (run (step + 1)) +
      rate / 2 * ‖gradient loss (run step)‖ ^ 2 ≤ loss (run step)) (step : ℕ)
      (before : step ≤ count) : loss (run step) ≤ loss start ∧
        ‖run step - start‖ ^ 2 ≤ 2 * (step * rate) * level := by
    obtain ⟨lower, close⟩ := norm_sub_sq_le_of_descent (energy := fun step => loss (run step))
      rate_nonneg (fun step _ => moves step) lowered step before
    refine ⟨lower, close.trans ?_⟩
    have : loss (run 0) - loss (run step) ≤ level :=
      (sub_le_self _ (nonneg _)).trans below
    gcongr
  have all : ∀ count ≤ last, ∀ step < count, loss (run (step + 1)) +
      rate / 2 * ‖gradient loss (run step)‖ ^ 2 ≤ loss (run step) := by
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
        refine lowers _ (lower.trans below) fun coordinate undecayed => ?_
        have total : ‖run step - start‖ ≤ 1 := by
          refine (sq_le_one_iff₀ (norm_nonneg _)).1 (close.trans (le_trans ?_ short))
          have : (step : ℝ) ≤ last := by exact_mod_cast Nat.le_of_succ_le before
          gcongr
        have moved := (PiLp.norm_apply_le (run step - start) coordinate).trans total
        rw [PiLp.sub_apply, Real.norm_eq_abs] at moved
        have := abs_sub_abs_le_abs_sub (run step coordinate) (start coordinate)
        linarith [inside coordinate undecayed]
  exact ⟨near last (all last le_rfl), all last le_rfl⟩

/-! The witnesses: two weights of which the first is decayed, the loss `x₀²`, and the zero start at
the rate `0`. -/

example := exists_rate_lowers (loss := fun point : EuclideanSpace ℝ (Fin 2) => point 0 ^ 2)
  (decayed := fun coordinate => coordinate = 0)
  ((PiLp.proj (𝕜 := ℝ) 2 (fun _ : Fin 2 => ℝ) 0).contDiff.pow 2) (fun _ => sq_nonneg _) one_pos
  (fun point coordinate decays => by simp_all) 1 1

example := near_of_lowers (loss := fun point : EuclideanSpace ℝ (Fin 2) => point 0 ^ 2)
  (decayed := fun coordinate => coordinate = 0) (fun _ => sq_nonneg _) (level := 1) (rate := 0)
  le_rfl (fun point _ _ => by simp [gradientStep]) (start := 0) (by simp) (by simp) (last := 3)
  (by norm_num)

end Transformer.CapriMilli.Wide
