module

public import Transformer.Landscape.SaddleAvoidance.LocalInequality
public import Transformer.Landscape.SaddleAvoidance.SublevelConvergence
public import Mathlib.Analysis.SpecialFunctions.SmoothTransition

/-!
# A much wider Capri-Milli, all weights trained together: a guard on the undecayed weights

The weight decay keeps the table and the matrices bounded below any level of the loss, but nothing
keeps the offsets and the gains bounded, so the sets below a level are not compact and the theorems
of `Landscape.SaddleAvoidance` do not apply. `guarded` adds to the loss a smooth term that is `0`
while every undecayed weight is at most `bound + 1` in size and grows like its square beyond that.
The guarded loss has compact sets below every level (`isCompact_guarded_le`) and is the loss itself
near every point whose undecayed weights are at most `bound` in size (`guarded_eventuallyEq`).

The guard is a device of the proof. The training of `JointDescent.lean` is that of the loss without
it, followed for as long as no undecayed weight passes `bound`.
-/

@[expose] public section

open Filter Topology Set

namespace Transformer.CapriMilli.Wide

/-- `0` up to `bound + 1` and the square from a little later on. -/
noncomputable def guard (bound number : ℝ) : ℝ :=
  Real.smoothTransition (number ^ 2 - (bound + 1) ^ 2) * number ^ 2

theorem guard_nonneg (bound number : ℝ) : 0 ≤ guard bound number :=
  mul_nonneg (Real.smoothTransition.nonneg _) (sq_nonneg _)

theorem contDiff_guard (bound : ℝ) : ContDiff ℝ 2 (guard bound) := by
  have smooth : ContDiff ℝ 2 fun number : ℝ => number ^ 2 - (bound + 1) ^ 2 := by fun_prop
  exact (Real.smoothTransition.contDiff.comp smooth).mul (by fun_prop)

theorem guard_eq_zero {bound number : ℝ} (inside : |number| ≤ bound + 1) :
    guard bound number = 0 := by
  have square : number ^ 2 ≤ (bound + 1) ^ 2 := sq_le_sq.2 (inside.trans (le_abs_self _))
  rw [guard, Real.smoothTransition.zero_of_nonpos (by linarith), zero_mul]

/-- The guard bounds the square. -/
theorem sq_le_guard (bound number : ℝ) : number ^ 2 ≤ (bound + 1) ^ 2 + 1 + guard bound number := by
  rcases le_total 1 (number ^ 2 - (bound + 1) ^ 2) with far | near
  · rw [guard, Real.smoothTransition.one_of_one_le far, one_mul]
    nlinarith [sq_nonneg (bound + 1)]
  · linarith [guard_nonneg bound number]

variable {index : Type*} [Fintype index] {loss : EuclideanSpace ℝ index → ℝ}
  {decayed : index → Bool} {bound : ℝ}

/-- The loss with a guard on every undecayed weight. -/
noncomputable def guarded (loss : EuclideanSpace ℝ index → ℝ) (decayed : index → Bool) (bound : ℝ)
    (point : EuclideanSpace ℝ index) : ℝ :=
  loss point + ∑ coordinate, if decayed coordinate then 0 else guard bound (point coordinate)

theorem contDiff_guarded (smooth : ContDiff ℝ 2 loss) (decayed : index → Bool) (bound : ℝ) :
    ContDiff ℝ 2 (guarded loss decayed bound) := by
  refine smooth.add (ContDiff.sum fun coordinate _ => ?_)
  split_ifs
  · exact contDiff_const
  · exact (contDiff_guard bound).comp
      (PiLp.proj (𝕜 := ℝ) 2 (fun _ : index => ℝ) coordinate).contDiff

theorem guarded_eq {point : EuclideanSpace ℝ index}
    (inside : ∀ coordinate, ¬ decayed coordinate → |point coordinate| ≤ bound + 1) :
    guarded loss decayed bound point = loss point := by
  rw [guarded, Finset.sum_eq_zero fun coordinate _ => ?_, add_zero]
  split_ifs with decays
  · rfl
  · exact guard_eq_zero (inside coordinate decays)

/-- Near a point whose undecayed weights are at most `bound` the guard is not seen. -/
theorem guarded_eventuallyEq {point : EuclideanSpace ℝ index}
    (inside : ∀ coordinate, ¬ decayed coordinate → |point coordinate| ≤ bound) :
    guarded loss decayed bound =ᶠ[𝓝 point] loss := by
  have near : ∀ᶠ other in 𝓝 point, ∀ coordinate, ¬ decayed coordinate →
      |other coordinate| ≤ bound + 1 := by
    refine eventually_all.2 fun coordinate => ?_
    by_cases decays : decayed coordinate
    · exact Eventually.of_forall fun _ absurd_decay => absurd decays absurd_decay
    · have continuous : Continuous fun other : EuclideanSpace ℝ index => |other coordinate| :=
        (PiLp.continuous_apply 2 (fun _ : index => ℝ) coordinate).abs
      filter_upwards [continuous.continuousAt.eventually_lt_const
        ((inside coordinate decays).trans_lt (lt_add_one bound))] with other small _
      exact small.le
  filter_upwards [near] with other small
  exact guarded_eq small

/-- **The sets below a level of the guarded loss are compact**, if the loss is not negative and
bounds a multiple of the square of every decayed weight. -/
theorem isCompact_guarded_le (smooth : ContDiff ℝ 2 loss) (nonneg : ∀ point, 0 ≤ loss point)
    {pull : ℝ} (pull_pos : 0 < pull)
    (pulls : ∀ point coordinate, decayed coordinate → pull * point coordinate ^ 2 ≤ loss point)
    (bound level : ℝ) : IsCompact {point | guarded loss decayed bound point ≤ level} := by
  refine Metric.isCompact_of_isClosed_isBounded (isClosed_le
    (contDiff_guarded smooth decayed bound).continuous continuous_const) ?_
  refine (Metric.isBounded_iff_subset_closedBall 0).2
    ⟨√(∑ _coordinate : index, (|level| / pull + ((bound + 1) ^ 2 + 1 + |level|))),
      fun point below => ?_⟩
  rw [mem_closedBall_zero_iff, EuclideanSpace.norm_eq]
  refine Real.sqrt_le_sqrt (Finset.sum_le_sum fun coordinate _ => ?_)
  rw [Real.norm_eq_abs, sq_abs]
  have term (other : index) :
      0 ≤ if decayed other then (0 : ℝ) else guard bound (point other) := by
    split_ifs
    exacts [le_rfl, guard_nonneg _ _]
  have total : guarded loss decayed bound point ≤ |level| := le_trans below (le_abs_self level)
  have single := Finset.single_le_sum (fun other _ => term other) (Finset.mem_univ coordinate)
  have first : 0 ≤ |level| / pull := by positivity
  by_cases decays : decayed coordinate
  · have part : pull * point coordinate ^ 2 ≤ |level| := (pulls point coordinate decays).trans
      ((le_add_of_nonneg_right (Finset.sum_nonneg fun other _ => term other)).trans total)
    have small : point coordinate ^ 2 ≤ |level| / pull := by
      rwa [le_div_iff₀ pull_pos, mul_comm]
    nlinarith [sq_nonneg (bound + 1), abs_nonneg level]
  · simp only [decays, Bool.false_eq_true, ite_false] at single
    have part : guard bound (point coordinate) ≤ |level| :=
      single.trans ((le_add_of_nonneg_left (nonneg point)).trans total)
    linarith [sq_le_guard bound (point coordinate)]

/-! The witnesses: two weights of which the first is decayed, and the loss `x₀²`. -/

example := guard_eq_zero (bound := 1) (number := 2) (by norm_num)

private theorem contDiff_square :
    ContDiff ℝ 2 fun point : EuclideanSpace ℝ (Fin 2) => point 0 ^ 2 :=
  (PiLp.proj (𝕜 := ℝ) 2 (fun _ : Fin 2 => ℝ) 0).contDiff.pow 2

example := contDiff_guarded contDiff_square (fun coordinate => coordinate = 0) 1

example := guarded_eq (loss := fun point : EuclideanSpace ℝ (Fin 2) => point 0 ^ 2)
  (decayed := fun coordinate => coordinate = 0) (bound := 1) (point := 0) (by simp)

example := guarded_eventuallyEq (loss := fun point : EuclideanSpace ℝ (Fin 2) => point 0 ^ 2)
  (decayed := fun coordinate => coordinate = 0) (bound := 1) (point := 0) (by simp)

example := isCompact_guarded_le (decayed := fun coordinate => coordinate = 0) contDiff_square
  (fun point => sq_nonneg _) one_pos (fun point coordinate decays => by simp_all) 1 1

end Transformer.CapriMilli.Wide
