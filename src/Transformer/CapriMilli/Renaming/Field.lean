module

public import Transformer.CapriMilli.Renaming.FullTable

/-!
# Capri-Milli v3: the gradient of `a / b + c` does not move with the names

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `train_division`, at `trainedShape` with the
bounded SiLU of the recorded runs of v3. The theorems are not in the source.

`right_le_or_law_moves` leaves the case of a program that hardly ever learns. This file has a fact
without that case, about the gradient on the full table. If the network with the renamed table had
always the renamed gradient, the training on the full table would commute with the names. It has
not: for every `m ≠ 1` there is a checkpoint at which the gradient of the loss over all triples of
`a / b + c`, at the rows moved by `m`, is not the moved gradient
(`exists_batchField_not_renamed`).

The reason is the task again. The renamed gradient is that of `m (a / b) + c`, so the two losses
would have one gradient in the table at every checkpoint (`FullTable`). As they agree when the table
is zero, they would agree everywhere (`eq_of_gradient_eq_on`). But some weights answer `a / b + c`
right, and for them the loss of `a / b + c` is the smaller one.

The checkpoint is written by hand (`V3.Exists`), and nothing is said of how much the two gradients
differ at the checkpoints of a run.
-/

@[expose] public section

open Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Renaming

open Grokking.FlatSpectrum.DivisionSum (Question answer)
open Grokking.Protocol.AdamConvergence (dampedField)

/-- Two functions with the same partial derivatives in some numbers agree at a point if they agree
where these numbers are `0` instead. -/
theorem eq_of_gradient_eq_on {index : Type*} [Fintype index]
    {first second : EuclideanSpace ℝ index → ℝ} (first_smooth : Differentiable ℝ first)
    (second_smooth : Differentiable ℝ second) (moves : index → Prop) [DecidablePred moves]
    (same : ∀ point place, moves place → gradient first point place = gradient second point place)
    (point : index → ℝ)
    (start : first (WithLp.toLp 2 fun place => if moves place then 0 else point place) =
      second (WithLp.toLp 2 fun place => if moves place then 0 else point place)) :
    first (WithLp.toLp 2 point) = second (WithLp.toLp 2 point) := by
  set origin : EuclideanSpace ℝ index :=
    WithLp.toLp 2 fun place => if moves place then 0 else point place
  set direction : EuclideanSpace ℝ index :=
    WithLp.toLp 2 fun place => if moves place then point place else 0
  have line (time : ℝ) : HasDerivAt (fun time : ℝ => origin + time • direction) direction time := by
    simpa using ((hasDerivAt_id time).smul_const direction).const_add origin
  have slope {loss : EuclideanSpace ℝ index → ℝ} (smooth : Differentiable ℝ loss) (time : ℝ) :
      HasDerivAt (fun time : ℝ => loss (origin + time • direction))
        (∑ place, gradient loss (origin + time • direction) place * direction place) time := by
    refine ((smooth _).hasGradientAt.hasFDerivAt.comp_hasDerivAt time (line time)).congr_deriv ?_
    rw [InnerProductSpace.toDual_apply_apply, PiLp.inner_apply]
    exact Finset.sum_congr rfl fun place _ => by
      rw [RCLike.inner_apply, conj_trivial, mul_comm]
  have constant : ∀ time, HasDerivAt (fun time : ℝ => first (origin + time • direction) -
      second (origin + time • direction)) 0 time := fun time => by
    refine ((slope first_smooth time).sub (slope second_smooth time)).congr_deriv ?_
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_eq_zero fun place _ => ?_
    by_cases inside : moves place
    · rw [same _ place inside, sub_self]
    · simp [direction, inside]
  have ends := is_const_of_deriv_eq_zero (fun time => (constant time).differentiableAt)
    (fun time => (constant time).deriv) 1 0
  have whole : origin + (1 : ℝ) • direction = WithLp.toLp 2 point := by
    ext place
    by_cases inside : moves place <;> simp [origin, direction, inside]
  simp only [whole, zero_smul, add_zero, start, sub_self] at ends
  exact sub_eq_zero.1 ends

/-- **The gradient of the program on the full table does not commute with the names.** At the
recorded shape, for every positive bound of the activation and every multiplier `m ≠ 1`, there are
weights at which the capped gradient of the loss over all triples of `a / b + c`, at the rows moved
by `m`, differs from the moved gradient. So what an update sees of the full table of `a / b + c`
does not commute with the multiplications of the names. The theorem does not say that the weights of
a run are such weights, nor how large the difference is. -/
theorem exists_batchField_not_renamed {activationBound : ℝ} (bound_pos : 0 < activationBound)
    {multiplier : (ZMod 97)ˣ} (moved : multiplier ≠ 1) : ∃ weights : Weights trainedShape,
      batchField (boundedSilu activationBound) (fullTable (shape := trainedShape) answer)
          (renamed (scaledNames multiplier) weights) ≠
        renamed (scaledNames multiplier)
          (batchField (boundedSilu activationBound) (fullTable (shape := trainedShape) answer)
            weights) := by
  classical
  by_contra commutes
  push Not at commutes
  have smooth (value : ℝ) : AnalyticAt ℝ (boundedSilu activationBound) value :=
    analyticAt_boundedSilu activationBound analyticAt_id
  have fields (weights : Weights trainedShape) :
      batchField (boundedSilu activationBound) (fullTable (shape := trainedShape) answer) weights =
        batchField (boundedSilu activationBound)
          (fullTable (shape := trainedShape) (multipliedAnswer multiplier)) weights := by
    have back : renamed (scaledNames (shape := trainedShape) multiplier)
        (renamed (scaledNames multiplier).symm weights) = weights := by
      rw [renamed_renamed, Equiv.symm_trans_self, renamed_refl]
    have both := (commutes (renamed
      (scaledNames (shape := trainedShape) multiplier).symm weights)).trans
      (batchField_fullTable_scaled (shape := trainedShape) multiplier _).symm
    rwa [back] at both
  obtain ⟨weights, right⟩ := exists_allRight bound_pos
  have different : answer ≠ multipliedAnswer multiplier := fun same => moved <|
    eq_of_allRight (shape := trainedShape) (same ▸ right) (multipliedAnswer_one ▸ right)
  refine (batchLoss_lt_of_allRight (shape := trainedShape) different right).ne ?_
  refine eq_of_gradient_eq_on
    (fun point => (analyticAt_batchLoss (shape := trainedShape) smooth _ point).differentiableAt)
    (fun point => (analyticAt_batchLoss (shape := trainedShape) smooth _ point).differentiableAt)
    (fun place => ∃ token channel, place = .table token channel) ?_ weights
    (batchLoss_of_table_eq_zero (shape := trainedShape) (fun token channel =>
      ite_eq_left ⟨token, channel, rfl⟩) _ _)
  rintro point _ ⟨token, channel, rfl⟩
  have table := congrFun (fields (WithLp.ofLp point)) (.table token channel)
  rwa [batchField, batchField, dampedField,
    dampedField, offsetDamping_of_decays _ rfl,
    offsetDamping_of_decays _ rfl, one_mul, one_mul] at table

/-! The witnesses: the functions `x + y` and `x + y²`, whose partial derivatives in `x` are both
`1`, at the point `(5, 1)`, and the bound `6` of the program with the multiplier `-1`. -/

example : (fun other : EuclideanSpace ℝ (Fin 2) => other 0 + other 1) (WithLp.toLp 2 ![5, 1]) =
    (fun other : EuclideanSpace ℝ (Fin 2) => other 0 + other 1 ^ 2) (WithLp.toLp 2 ![5, 1]) := by
  have read (place : Fin 2) (point : EuclideanSpace ℝ (Fin 2)) : HasFDerivAt
      (fun other : EuclideanSpace ℝ (Fin 2) => other place)
      (EuclideanSpace.proj place : EuclideanSpace ℝ (Fin 2) →L[ℝ] ℝ) point :=
    (EuclideanSpace.proj place : EuclideanSpace ℝ (Fin 2) →L[ℝ] ℝ).hasFDerivAt
  have first (point : EuclideanSpace ℝ (Fin 2)) := (read 0 point).add (read 1 point)
  have second (point : EuclideanSpace ℝ (Fin 2)) := (read 0 point).add ((read 1 point).pow 2)
  have partials {loss : EuclideanSpace ℝ (Fin 2) → ℝ} {slope : EuclideanSpace ℝ (Fin 2) →L[ℝ] ℝ}
      {point : EuclideanSpace ℝ (Fin 2)} (derivative : HasFDerivAt loss slope point) :
      gradient loss point 0 = slope (EuclideanSpace.single 0 1) := by
    rw [← derivative.fderiv, ← toDual_gradient, InnerProductSpace.toDual_apply_apply,
      EuclideanSpace.inner_single_right]
    simp
  exact eq_of_gradient_eq_on (fun point => (first point).differentiableAt)
    (fun point => (second point).differentiableAt) (fun place => place = 0)
    (fun point place zero => by
      subst zero
      rw [partials (first point), partials (second point)]
      simp) ![5, 1] (by simp)

example := exists_batchField_not_renamed (activationBound := 6) (by norm_num) (multiplier := -1)
  (by decide)

end Transformer.CapriMilli.Renaming
