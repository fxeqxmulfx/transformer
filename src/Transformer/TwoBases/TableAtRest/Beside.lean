module

public import Transformer.TwoBases.SelfFound.SizeThree
public import Transformer.TwoBases.TableAtRest.SeenLoss

/-!
# Units beside a layer, and how little small ones score

Source: `experiments/capri_milli_convergence/task.md`, *What is known*, 2 and 3. A clock may start in
units that are silent. The scores of small units go with the cube of their length, and their weight
decay with the square, so at first they cost more than they can bring.

* `beside`: the units of two layers in one.
* `sum_scores_sq_le`: the squares of the scores of a layer sum to at most
  `(the squares of its weights / 3) ^ 3`.
* `objective_beside_ge`: what new units do to loss plus decay at least.

`Wall.lean` draws what follows. The loss is the mean cross-entropy on the seen pairs.
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Finset Filter Topology

variable {k m G : Type*} [Fintype k] [Fintype m]

/-- The units of two layers in one layer. -/
def beside (old : Weights k G) (new : Weights m G) : Weights (k ⊕ m) G :=
  (Sum.elim old.1 new.1, Sum.elim old.2.1 new.2.1, Sum.elim old.2.2 new.2.2)

lemma scores_beside (old : Weights k G) (new : Weights m G) :
    layerScores (beside old new) = layerScores old + layerScores new := by
  ext x c q
  simp [layerScores, beside, Fintype.sum_sum_type]

variable [Fintype G]

lemma squares_beside (old : Weights k G) (new : Weights m G) :
    layerSquares (beside old new) = layerSquares old + layerSquares new := by
  simp [layerSquares, beside, Fintype.sum_sum_type]

omit [Fintype k] in
lemma layerSquares_nonneg (new : Weights m G) : 0 ≤ layerSquares new :=
  sum_nonneg fun _ _ => sum_nonneg fun _ _ => by positivity

omit [Fintype k] in
/-- A layer whose squares sum to nothing has no weights. -/
lemma layerSquares_pos {new : Weights m G} (some : new ≠ 0) : 0 < layerSquares new := by
  refine lt_of_le_of_ne (layerSquares_nonneg new) fun zero => some ?_
  have each : ∀ j x, new.1 j x ^ 2 + new.2.1 j x ^ 2 + new.2.2 j x ^ 2 = 0 := fun j x => by
    have unit := (sum_eq_zero_iff_of_nonneg fun j _ =>
      sum_nonneg fun x _ => by positivity).mp zero.symm j (mem_univ j)
    exact (sum_eq_zero_iff_of_nonneg fun x _ => by positivity).mp unit x (mem_univ x)
  refine Prod.ext ?_ (Prod.ext ?_ ?_) <;>
  · ext j x
    have h := each j x
    have first := sq_nonneg (new.1 j x)
    have second := sq_nonneg (new.2.1 j x)
    have third := sq_nonneg (new.2.2 j x)
    exact pow_eq_zero_iff two_ne_zero |>.mp (by linarith)

omit [Fintype k] in
/-- **Small units score little**: the squares of all scores sum to at most the cube of a third of
the squares of the weights. -/
lemma sum_scores_sq_le (new : Weights m G) :
    ∑ x, ∑ c, ∑ q, layerScores new x c q ^ 2 ≤ (layerSquares new / 3) ^ 3 := by
  set lefts := ∑ j, ∑ x, new.1 j x ^ 2 with lefts_def
  set rights := ∑ j, ∑ c, new.2.1 j c ^ 2 with rights_def
  set outs := ∑ j, ∑ q, new.2.2 j q ^ 2 with outs_def
  have total : layerSquares new = lefts + rights + outs := by
    simp only [layerSquares, unitSquares, sum_add_distrib, lefts_def, rights_def, outs_def]
  have one : ∀ x c q, layerScores new x c q ^ 2 ≤
      (∑ j, new.1 j x ^ 2) * ∑ j, new.2.1 j c ^ 2 * new.2.2 j q ^ 2 := fun x c q => by
    have h := sum_mul_sq_le_sq_mul_sq univ (fun j => new.1 j x)
      fun j => new.2.1 j c * new.2.2 j q
    simp only [mul_pow, ← mul_assoc] at h
    exact h
  have parts : ∑ j, (∑ c, new.2.1 j c ^ 2) * ∑ q, new.2.2 j q ^ 2 ≤ rights * outs := by
    rw [rights_def, outs_def, sum_mul]
    refine sum_le_sum fun j _ => mul_le_mul_of_nonneg_left ?_ (sum_nonneg fun _ _ => sq_nonneg _)
    exact single_le_sum (f := fun j => ∑ q, new.2.2 j q ^ 2)
      (fun _ _ => sum_nonneg fun _ _ => sq_nonneg _) (mem_univ j)
  calc _ ≤ ∑ x, ∑ c, ∑ q, (∑ j, new.1 j x ^ 2) * ∑ j, new.2.1 j c ^ 2 * new.2.2 j q ^ 2 :=
        sum_le_sum fun x _ => sum_le_sum fun c _ => sum_le_sum fun q _ => one x c q
    _ = lefts * ∑ j, (∑ c, new.2.1 j c ^ 2) * ∑ q, new.2.2 j q ^ 2 := by
        simp only [← mul_sum]
        rw [← sum_mul, lefts_def, sum_comm]
        congr 1
        simp only [sum_mul_sum]
        rw [sum_congr rfl fun c _ => sum_comm, sum_comm]
    _ ≤ lefts * (rights * outs) := mul_le_mul_of_nonneg_left parts
        (sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _)
    _ ≤ _ := by
        rw [total, ← mul_assoc]
        exact SelfFound.mul_le_mean_cube (sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _)
          (sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _)
          (sum_nonneg fun _ _ => sum_nonneg fun _ _ => sq_nonneg _)

variable [AddCommGroup G] {seen : Finset (G × G)} {decay : ℝ}

/-- What new units do to loss plus decay at least. -/
lemma objective_beside_ge (old : Weights k G) (new : Weights m G) :
    objective (seenLoss seen) decay old + (decay / 2 * layerSquares new -
      √(2 * (layerSquares new / 3) ^ 3 / #seen)) ≤
        objective (seenLoss seen) decay (beside old new) := by
  have change := seenLoss_sub_le seen (layerScores old) (layerScores new)
  have root : √(2 * (∑ x, ∑ c, ∑ q, layerScores new x c q ^ 2) / #seen) ≤
      √(2 * (layerSquares new / 3) ^ 3 / #seen) := by
    refine Real.sqrt_le_sqrt (div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg _))
    exact mul_le_mul_of_nonneg_left (sum_scores_sq_le new) two_pos.le
  rw [objective, objective, scores_beside, squares_beside]
  linarith

omit [AddCommGroup G] [Fintype G] in
lemma layerScores_zero : layerScores (0 : Weights m G) = 0 := by
  ext x c q
  simp [layerScores, unitProduct]

omit [AddCommGroup G] in
/-- Silent units change nothing. -/
lemma objective_beside_zero (loss : Scores G → ℝ) (old : Weights k G) :
    objective loss decay (beside old (0 : Weights m G)) = objective loss decay old := by
  have squares : layerSquares (0 : Weights m G) = 0 := by simp [layerSquares, unitSquares]
  rw [objective, objective, scores_beside, squares_beside, layerScores_zero, squares, add_zero,
    add_zero]

end Transformer.TwoBases.TableAtRest
