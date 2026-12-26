module

public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
public import Transformer.TwoBases.TableAtRest.TurnTable

/-!
# A table of all pairs, turned by two rotations

Source: `experiments/capri_milli_convergence/task.md`, *What is known*, 2 and 3. With every pair seen
the plain table has a unit for each pair `(x, c)`. Units with one answer can be mixed by one
rotation in what they read, and then units that read the same of `x` can be mixed by another in what
they read of `c` and write. All layers so made have one table of scores and one sum of squares.

* `fullTable`: the plain table of all pairs.
* `crossLayer`: that table turned by two matrices. The unit `(j, j + i)` reads the row `j` of the
  first of `x`, and writes the row of the second that belongs to its answer.
* `crossLayer_one`: with no rotation it is the table.
* `scores_crossLayer`, `squares_crossLayer`: the scores and the squares do not depend on the two
  matrices, as long as their columns are orthonormal.
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Finset

variable {G : Type*} [AddCommGroup G] [DecidableEq G]

/-- **The plain table of all pairs**: the unit of `(x, c)` reads `x` and `c` at the size `inner` and
writes the answer `x + c` at the size `outer`. -/
def fullTable (inner outer : ℝ) : Weights (G × G) G :=
  (fun pair => peak inner 0 pair.1, fun pair => peak inner 0 pair.2,
    fun pair => peak outer 0 (pair.1 + pair.2))

variable [Fintype G]

/-- **The table turned by two matrices.** The first mixes the units of one answer in what they read,
the second those that read the same of `x` in the rest. -/
def crossLayer (inner outer : ℝ) (first second : Matrix G G ℝ) : Weights (G × G) G :=
  (fun unit x => inner * first unit.1 x,
    fun unit c => inner * ∑ y, second (unit.1 + unit.2) y * first unit.1 (y - c),
    fun unit q => outer * second (unit.1 + unit.2) q)

lemma crossLayer_one (inner outer : ℝ) :
    crossLayer (G := G) inner outer 1 1 = fullTable inner outer := by
  refine Prod.ext ?_ (Prod.ext ?_ ?_) <;> ext unit x
  · simp [crossLayer, fullTable, peak, Matrix.one_apply, eq_comm]
  · simp only [crossLayer, fullTable, peak, Matrix.one_apply, ite_mul, one_mul, zero_mul]
    rw [Fintype.sum_ite_eq]
    have same : unit.1 = unit.1 + unit.2 - x ↔ x = unit.2 := by
      rw [eq_sub_iff_add_eq, add_right_inj]
    simp [same]
  · simp [crossLayer, fullTable, peak, Matrix.one_apply, eq_comm]

omit [DecidableEq G] in
/-- A sum over the units by the row and the answer. -/
lemma sum_units (term : G → G → ℝ) :
    ∑ unit : G × G, term unit.1 (unit.1 + unit.2) = ∑ j, ∑ i, term j i := by
  rw [Fintype.sum_prod_type]
  exact sum_congr rfl fun j _ => Equiv.sum_comp (Equiv.addLeft j) (term j)

variable {first second : Matrix G G ℝ}

omit [AddCommGroup G] in
/-- What orthonormal columns say of two entries. -/
lemma sum_columns {matrix : Matrix G G ℝ} (orthonormal : matrix.transpose * matrix = 1) (x y : G) :
    ∑ j, matrix j x * matrix j y = if x = y then 1 else 0 := by
  have h := congrFun (congrFun orthonormal x) y
  rwa [Matrix.mul_apply, Matrix.one_apply] at h

omit [AddCommGroup G] in
/-- Each row of a square matrix with orthonormal columns has length one. -/
lemma sum_row_sq {matrix : Matrix G G ℝ} (orthonormal : matrix.transpose * matrix = 1) (j : G) :
    ∑ x, matrix j x ^ 2 = 1 := by
  have rows : matrix * matrix.transpose = 1 := mul_eq_one_comm.mp orthonormal
  have h := congrFun (congrFun rows j) j
  rw [Matrix.mul_apply, Matrix.one_apply_eq] at h
  rw [← h]
  exact sum_congr rfl fun x _ => sq _

/-- **The rotations do not change the scores.** -/
lemma scores_crossLayer (inner outer : ℝ) (one : first.transpose * first = 1)
    (two : second.transpose * second = 1) :
    layerScores (crossLayer inner outer first second) =
      layerScores (fullTable (G := G) inner outer) := by
  have value : ∀ {first second : Matrix G G ℝ}, first.transpose * first = 1 →
      second.transpose * second = 1 → ∀ x c q,
        layerScores (crossLayer inner outer first second) x c q =
          inner ^ 2 * outer * if x = q - c then 1 else 0 := by
    intro first second one two x c q
    simp only [layerScores, unitProduct, crossLayer]
    rw [sum_units fun j i => inner * first j x * (inner * ∑ y, second i y * first j (y - c)) *
      (outer * second i q)]
    have inner_sum : ∀ j, ∑ i, inner * first j x * (inner * ∑ y, second i y * first j (y - c)) *
        (outer * second i q) = inner ^ 2 * outer * (first j x * first j (q - c)) := fun j => by
      have swapped : ∑ i, (∑ y, second i y * first j (y - c)) * second i q = first j (q - c) := by
        simp only [sum_mul]
        rw [sum_comm, sum_congr rfl fun y _ => show ∑ i, second i y * first j (y - c) * second i q =
          first j (y - c) * ∑ i, second i y * second i q by
            rw [mul_sum]; exact sum_congr rfl fun i _ => by ring]
        simp [sum_columns two]
      rw [← swapped, mul_sum, mul_sum]
      exact sum_congr rfl fun i _ => by ring
    rw [sum_congr rfl fun j _ => inner_sum j, ← mul_sum, sum_columns one]
  ext x c q
  rw [value one two, ← crossLayer_one, value (by simp) (by simp)]

/-- What the units read of the second number, squared and summed over the units. -/
lemma sum_right_sq (one : first.transpose * first = 1) (two : second.transpose * second = 1) :
    ∑ j, ∑ i, ∑ c, (∑ y, second i y * first j (y - c)) ^ 2 = (Fintype.card G : ℝ) ^ 2 := by
  have each : ∀ j c, ∑ i, (∑ y, second i y * first j (y - c)) ^ 2 = ∑ y, first j (y - c) ^ 2 :=
    fun j c => by
      have expand : ∀ i, (∑ y, second i y * first j (y - c)) ^ 2 =
          ∑ y, ∑ z, first j (y - c) * first j (z - c) * (second i y * second i z) := fun i => by
        rw [sq, sum_mul_sum]
        exact sum_congr rfl fun y _ => sum_congr rfl fun z _ => by ring
      rw [sum_congr rfl fun i _ => expand i, sum_comm]
      refine sum_congr rfl fun y _ => ?_
      rw [sum_comm, sum_congr rfl fun z _ => (mul_sum _ _ _).symm]
      simp [sum_columns two, sq]
  have shifted : ∀ j c, ∑ y, first j (y - c) ^ 2 = 1 := fun j c => by
    rw [← sum_row_sq one j]
    exact Equiv.sum_comp (Equiv.subRight c) fun y => first j y ^ 2
  rw [sum_congr rfl fun j _ => sum_comm, sum_congr rfl fun j _ => sum_congr rfl fun c _ =>
    (each j c).trans (shifted j c)]
  simp [sq]

/-- **The rotations do not change the squares of the weights.** -/
lemma squares_crossLayer (inner outer : ℝ) (one : first.transpose * first = 1)
    (two : second.transpose * second = 1) : layerSquares (crossLayer inner outer first second) =
      (2 * inner ^ 2 + outer ^ 2) * (Fintype.card G : ℝ) ^ 2 := by
  have right := sum_right_sq one two
  simp only [layerSquares, unitSquares, crossLayer, mul_pow, sum_add_distrib, ← mul_sum]
  rw [sum_units fun j _ => ∑ x, first j x ^ 2,
    sum_units fun j i => ∑ c, (∑ y, second i y * first j (y - c)) ^ 2,
    sum_units fun _ i => ∑ q, second i q ^ 2, right]
  simp only [sum_row_sq one, sum_row_sq two, sum_const, card_univ, nsmul_eq_mul, mul_one]
  ring

end Transformer.TwoBases.TableAtRest
