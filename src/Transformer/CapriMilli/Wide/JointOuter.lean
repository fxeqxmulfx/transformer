module

public import Transformer.CapriMilli.Wide.JointLine
public import Transformer.CapriMilli.Wide.JointRest
public import Mathlib.Analysis.InnerProductSpace.Calculus

/-!
# A much wider Capri-Milli, all weights trained together: moving the last matrix

The last matrix `Down` is a point of Euclidean space. It moves along lines, and the lines that
matter are those of a product `outer dual vector`. If `dual` pairs to `1` with the features of one
question and to `0` with those of the others, this line changes the product with `Down` of that
question only, by `vector` (`through_outer`). The features allow it for every question when they are
linearly independent.

`hasDerivAt_stageLoss_line` is the derivative of the loss of the stage along any line.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, in the real arithmetic
of `CapriMilli.V3.Defs`; the choice of the lines is made here.
-/

@[expose] public section

open Transformer.Landscape.Neural (crossEntropy dense meanCrossEntropy rmsNorm)

namespace Transformer.CapriMilli.Wide

variable {question unit channel category : Type*} [Fintype question] [Fintype unit]
  [Fintype channel] [Fintype category]

/-- The product of a row of units with the matrix `down`. -/
noncomputable def through (down : EuclideanSpace ℝ (unit × channel)) (row : unit → ℝ) :
    channel → ℝ :=
  dense (fun input output => down (input, output)) row

/-- The matrix with the entries `dual unit * vector channel`. -/
noncomputable def outer (dual : unit → ℝ) (vector : channel → ℝ) :
    EuclideanSpace ℝ (unit × channel) :=
  WithLp.toLp 2 fun entry => dual entry.1 * vector entry.2

omit [Fintype channel] in
theorem through_add_smul (down direction : EuclideanSpace ℝ (unit × channel)) (time : ℝ)
    (row : unit → ℝ) :
    through (down + time • direction) row = through down row + time • through direction row := by
  funext output
  simp only [through, dense, PiLp.add_apply, PiLp.smul_apply, Pi.add_apply, Pi.smul_apply,
    smul_eq_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun input _ => by ring

omit [Fintype channel] in
theorem through_outer (dual row : unit → ℝ) (vector : channel → ℝ) :
    through (outer dual vector) row = (dual ⬝ᵥ row) • vector := by
  funext output
  simp only [through, dense, outer, Pi.smul_apply, smul_eq_mul, dotProduct, Finset.sum_mul]
  exact Finset.sum_congr rfl fun input _ => by ring

theorem inner_outer (down : EuclideanSpace ℝ (unit × channel)) (dual : unit → ℝ)
    (vector : channel → ℝ) : inner ℝ down (outer dual vector) = through down dual ⬝ᵥ vector := by
  simp only [PiLp.inner_apply, outer, RCLike.inner_apply, conj_trivial, Fintype.sum_prod_type,
    dotProduct, through, dense, Finset.sum_mul]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun output _ => Finset.sum_congr rfl fun input _ => by ring

theorem norm_outer_sq (dual : unit → ℝ) (vector : channel → ℝ) :
    ‖outer dual vector‖ ^ 2 = (dual ⬝ᵥ dual) * (vector ⬝ᵥ vector) := by
  rw [← real_inner_self_eq_norm_sq, inner_outer, through_outer, smul_dotProduct, smul_eq_mul]

/-- The squared length of a product with the matrix. -/
theorem through_dotProduct_self_le (down : EuclideanSpace ℝ (unit × channel)) (row : unit → ℝ) :
    through down row ⬝ᵥ through down row ≤ ‖down‖ ^ 2 * (row ⬝ᵥ row) := by
  rw [EuclideanSpace.real_norm_sq_eq, Fintype.sum_prod_type_right, Finset.sum_mul]
  refine Finset.sum_le_sum fun output _ => ?_
  have product := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun input => down (input, output)) row
  simp only [through, dense, dotProduct, ← sq] at product ⊢
  refine le_trans (le_of_eq ?_) product
  congr 1
  exact Finset.sum_congr rfl fun input _ => mul_comm _ _

variable {eps scale decay : ℝ} {features : question → unit → ℝ} {base : question → channel → ℝ}
  {rows : category → channel → ℝ} {target : question → category}

/-- The slope of a question's loss in the write of the stage. -/
noncomputable def stageSlope (eps scale : ℝ) (features : question → unit → ℝ)
    (base : question → channel → ℝ) (rows : category → channel → ℝ) (target : question → category)
    (down : EuclideanSpace ℝ (unit × channel)) (item : question) : channel → ℝ :=
  writeSlope scale rows (base item) (written eps features down item) (target item)

/-- **The loss of the stage along a line of matrices.** -/
theorem hasDerivAt_stageLoss_line (eps_pos : 0 < eps)
    (down direction : EuclideanSpace ℝ (unit × channel)) :
    HasDerivAt (fun time : ℝ => stageLoss eps scale decay features base rows target
        (down + time • direction))
      ((∑ item, (writeRoot eps (through down (features item)))⁻¹ *
          (stageSlope eps scale features base rows target down item ⬝ᵥ
              through direction (features item) -
            (stageSlope eps scale features base rows target down item ⬝ᵥ
              written eps features down item) * (written eps features down item ⬝ᵥ
                through direction (features item)) / Fintype.card channel)) /
          Fintype.card question + decay * inner ℝ down direction) 0 := by
  have line : HasDerivAt (fun time : ℝ => down + time • direction) direction 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const direction).const_add down
  have square := (line.norm_sq.const_mul (decay / 2))
  have total := (HasDerivAt.fun_sum fun item (_ : item ∈ Finset.univ) =>
    hasDerivAt_crossEntropy_line (scale := scale) (rows := rows) (base item) (target item) eps_pos
      (through down (features item)) (through direction (features item))).div_const
        (Fintype.card question : ℝ)
  refine ((total.add square).congr_deriv ?_).congr_of_eventuallyEq
    (Filter.Eventually.of_forall fun time => ?_)
  · rw [zero_smul, add_zero]
    refine congrArg₂ _ rfl ?_
    ring
  · simp only [stageLoss, meanCrossEntropy, written, ← through.eq_def, through_add_smul,
      Finset.card_univ, Pi.add_apply]

/-! The witnesses: two questions with the unit rows of two units, and a direction that changes the
product of one of them. -/

example := hasDerivAt_stageLoss_line (eps := 1) (scale := 1) (decay := 1)
  (features := fun item unit : Fin 2 => if item = unit then (1 : ℝ) else 0) (base := 0)
  (rows := fun _ : Fin 2 => ![(1 : ℝ), 0, 0]) (target := id) one_pos 0 (outer ![1, 0] ![0, 1, 0])

end Transformer.CapriMilli.Wide
