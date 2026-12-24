module

public import Transformer.CapriMilli.Wide.JointStage
public import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas
public import Mathlib.LinearAlgebra.Matrix.ToLin

/-!
# A much wider Capri-Milli, all weights trained together: the second-order test

With more channels than classes there is a direction that every class scores alike and that is
orthogonal to the write of a question (`exists_neutral`). Moving `Down` so that only this
question's product moves, in this direction, shortens its write and costs weight decay. At a point
of rest this cannot help to second order, so with `N` questions, `C` channels, the slope of the
question's loss in its write, the divisor `root` of the write and a row `dual` that reads off the
features of the question,

`slope · write ≤ N decay C root² (dual · dual)` (`rest_second_order`).

Without decay the slope would not point along the write at all. That excludes the write that is the
worst one, which is critical because RMSNorm removes the length.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, in the real arithmetic
of `CapriMilli.V3.Defs`.
-/

@[expose] public section

open Transformer.Landscape.Neural (crossEntropy dense meanCrossEntropy rmsNorm)

namespace Transformer.CapriMilli.Wide

variable {question unit channel category : Type*} [Fintype question] [Fintype unit]
  [Fintype channel] [Fintype category] {eps scale decay : ℝ} {features : question → unit → ℝ}
  {base : question → channel → ℝ} {rows : category → channel → ℝ} {target : question → category}
  {down : EuclideanSpace ℝ (unit × channel)} {item : question} {dual : unit → ℝ}

/-- There is a direction that every class scores alike and that is orthogonal to a given vector, if
there are more channels than classes. -/
theorem exists_neutral (room : Fintype.card category < Fintype.card channel)
    (rows : category → channel → ℝ) (target : category) (vector : channel → ℝ) :
    ∃ direction : channel → ℝ, 0 < direction ⬝ᵥ direction ∧ vector ⬝ᵥ direction = 0 ∧
      ∀ answer, rows answer ⬝ᵥ direction = rows target ⬝ᵥ direction := by
  classical
  set conditions : Matrix category channel ℝ := fun answer =>
    if answer = target then vector else rows answer - rows target with conditions_eq
  obtain ⟨direction, inside, nonzero⟩ := Submodule.exists_mem_ne_zero_of_ne_bot
    (LinearMap.ker_ne_bot_of_finrank_lt (f := conditions.mulVecLin) (by simpa using room))
  have equation (answer : category) : conditions answer ⬝ᵥ direction = 0 :=
    congrFun (LinearMap.mem_ker.1 inside) answer
  refine ⟨direction, ?_, ?_, fun answer => ?_⟩
  · exact (Finset.sum_nonneg fun _ _ => mul_self_nonneg _ :
      0 ≤ direction ⬝ᵥ direction).lt_of_ne fun zero => nonzero
        (dotProduct_self_eq_zero.1 zero.symm)
  · simpa [conditions_eq] using equation target
  · by_cases same : answer = target
    · rw [same]
    · simpa [conditions_eq, same, sub_eq_zero] using equation answer
/-- The loss of the stage along a neutral line of one question, in the square of the step. -/
theorem stageLoss_line_of_neutral (eps_pos : 0 < eps) (reads : ReadsOff features item dual)
    {direction : channel → ℝ} (orthogonal : through down (features item) ⬝ᵥ direction = 0)
    (neutral : ∀ answer, rows answer ⬝ᵥ direction = rows (target item) ⬝ᵥ direction)
    (still : inner ℝ down (outer dual direction) = 0) (time : ℝ) :
    stageLoss eps scale decay features base rows target (down + time • outer dual direction) =
      stageLoss eps scale decay features base rows target down +
        ((crossEntropy (scoresAfter scale rows (base item) ((√(1 + time ^ 2 *
            ((direction ⬝ᵥ direction) / (Fintype.card channel *
              writeRoot eps (through down (features item)) ^ 2))))⁻¹ •
                written eps features down item)) (target item) -
          crossEntropy (scoresAfter scale rows (base item) (written eps features down item))
            (target item)) / Fintype.card question +
          time ^ 2 * (decay / 2 * ‖outer dual direction‖ ^ 2)) := by
  classical
  have shortened := crossEntropy_line_of_neutral (scale := scale) (base item) (target item) eps_pos
    orthogonal neutral time
  have size : ‖down + time • outer dual direction‖ ^ 2 =
      ‖down‖ ^ 2 + time ^ 2 * ‖outer dual direction‖ ^ 2 := by
    rw [norm_add_sq_real, inner_smul_right, still, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs]
    ring
  have others : ∀ other ∈ Finset.univ.erase item, crossEntropy (scoresAfter scale rows (base other)
      (written eps features (down + time • outer dual direction) other)) (target other) =
      crossEntropy (scoresAfter scale rows (base other) (written eps features down other))
        (target other) := fun other inside => by
    change crossEntropy (scoresAfter scale rows (base other) (rmsNorm eps (through _ _))) _ = _
    rw [through_add_smul, reads.through_outer_other _ (Finset.ne_of_mem_erase inside), smul_zero,
      add_zero]
    rfl
  have own : crossEntropy (scoresAfter scale rows (base item)
      (written eps features (down + time • outer dual direction) item)) (target item) =
      crossEntropy (scoresAfter scale rows (base item) ((√(1 + time ^ 2 *
        ((direction ⬝ᵥ direction) / (Fintype.card channel *
          writeRoot eps (through down (features item)) ^ 2))))⁻¹ •
            written eps features down item)) (target item) := by
    change crossEntropy (scoresAfter scale rows (base item) (rmsNorm eps (through _ _))) _ = _
    rw [through_add_smul, reads.through_outer_self]
    exact shortened
  simp only [stageLoss, meanCrossEntropy, size]
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ item),
    ← Finset.add_sum_erase _ _ (Finset.mem_univ item), Finset.sum_congr rfl others, own,
    Finset.card_univ]
  ring

/-- **The second-order test at rest.** The slope of a question's loss points along its write by at
most a term of the size of the decay. -/
theorem rest_second_order [Nonempty question] (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (room : Fintype.card category < Fintype.card channel)
    (rests : RestsAt (stageLoss eps scale decay features base rows target) down)
    (reads : ReadsOff features item dual) :
    stageSlope eps scale features base rows target down item ⬝ᵥ written eps features down item ≤
      Fintype.card question * decay * Fintype.card channel *
        writeRoot eps (through down (features item)) ^ 2 * (dual ⬝ᵥ dual) := by
  have questions : (0 : ℝ) < Fintype.card question := by exact_mod_cast Fintype.card_pos
  have channels : (0 : ℝ) < Fintype.card channel := by exact_mod_cast (Nat.zero_le _).trans_lt room
  have root_pos := writeRoot_pos eps_pos (through down (features item))
  obtain ⟨direction, direction_pos, orthogonal, neutral⟩ := exists_neutral room rows (target item)
    (through down (features item))
  have flat : written eps features down item ⬝ᵥ direction = 0 := by
    change rmsNorm eps (through down (features item)) ⬝ᵥ direction = 0
    rw [rmsNorm_eq_root_smul, smul_dotProduct, orthogonal, smul_zero]
  have still : inner ℝ down (outer dual direction) = 0 := by
    have equation := rest_first_order eps_pos rests reads direction
    simp only [stageSlope, writeSlope_neutral _ _ _ neutral, flat, mul_zero, zero_div,
      sub_zero] at equation
    rw [inner_outer]
    have factor : (Fintype.card question : ℝ) * decay *
        writeRoot eps (through down (features item)) ≠ 0 := by positivity
    exact (mul_eq_zero.1 (neg_eq_zero.1 equation.symm)).resolve_left factor
  have derived := (((hasDerivAt_crossEntropy_shrink (scale := scale) (rows := rows) (base item)
    (target item) ((direction ⬝ᵥ direction) / (Fintype.card channel *
      writeRoot eps (through down (features item)) ^ 2)) (written eps features down item)).sub_const
        (crossEntropy (scoresAfter scale rows (base item) (written eps features down item))
          (target item))).div_const (Fintype.card question : ℝ)).fun_add
            ((hasDerivAt_id (0 : ℝ)).mul_const (decay / 2 * ‖outer dual direction‖ ^ 2))
  have test := rests.deriv_square_nonneg
    (fun time => stageLoss_line_of_neutral eps_pos reads orthogonal neutral still time)
    (derived.const_add (stageLoss eps scale decay features base rows target down))
  rw [norm_outer_sq] at test
  change 0 ≤ -(_ / 2 * (stageSlope eps scale features base rows target down item ⬝ᵥ _)) / _ + _
    at test
  generalize stageSlope eps scale features base rows target down item ⬝ᵥ
    written eps features down item = along at test ⊢
  generalize writeRoot eps (through down (features item)) = root at root_pos test ⊢
  have cleared : 0 ≤ (Fintype.card question * decay * Fintype.card channel * root ^ 2 *
      (dual ⬝ᵥ dual) - along) * ((direction ⬝ᵥ direction) /
        (2 * Fintype.card question * Fintype.card channel * root ^ 2)) := by
    refine test.trans_eq ?_
    field_simp
    ring
  exact sub_nonneg.1 (nonneg_of_mul_nonneg_left cleared (by positivity))

/-! The witnesses: two questions with the unit rows of two units, two classes with the same row
`(1, 1, 1)`, and the zero matrix, with the direction `(1, -1, 0)`. -/

example := exists_neutral (category := Fin 2) (channel := Fin 3) (by simp) 0 0 1

example := stageLoss_line_of_neutral (eps := 1) (scale := 1) (decay := 1) (base := 0)
  (rows := fun _ : Fin 2 => fun _ : Fin 3 => 1) (target := id) (down := 0) one_pos (readsOff_one 0)
  (direction := ![1, -1, 0]) (by simp [through, Landscape.Neural.dense, dotProduct])
  (fun _ => rfl) (inner_zero_left _) 2

example := rest_second_order (eps := 1) (scale := 1) (decay := 1) one_pos one_pos (by simp)
  (restsAt_zero_of_alike _ 0 (fun _ : Fin 3 => 1) (id : Fin 2 → Fin 2) 1 1 zero_le_one)
    (readsOff_one 0)

end Transformer.CapriMilli.Wide
