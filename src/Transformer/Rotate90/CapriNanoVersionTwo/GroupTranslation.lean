module

public import Mathlib.Analysis.Calculus.ContDiff.Operations
public import Mathlib.Analysis.SpecialFunctions.Sqrt
public import Mathlib.Algebra.BigOperators.Field
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Ring

/-!
# An exact translate of one normalized group

Source `experiments/capri_nano/global_smoothness.md`, §2.
The compact coordinates are the normalized components and the reciprocal
raw radius. The new denominator at zero displacement is one even for
coordinates that do not represent any raw vector.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

variable {Channel : Type*} [Fintype Channel]

/-- Global smoothness note, (4). The offset includes the table width
when the mean square is used in the denominator. -/
noncomputable def groupRadius (offset : ℝ) (weight : Channel → ℝ) : ℝ :=
  Real.sqrt (offset + ∑ channel, weight channel ^ 2)

/-- The direction before multiplying a normalized table row by `√32`. -/
noncomputable def groupDirection (offset : ℝ) (weight : Channel → ℝ) (channel : Channel) : ℝ :=
  weight channel / groupRadius offset weight

/-- Global smoothness note, (5). Ratio of squared radii for a real state.
This polynomial also makes sense on the entire enclosing box. -/
noncomputable def translatedSquare (direction : Channel → ℝ) (inverse : ℝ)
    (change : Channel → ℝ) : ℝ :=
  1 + ∑ channel, ((direction channel + inverse * change channel) ^ 2 -
    direction channel ^ 2)

/-- Global smoothness note, (5). Translate first, then normalize. -/
noncomputable def translatedDirection (direction : Channel → ℝ) (inverse : ℝ)
    (change : Channel → ℝ) (channel : Channel) : ℝ :=
  (direction channel + inverse * change channel) /
    Real.sqrt (translatedSquare direction inverse change)

/-- Global smoothness note, (4). The pair used to represent a group lies
in an offset-dependent compact box, even as its radius diverges. -/
theorem groupCoordinatesBounded {offset : ℝ} (positive : 0 < offset)
    (weight : Channel → ℝ) :
    (∀ channel, |groupDirection offset weight channel| ≤ 1) ∧
    0 ≤ (groupRadius offset weight)⁻¹ ∧
    (groupRadius offset weight)⁻¹ ≤ (Real.sqrt offset)⁻¹ := by
  have sumPositive : 0 ≤ ∑ channel, weight channel ^ 2 :=
    Finset.sum_nonneg fun _ _ => sq_nonneg _
  have radiusPositive : 0 < groupRadius offset weight :=
    Real.sqrt_pos.mpr (add_pos_of_pos_of_nonneg positive sumPositive)
  refine ⟨?_, inv_nonneg.mpr radiusPositive.le, ?_⟩
  · intro channel
    rw [groupDirection, abs_div, abs_of_pos radiusPositive, div_le_one radiusPositive]
    have component : weight channel ^ 2 ≤ ∑ index, weight index ^ 2 :=
      Finset.single_le_sum (f := fun index => weight index ^ 2)
        (fun _ _ => sq_nonneg _) (Finset.mem_univ channel)
    rw [← Real.sqrt_sq_eq_abs]
    exact Real.sqrt_le_sqrt (le_trans component (le_add_of_nonneg_left positive.le))
  · exact inv_anti₀ (Real.sqrt_pos.mpr positive)
      (Real.sqrt_le_sqrt (le_add_of_nonneg_right sumPositive))

example : (∀ channel, |groupDirection 1 (fun _ : Fin 2 => 3) channel| ≤ 1) ∧
    0 ≤ (groupRadius 1 (fun _ : Fin 2 => 3))⁻¹ ∧
    (groupRadius 1 (fun _ : Fin 2 => 3))⁻¹ ≤ (Real.sqrt 1)⁻¹ :=
  groupCoordinatesBounded zero_lt_one _

/-- Global smoothness note, (6). The compact formula gives the exact
normalized group for every finite displacement. -/
theorem groupTranslationExact {offset : ℝ} (positive : 0 < offset)
    (weight change : Channel → ℝ) :
    translatedDirection (groupDirection offset weight) (groupRadius offset weight)⁻¹ change =
      groupDirection offset (fun index => weight index + change index) := by
  have squarePositive : 0 < offset + ∑ index, weight index ^ 2 :=
    add_pos_of_pos_of_nonneg positive (Finset.sum_nonneg fun _ _ => sq_nonneg _)
  have nextPositive : 0 < offset + ∑ index, (weight index + change index) ^ 2 :=
    add_pos_of_pos_of_nonneg positive (Finset.sum_nonneg fun _ _ => sq_nonneg _)
  have radiusPositive : 0 < groupRadius offset weight := Real.sqrt_pos.mpr squarePositive
  have ratio : translatedSquare (groupDirection offset weight)
      (groupRadius offset weight)⁻¹ change =
      (offset + ∑ index, (weight index + change index) ^ 2) / groupRadius offset weight ^ 2 := by
    simp only [translatedSquare, groupDirection, inv_mul_eq_div, ← add_div,
      div_pow, Finset.sum_sub_distrib, ← Finset.sum_div]
    have square : groupRadius offset weight ^ 2 = offset + ∑ index, weight index ^ 2 :=
      Real.sq_sqrt squarePositive.le
    rw [square]
    field_simp
    ring
  funext channel
  rw [translatedDirection, ratio, Real.sqrt_div nextPositive.le, Real.sqrt_sq radiusPositive.le,
    groupDirection, groupDirection, inv_mul_eq_div, ← add_div,
    div_div_div_cancel_right₀ radiusPositive.ne', groupRadius]

example : translatedDirection (groupDirection 1 (fun _ : Fin 2 => 3))
    (groupRadius 1 (fun _ : Fin 2 => 3))⁻¹ (fun _ => -2) =
    groupDirection 1 (fun _ => 3 + -2) :=
  groupTranslationExact zero_lt_one _ _

variable {Domain : Type*} [NormedAddCommGroup Domain] [NormedSpace ℝ Domain]

/-- Global smoothness note, §2 after (6). At zero displacement
the polynomial denominator equals one for every direction and inverse. -/
theorem groupTranslationSmooth {point : Domain} {direction change : Domain → Channel → ℝ}
    {inverse : Domain → ℝ}
    (directionSmooth : ∀ index, ContDiffAt ℝ 2 (fun state => direction state index) point)
    (inverseSmooth : ContDiffAt ℝ 2 inverse point)
    (changeSmooth : ∀ index, ContDiffAt ℝ 2 (fun state => change state index) point)
    (vanishes : ∀ index, change point index = 0) (channel : Channel) :
    ContDiffAt ℝ 2
      (fun state => translatedDirection (direction state) (inverse state) (change state) channel)
      point := by
  have numerator := fun index => (directionSmooth index).add (inverseSmooth.mul (changeSmooth index))
  have ratioSmooth : ContDiffAt ℝ 2
      (fun state => translatedSquare (direction state) (inverse state) (change state)) point := by
    unfold translatedSquare
    refine contDiffAt_const.add (ContDiffAt.sum ?_)
    intro index _
    exact ((numerator index).pow 2).sub ((directionSmooth index).pow 2)
  have ratioOne : translatedSquare (direction point) (inverse point) (change point) = 1 := by
    simp only [translatedSquare, vanishes, mul_zero, add_zero, sub_self, Finset.sum_const_zero]
  have nonzero : translatedSquare (direction point) (inverse point) (change point) ≠ 0 :=
    by rw [ratioOne]; exact one_ne_zero
  exact (numerator channel).fun_div (ratioSmooth.sqrt nonzero)
    (by rw [ratioOne, Real.sqrt_one]; exact one_ne_zero)

example : ContDiffAt ℝ 2
    (fun state : ℝ =>
      translatedDirection (fun _ : Fin 2 => state) 1 (fun _ => state) 0) 0 :=
  groupTranslationSmooth (direction := fun state _ => state)
    (inverse := fun _ => 1) (change := fun state _ => state)
    (fun _ => contDiffAt_id) contDiffAt_const (fun _ => contDiffAt_id) (fun _ => rfl) _

end Transformer.Rotate90.CapriNanoVersionTwo
