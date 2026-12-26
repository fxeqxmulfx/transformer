module

public import Transformer.TwoBases.SelfFound.DescentTilt
public import Transformer.TwoBases.SelfFound.SpeedStrength

/-!
# What pulls a function of a unit towards the leading character

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
fast, on the tables of `TrainingTables`.

At a unit each function is pulled towards what the table holds for the other two. The part of the
pull that is orthogonal to the function turns it. `turning` is the size of this part.

* `turning_sq`: how the gradient splits into the turning part and a part along the function.
* `part_turning`, `wave_turning`: the turning part is at least what the function has beside the
  leading character, times the agreement, minus what the other characters pull.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate RealInnerProductSpace

section Space

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]

/-- The size of the part of a pull that is orthogonal to a vector. -/
noncomputable def turning (vector pull : V) : ℝ :=
  ‖pull - (⟪vector, pull⟫ / ‖vector‖ ^ 2) • vector‖

lemma turning_nonneg (vector pull : V) : 0 ≤ turning vector pull := norm_nonneg _

lemma turning_sq {vector : V} (nonzero : vector ≠ 0) (pull : V) :
    turning vector pull ^ 2 = ‖pull‖ ^ 2 - ⟪vector, pull⟫ ^ 2 / ‖vector‖ ^ 2 := by
  have size_ne : ‖vector‖ ≠ 0 := norm_ne_zero_iff.mpr nonzero
  rw [turning, norm_sub_sq_real, real_inner_smul_right, norm_smul, Real.norm_eq_abs, mul_pow,
    sq_abs, real_inner_comm]
  field_simp
  ring

/-- **The gradient splits** into the turning part and a part along the vector. -/
lemma norm_smul_sub_sq {vector : V} (nonzero : vector ≠ 0) (pull : V) (shrink : ℝ) :
    ‖shrink • vector - pull‖ ^ 2 = turning vector pull ^ 2 +
      (shrink * ‖vector‖ - ⟪vector, pull⟫ / ‖vector‖) ^ 2 := by
  have size_ne : ‖vector‖ ≠ 0 := norm_ne_zero_iff.mpr nonzero
  rw [turning_sq nonzero, norm_sub_sq_real, real_inner_smul_left, norm_smul, Real.norm_eq_abs,
    mul_pow, sq_abs]
  field_simp
  ring

/-- What a vector has beside the leading part turns it, up to what the rest of the pull does. -/
lemma le_turning {vector pull beside others : V}
    (own : ⟪beside, vector⟫ = ‖beside‖ ^ 2) (pulled : ⟪beside, pull⟫ = ⟪beside, others⟫) :
    ⟪vector, pull⟫ / ‖vector‖ ^ 2 * ‖beside‖ - ‖others‖ ≤ turning vector pull := by
  obtain zero | positive := (norm_nonneg beside).eq_or_lt
  · rw [← zero, mul_zero, zero_sub]
    exact (neg_nonpos.mpr (norm_nonneg _)).trans (turning_nonneg _ _)
  · set scale := ⟪vector, pull⟫ / ‖vector‖ ^ 2
    have h := real_inner_le_norm beside (scale • vector - pull)
    have same : ‖scale • vector - pull‖ = turning vector pull := by
      rw [turning, norm_sub_rev]
    have rest := real_inner_le_norm beside others
    rw [inner_sub_right, real_inner_smul_right, own, pulled, same] at h
    refine le_of_mul_le_mul_left ?_ positive
    nlinarith

end Space

variable {A B I : Type*} [Fintype A] [Fintype B] [Fintype I] [DecidableEq I]
  {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {mass : ℝ}

lemma inner_toLp_eq (first second : A → ℂ) :
    ⟪WithLp.toLp 2 first, WithLp.toLp 2 second⟫ = (star first ⬝ᵥ second).re :=
  inner_toLp first second

/-- The squared sizes of the other characters in a sum over the parts. -/
lemma size_sum_erase_sq (parts : IsParts part) (scale : I → ℂ) (function : A → ℂ) (i : I) :
    size (∑ j ∈ univ.erase i, scale j • part j *ᵥ function) ^ 2 =
      ∑ j ∈ univ.erase i, ‖scale j‖ ^ 2 * size (part j *ᵥ function) ^ 2 := by
  have h := size_sum_part parts (fun j => if j = i then 0 else scale j) function
  rw [← sum_erase_add _ _ (mem_univ i), ← sum_erase_add (s := (univ : Finset I))
    (f := fun j => ‖if j = i then 0 else scale j‖ ^ 2 * size (part j *ᵥ function) ^ 2)
      (mem_univ i)] at h
  simp only [ite_true, zero_smul, add_zero, norm_zero, ne_eq, two_ne_zero, not_false_iff, zero_pow,
    zero_mul] at h
  rw [sum_congr rfl fun j hj => by rw [ite_eq_right (ne_of_mem_erase hj)]] at h
  rw [h]
  exact sum_congr rfl fun j hj => by rw [ite_eq_right (ne_of_mem_erase hj)]

/-- **How a function of the first input or of the answer turns**, when the other two functions pull
it along the parts with the weights `scale`. -/
lemma part_turning (parts : IsParts part) (scale : I → ℂ) (function other : A → ℂ) (i : I) :
    (star function ⬝ᵥ ∑ j, scale j • part j *ᵥ other).re / size function ^ 2 *
        √(size function ^ 2 - size (part i *ᵥ function) ^ 2) -
        √(∑ j ∈ univ.erase i, ‖scale j‖ ^ 2 * size (part j *ᵥ other) ^ 2) ≤
      turning (WithLp.toLp 2 function) (WithLp.toLp 2 (∑ j, scale j • part j *ᵥ other)) := by
  set beside := function - part i *ᵥ function with beside_eq
  have silent (vector : A → ℂ) : star beside ⬝ᵥ part i *ᵥ vector = 0 := by
    rw [star_dotProduct_part parts, beside_eq, mulVec_sub, parts.mulVec_component]
    simp
  have own : star beside ⬝ᵥ function = ((size beside ^ 2 : ℝ) : ℂ) := by
    rw [← star_dotProduct_self]
    nth_rewrite 3 [beside_eq]
    rw [dotProduct_sub, silent, sub_zero]
  have size_beside : size beside = √(size function ^ 2 - size (part i *ᵥ function) ^ 2) := by
    rw [← Real.sqrt_sq (size_nonneg beside)]
    congr 1
    have split : size function ^ 2 =
        ‖WithLp.toLp 2 beside + WithLp.toLp 2 (part i *ᵥ function)‖ ^ 2 := by
      rw [← WithLp.toLp_add, norm_toLp, beside_eq, sub_add_cancel]
    rw [norm_add_sq_real, inner_toLp_eq, silent, norm_toLp, norm_toLp] at split
    simp only [Complex.zero_re, mul_zero, add_zero] at split
    linarith
  have others : size (∑ j ∈ univ.erase i, scale j • part j *ᵥ other) =
      √(∑ j ∈ univ.erase i, ‖scale j‖ ^ 2 * size (part j *ᵥ other) ^ 2) := by
    rw [← size_sum_erase_sq parts, Real.sqrt_sq (size_nonneg _)]
  have h := le_turning (vector := WithLp.toLp 2 function)
    (pull := WithLp.toLp 2 (∑ j, scale j • part j *ᵥ other)) (beside := WithLp.toLp 2 beside)
    (others := WithLp.toLp 2 (∑ j ∈ univ.erase i, scale j • part j *ᵥ other))
    (by rw [inner_toLp_eq, own, Complex.ofReal_re, norm_toLp])
    (by
      rw [inner_toLp_eq, inner_toLp_eq, ← sum_erase_add _ _ (mem_univ i), dotProduct_add,
        dotProduct_smul, silent, smul_zero, add_zero])
  rw [inner_toLp_eq, norm_toLp, norm_toLp, norm_toLp, size_beside, others] at h
  exact h

/-- **How a function of the second input turns**, when the other two functions pull it along the
waves with the weights `scale`. -/
lemma wave_turning (waves : IsOrthogonal wave mass) (scale : I → ℂ) (function : B → ℂ) (i : I) :
    (star function ⬝ᵥ ∑ j, scale j • wave j).re / size function ^ 2 *
        √(size function ^ 2 - ‖amount wave function i‖ ^ 2 / mass) -
        √(mass * ∑ j ∈ univ.erase i, ‖scale j‖ ^ 2) ≤
      turning (WithLp.toLp 2 function) (WithLp.toLp 2 (∑ j, scale j • wave j)) := by
  have mass_ne : (mass : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr waves.mass_pos.ne'
  set lead := (amount wave function i / mass) • wave i with lead_eq
  set beside := function - lead with beside_eq
  have wave_self : star (wave i) ⬝ᵥ wave i = mass := (waves.inner i i).trans (ite_eq_left rfl)
  have silent : star beside ⬝ᵥ wave i = 0 := by
    have amount_eq : star function ⬝ᵥ wave i = conj (amount wave function i) := by
      simp only [amount, map_sum, map_mul, Complex.conj_conj, dotProduct, Pi.star_apply,
        RCLike.star_def]
      exact sum_congr rfl fun b _ => mul_comm _ _
    rw [beside_eq, lead_eq, star_sub, sub_dotProduct, amount_eq, star_smul, smul_dotProduct,
      wave_self, RCLike.star_def, map_div₀, Complex.conj_ofReal, smul_eq_mul,
      div_mul_cancel₀ _ mass_ne, sub_self]
  have silent_lead : star beside ⬝ᵥ lead = 0 := by rw [lead_eq, dotProduct_smul, silent, smul_zero]
  have own : star beside ⬝ᵥ function = ((size beside ^ 2 : ℝ) : ℂ) := by
    rw [← star_dotProduct_self]
    nth_rewrite 3 [beside_eq]
    rw [dotProduct_sub, silent_lead, sub_zero]
  have size_beside : size beside = √(size function ^ 2 - ‖amount wave function i‖ ^ 2 / mass) := by
    rw [← Real.sqrt_sq (size_nonneg beside)]
    congr 1
    have split : size function ^ 2 = ‖WithLp.toLp 2 beside + WithLp.toLp 2 lead‖ ^ 2 := by
      rw [← WithLp.toLp_add, norm_toLp, beside_eq, sub_add_cancel]
    have size_lead : size lead ^ 2 = ‖amount wave function i‖ ^ 2 / mass := by
      rw [lead_eq, size_smul, size_wave waves, mul_pow, Real.sq_sqrt waves.mass_pos.le, norm_div,
        Complex.norm_real, Real.norm_of_nonneg waves.mass_pos.le]
      field_simp [waves.mass_pos.ne']
    rw [norm_add_sq_real, inner_toLp_eq, silent_lead, norm_toLp, norm_toLp, size_lead] at split
    simp only [Complex.zero_re, mul_zero, add_zero] at split
    linarith
  have others : size (∑ j ∈ univ.erase i, scale j • wave j) =
      √(mass * ∑ j ∈ univ.erase i, ‖scale j‖ ^ 2) := by
    have h := size_sum_wave waves fun j => if j = i then 0 else scale j
    rw [← sum_erase_add _ _ (mem_univ i), ← sum_erase_add (s := (univ : Finset I))
      (f := fun j => ‖if j = i then 0 else scale j‖ ^ 2) (mem_univ i)] at h
    simp only [ite_true, zero_smul, add_zero, norm_zero, ne_eq, two_ne_zero, not_false_iff,
      zero_pow] at h
    rw [sum_congr rfl fun j hj => by rw [ite_eq_right (ne_of_mem_erase hj)],
      sum_congr (g := fun j => ‖scale j‖ ^ 2) rfl
        fun j hj => by rw [ite_eq_right (ne_of_mem_erase hj)]] at h
    rw [← h, Real.sqrt_sq (size_nonneg _)]
  have h := le_turning (vector := WithLp.toLp 2 function)
    (pull := WithLp.toLp 2 (∑ j, scale j • wave j)) (beside := WithLp.toLp 2 beside)
    (others := WithLp.toLp 2 (∑ j ∈ univ.erase i, scale j • wave j))
    (by rw [inner_toLp_eq, own, Complex.ofReal_re, norm_toLp])
    (by
      rw [inner_toLp_eq, inner_toLp_eq, ← sum_erase_add _ _ (mem_univ i), dotProduct_add,
        dotProduct_smul, silent, smul_zero, add_zero])
  rw [inner_toLp_eq, norm_toLp, norm_toLp, norm_toLp, size_beside, others] at h
  exact h

end Transformer.TwoBases.SelfFound
