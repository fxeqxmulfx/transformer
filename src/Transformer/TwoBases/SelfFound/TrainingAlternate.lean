module

public import Transformer.TwoBases.SelfFound.TrainingForm

/-!
# One round of training in coordinates

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
rule `alternation` of `TrainingDefs` on a table of `TrainingForm`.

The training knows nothing of characters, but one may follow it in their coordinates. The function
of the first input has a component `part i *ᵥ left` for each character `i`, and the function of the
second input an amount `amount wave right i`. `alternate_eq` (`TrainingRound`) says what one round
does to them: the component is multiplied by the square of the amount, and the amount by its own
square and the square of the component. The directions and the phases stay. All characters evolve
apart, up to the common scale that `normalized` sets.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate

variable {A B I : Type*} [Fintype A] [Fintype B] [Fintype I] [DecidableEq I]

section Size

omit [Fintype B] [Fintype I] [DecidableEq I]

lemma size_sq (function : A → ℂ) : size function ^ 2 = ∑ x, ‖function x‖ ^ 2 :=
  Real.sq_sqrt (sum_nonneg fun _ _ => sq_nonneg _)

lemma size_nonneg (function : A → ℂ) : 0 ≤ size function := Real.sqrt_nonneg _

lemma size_eq_zero_iff (function : A → ℂ) : size function = 0 ↔ function = 0 := by
  rw [← sq_eq_zero_iff, size_sq, sum_eq_zero_iff_of_nonneg fun _ _ => sq_nonneg _]
  simp [funext_iff]

lemma size_pos {function : A → ℂ} (nonzero : function ≠ 0) : 0 < size function :=
  (size_nonneg _).lt_of_ne' fun h => nonzero ((size_eq_zero_iff _).mp h)

lemma size_smul (scale : ℂ) (function : A → ℂ) :
    size (scale • function) = ‖scale‖ * size function := by
  rw [size, size, ← Real.sqrt_sq (norm_nonneg scale), ← Real.sqrt_mul (sq_nonneg _), mul_sum]
  simp [mul_pow]

lemma size_star (function : A → ℂ) : size (star function) = size function := by
  simp [size]

lemma star_dotProduct_self (function : A → ℂ) :
    star function ⬝ᵥ function = ((size function ^ 2 : ℝ) : ℂ) := by
  rw [size_sq]
  simp [dotProduct, Complex.conj_mul']

/-- A positive factor does not change the function of size `1`. -/
lemma normalized_smul {scale : ℝ} (scale_pos : 0 < scale) (function : A → ℂ) :
    normalized ((scale : ℂ) • function) = normalized function := by
  have h : (scale : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr scale_pos.ne'
  rw [normalized, normalized, size_smul, Complex.norm_real, Real.norm_of_nonneg scale_pos.le,
    smul_smul]
  congr 1
  push_cast
  rw [mul_inv, mul_right_comm, inv_mul_cancel₀ h, one_mul]

lemma normalized_star (function : A → ℂ) :
    normalized (star function) = star (normalized function) := by
  rw [normalized, normalized, size_star, star_smul]
  simp

end Size

variable {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {mass gain : ℝ}

omit [Fintype B] [Fintype I] in
/-- The components of a function in the spaces of the parts belong to one part each. -/
lemma IsParts.mulVec_component (parts : IsParts part) (function : A → ℂ) (i j : I) :
    part i *ᵥ (part j *ᵥ function) = if i = j then part j *ᵥ function else 0 := by
  rw [mulVec_mulVec, parts.product]
  split_ifs with h
  · rw [h]
  · exact zero_mulVec _

omit [Fintype B] in
/-- A part reads its own direction out of a sum. -/
lemma mulVec_sum_direction {direction : I → A → ℂ}
    (directions : ∀ i j, part i *ᵥ direction j = if i = j then direction j else 0)
    (scale : I → ℂ) (i : I) :
    part i *ᵥ ∑ j, scale j • direction j = scale i • direction i := by
  simp only [mulVec_sum, mulVec_smul, directions]
  simp

lemma amount_sum_wave (waves : IsOrthogonal wave mass) (scale : I → ℂ) (i : I) :
    amount wave (∑ j, scale j • wave j) i = scale i * mass := by
  have h (j : I) : ∑ b, conj (wave i b) * (scale j * wave j b) =
      if i = j then scale j * mass else 0 := amount_smul_wave waves (scale j) j i
  simp only [amount, Finset.sum_apply, Pi.smul_apply, smul_eq_mul, mul_sum]
  rw [sum_comm]
  simp [h]

omit [Fintype I] in
lemma star_dotProduct_part (parts : IsParts part) (left right : A → ℂ) (i : I) :
    star left ⬝ᵥ part i *ᵥ right = star (part i *ᵥ left) ⬝ᵥ (part i *ᵥ right) := by
  rw [star_mulVec, parts.adjoint, dotProduct_mulVec, dotProduct_mulVec, vecMul_vecMul,
    parts.mul_self]

/-- The best function of the answer, in the coordinates of the characters. -/
lemma pullAnswer_form (parts : IsParts part) (gain : ℝ) (left : A → ℂ) (right : B → ℂ) :
    pullAnswer ((gain : ℂ) • formTable wave part) left right =
      (gain : ℂ) • star (∑ i, amount wave right i • part i *ᵥ left) := by
  funext c
  have adjoint (i : I) (a : A) : part i a c = conj (part i c a) := by
    rw [← RCLike.star_def, ← conjTranspose_apply, parts.adjoint]
  calc _ = gain * ∑ a, conj (left a) * ∑ b, formTable wave part a b c * conj (right b) := by
        simp only [pullAnswer, Pi.smul_apply, smul_eq_mul, mul_sum]
        exact sum_congr rfl fun a _ => sum_congr rfl fun b _ => by ring
    _ = _ := by
        simp only [sum_formTable_mul_conj, Pi.smul_apply, smul_eq_mul, Pi.star_apply,
          Finset.sum_apply, star_sum, star_mul', mulVec, dotProduct, mul_sum]
        rw [sum_comm]
        refine sum_congr rfl fun i _ => sum_congr rfl fun a _ => ?_
        rw [adjoint]
        simp only [RCLike.star_def]
        ring

omit [DecidableEq I] in
/-- The best function of the first input, in the coordinates of the characters. -/
lemma pullLeft_form (gain : ℝ) (right : B → ℂ) (out : A → ℂ) :
    pullLeft ((gain : ℂ) • formTable wave part) right out =
      (gain : ℂ) • ∑ i, conj (amount wave right i) • part i *ᵥ star out := by
  funext a
  calc _ = gain * ∑ c, conj (out c) * ∑ b, formTable wave part a b c * conj (right b) := by
        simp only [pullLeft, Pi.smul_apply, smul_eq_mul, mul_sum]
        rw [sum_comm]
        exact sum_congr rfl fun c _ => sum_congr rfl fun b _ => by ring
    _ = _ := by
        simp only [sum_formTable_mul_conj, Pi.smul_apply, smul_eq_mul, Pi.star_apply,
          Finset.sum_apply, mulVec, dotProduct, mul_sum, RCLike.star_def]
        rw [sum_comm]
        exact sum_congr rfl fun i _ => sum_congr rfl fun c _ => by ring

omit [Fintype B] [DecidableEq I] in
/-- The best function of the second input, in the coordinates of the characters. -/
lemma pullRight_form (gain : ℝ) (left out : A → ℂ) :
    pullRight ((gain : ℂ) • formTable wave part) left out =
      (gain : ℂ) • ∑ i, (star left ⬝ᵥ part i *ᵥ star out) • wave i := by
  funext b
  simp only [pullRight, formTable, Pi.smul_apply, smul_eq_mul, Finset.sum_apply, mulVec,
    dotProduct, Pi.star_apply, RCLike.star_def, mul_sum, sum_mul]
  calc _ = ∑ a, ∑ i, ∑ c, gain * (wave i b * part i a c) * (conj (left a) * conj (out c)) :=
        sum_congr rfl fun a _ => sum_comm
    _ = _ := by
        rw [sum_comm]
        exact sum_congr rfl fun i _ => sum_congr rfl fun a _ => sum_congr rfl fun c _ => by ring

end Transformer.TwoBases.SelfFound
