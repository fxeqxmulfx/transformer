module

public import Transformer.TwoBases.SelfFound.SpeedExact

/-!
# A unit with little missing is near one whole character of the labels

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
fast, on the data of a layer.

`norm_sub_piece_sq_le`: let at most a quarter be missing, and let `i` be the leading character. What
the unit adds to the scores is near a piece of the labels: the wave `i` times the projection onto
the line of `part i` that the function of the first input points to. The squared distance is at most
five times what is missing. The labels without this piece have the same form, with one dimension
less (`formData_sub_piece`).
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate RealInnerProductSpace

variable {A B D I : Type*} [Fintype A] [Fintype B] [Fintype D] [Fintype I] [DecidableEq A]
  [DecidableEq I] {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {features : D → A → ℂ}
  {mass featureMass : ℝ} {unit : ProductUnit A B A} {i : I}

omit [Fintype B] [Fintype I] [DecidableEq A] in
/-- One line alone is a family of parts. -/
lemma isParts_single {function : A → ℂ} (nonzero : function ≠ 0) (i : I) :
    IsParts (Pi.single i (lineOf function) : I → Matrix A A ℂ) where
  adjoint j := by
    obtain rfl | other := eq_or_ne j i
    · rw [Pi.single_eq_same, lineOf_adjoint]
    · rw [Pi.single_eq_of_ne other, conjTranspose_zero]
  product j k := by
    obtain rfl | other := eq_or_ne j i
    · rw [Pi.single_eq_same]
      obtain rfl | next := eq_or_ne j k
      · rw [Pi.single_eq_same, lineOf_mul_self nonzero, ite_eq_left rfl]
      · rw [Pi.single_eq_of_ne next.symm, mul_zero, ite_eq_right next]
    · rw [Pi.single_eq_of_ne other, zero_mul, ite_self]

omit [Fintype B] [Fintype I] [DecidableEq A] in
/-- The projection onto the line that a function points to in one part gives that function. -/
lemma lineOf_mulVec (parts : IsParts part) (function : A → ℂ) (nonzero : part i *ᵥ function ≠ 0) :
    lineOf (part i *ᵥ function) *ᵥ function = part i *ᵥ function := by
  have paired : star (part i *ᵥ function) ⬝ᵥ function =
      star (part i *ᵥ function) ⬝ᵥ (part i *ᵥ function) := by
    rw [← star_dotProduct_part parts, star_mulVec, parts.adjoint, dotProduct_mulVec]
  rw [lineOf, smul_mulVec, vecMulVec_mulVec, paired, op_smul_eq_smul, smul_smul,
    inv_mul_cancel₀ (star_dotProduct_self_ne_zero nonzero), one_smul]

omit [Fintype B] [Fintype D] [DecidableEq A] in
/-- **The labels without one piece keep their form.** -/
lemma formData_sub_piece (features : D → A → ℂ) (wave : I → B → ℂ) (part : I → Matrix A A ℂ) (i : I)
    (function : A → ℂ) : formData features wave part -
      formData features wave (Pi.single i (lineOf function)) =
        formData features wave (takeOut part i function) := by
  funext d b c
  simp only [Pi.sub_apply, formData, ← sum_sub_distrib, ← mul_sub, formTable, takeOut]
  refine sum_congr rfl fun a _ => ?_
  congr 1
  refine sum_congr rfl fun j _ => ?_
  obtain rfl | h := eq_or_ne j i
  · rw [Pi.single_eq_same, Function.update_self, Matrix.sub_apply]
  · rw [Pi.single_eq_of_ne h, Function.update_of_ne h, Matrix.zero_apply, sub_zero]

/-- The size of one piece of the labels. -/
lemma norm_piece_sq (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass) {function : A → ℂ}
    (nonzero : function ≠ 0) (i : I) :
    ‖tensorOf (formData features wave (Pi.single i (lineOf function)))‖ ^ 2 =
      featureMass * mass := by
  have size_ne : size function ≠ 0 := fun zero => star_dotProduct_self_ne_zero nonzero (by
    rw [star_dotProduct_self, zero]
    simp)
  have same : formData features wave (Pi.single i (lineOf function)) = contribution features
      (function, wave i, (star function ⬝ᵥ function)⁻¹ • star function) := by
    funext d b c
    have table (a : A) : formTable wave (Pi.single i (lineOf function)) a b c =
        wave i b * lineOf function a c := by
      rw [formTable, sum_eq_single i (fun j _ h => by rw [Pi.single_eq_of_ne h]; simp) (by simp),
        Pi.single_eq_same]
    simp only [formData, table]
    simp only [contribution, lineOf, Pi.smul_apply, Matrix.smul_apply,
      vecMulVec_apply, smul_eq_mul, sum_mul]
    exact sum_congr rfl fun a _ => by ring
  have last : size ((star function ⬝ᵥ function)⁻¹ • star function) = (size function)⁻¹ := by
    rw [size_smul, star_dotProduct_self, size_star, norm_inv, Complex.norm_real,
      Real.norm_of_nonneg (sq_nonneg _)]
    field_simp
  rw [same, norm_contribution_sq orthogonal, volume3]
  simp only [size_wave waves, last]
  rw [mul_right_comm, mul_inv_cancel₀ size_ne, one_mul, Real.sq_sqrt waves.mass_pos.le]

/-- **A unit with little missing is near one piece of the labels.** -/
lemma norm_sub_piece_sq_le (parts : IsParts part) (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass)
    (led : IsLed wave part mass unit i) :
    part i *ᵥ unit.1 ≠ 0 ∧ ‖tensorOf (contribution features unit) - tensorOf (formData features wave
      (Pi.single i (lineOf (part i *ᵥ unit.1))))‖ ^ 2 ≤
        5 * (featureMass * missing wave part mass unit) := by
  obtain ⟨one, two, three⟩ := led.sizes_pos waves
  have root_pos := Real.sqrt_pos.mpr waves.mass_pos
  have root_sq := Real.sq_sqrt waves.mass_pos.le
  have volume_pos : 0 < volume3 unit := mul_pos (mul_pos one two) three
  have nonzero : part i *ᵥ unit.1 ≠ 0 := fun zero => by
    have h := led.agreement_pos.trans_le led.first
    rw [partShare, zero] at h
    simp [size] at h
  refine ⟨nonzero, ?_⟩
  have single := isParts_single nonzero i
  have own : correlation (formTable wave (Pi.single i (lineOf (part i *ᵥ unit.1)))) unit =
      share wave part unit i := by
    have form := correlation_form (wave := wave) single 1 unit
    rw [Complex.ofReal_one, one_smul, one_mul] at form
    rw [form, sum_eq_single i (fun j _ other => by
      rw [share, Pi.single_eq_of_ne other]; simp) (by simp), share, share, Pi.single_eq_same,
      lineOf_mulVec parts unit.1 nonzero]
  have others : correlation (formTable wave part) unit - share wave part unit i ≤
      √mass * volume3 unit * ((1 - agreementOf wave part mass unit ^ 2) / 2) := by
    have form := correlation_form (wave := wave) parts 1 unit
    rw [Complex.ofReal_one, one_smul, one_mul] at form
    rw [form, ← add_sum_erase _ _ (mem_univ i), add_sub_cancel_left]
    have h := sum_others_le (isShare_part parts unit.1) (isShare_wave waves unit.2.1)
      (isShare_part parts (star unit.2.2)) led.agreement_pos.le led.agreement_large led.first
      led.second led.third
    refine le_trans ?_ (mul_le_mul_of_nonneg_left h (mul_pos root_pos volume_pos).le)
    rw [mul_sum]
    refine sum_le_sum fun j _ => ((le_abs_self _).trans (abs_share_le parts unit j)).trans_eq ?_
    rw [partShare, waveShare, partShare, size_star, volume3]
    field_simp
  rw [norm_sub_sq_real, real_inner_comm, norm_contribution_sq orthogonal,
    inner_contribution orthogonal, norm_piece_sq waves orthogonal nonzero, own]
  have gain_pos := orthogonal.mass_pos
  have rest_nonneg : 0 ≤ 1 - agreementOf wave part mass unit ^ 2 := by
    nlinarith [led.agreement_pos, led.agreement_le_one]
  have volume_le := mul_le_mul_of_nonneg_left led.volume_le root_pos.le
  have scaled := mul_le_mul_of_nonneg_right volume_le (div_nonneg rest_nonneg zero_le_two)
  have total := missing_eq (part := part) (unit := unit) waves volume_pos.ne'
  have square := sq_nonneg (volume3 unit - √mass * agreementOf wave part mass unit)
  have key : volume3 unit ^ 2 - 2 * share wave part unit i + mass ≤
      5 * missing wave part mass unit := by
    have plain : missing wave part mass unit =
      1 / 2 * (volume3 unit ^ 2 - 2 * correlation (formTable wave part) unit + mass) := rfl
    nlinarith
  have := mul_le_mul_of_nonneg_left key gain_pos.le
  linarith

end Transformer.TwoBases.SelfFound
