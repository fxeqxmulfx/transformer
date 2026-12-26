module

public import Transformer.TwoBases.SelfFound.SpeedLeader
public import Transformer.TwoBases.SelfFound.SpeedPull

/-!
# A unit that has won three quarters has a leading character

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
fast, on the tables of `TrainingTables`.

No unit can lower half the squared error against such a table by more than `mass / 2`. `missing` is
what is left of this amount. `IsLed` collects what is known when at most a quarter is missing: the
three sizes have a product of the right order, the agreement of the three functions with the table
is at least `√(3 / 4)`, and one character holds at least this share of each function
(`isLed_of_missing`).
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate

variable {A B I : Type*} [Fintype A] [Fintype B] [Fintype I] [DecidableEq I]
  {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {mass : ℝ} {unit : ProductUnit A B A}

/-- The product of the three sizes of a unit. -/
noncomputable def volume3 (unit : ProductUnit A B A) : ℝ :=
  size unit.1 * size unit.2.1 * size unit.2.2

/-- What a unit has still to win against a table of characters. -/
noncomputable def missing (wave : I → B → ℂ) (part : I → Matrix A A ℂ) (mass : ℝ)
    (unit : ProductUnit A B A) : ℝ :=
  1 / 2 * (volume3 unit ^ 2 - 2 * correlation (formTable wave part) unit + mass)

/-- The correlation with the table relative to the largest possible one. -/
noncomputable def agreementOf (wave : I → B → ℂ) (part : I → Matrix A A ℂ) (mass : ℝ)
    (unit : ProductUnit A B A) : ℝ :=
  correlation (formTable wave part) unit / (√mass * volume3 unit)

/-- The share of a character in a function of the first input or of the answer. -/
noncomputable def partShare (part : I → Matrix A A ℂ) (function : A → ℂ) (i : I) : ℝ :=
  size (part i *ᵥ function) / size function

/-- The share of a character in a function of the second input. -/
noncomputable def waveShare (wave : I → B → ℂ) (mass : ℝ) (function : B → ℂ) (i : I) : ℝ :=
  ‖amount wave function i‖ / (√mass * size function)

lemma volume3_nonneg (unit : ProductUnit A B A) : 0 ≤ volume3 unit :=
  mul_nonneg (mul_nonneg (size_nonneg _) (size_nonneg _)) (size_nonneg _)

omit [Fintype B] in
lemma isShare_part (parts : IsParts part) (function : A → ℂ) : IsShare (partShare part function) :=
  ⟨fun _ => div_nonneg (size_nonneg _) (size_nonneg _), by
    simp only [partShare, div_pow, ← sum_div]
    exact div_le_one_of_le₀ (sum_size_part_le parts function) (sq_nonneg _)⟩

omit [Fintype A] in
/-- Bessel's inequality for the waves. -/
lemma sum_amount_sq_le (waves : IsOrthogonal wave mass) (function : B → ℂ) :
    ∑ i, ‖amount wave function i‖ ^ 2 ≤ mass * size function ^ 2 := by
  set total := ∑ i, ‖amount wave function i‖ ^ 2 with total_eq
  have total_nonneg : 0 ≤ total := sum_nonneg fun _ _ => sq_nonneg _
  have size_sum := size_sum_wave waves (amount wave function)
  rw [← total_eq] at size_sum
  have pairing :
      (∑ b, conj (function b) * (∑ i, amount wave function i • wave i) b).re = total := by
    change (star function ⬝ᵥ ∑ i, amount wave function i • wave i).re = _
    rw [dotProduct_sum, Complex.re_sum]
    refine sum_congr rfl fun i _ => ?_
    have amount_eq : star function ⬝ᵥ wave i = conj (amount wave function i) := by
      simp only [amount, map_sum, map_mul, Complex.conj_conj, dotProduct, Pi.star_apply,
        RCLike.star_def]
      exact sum_congr rfl fun b _ => mul_comm _ _
    rw [dotProduct_smul, amount_eq, smul_eq_mul, Complex.mul_conj', ← Complex.ofReal_pow,
      Complex.ofReal_re]
  have bound := (Complex.re_le_norm _).trans
    (norm_pairing_le function (∑ i, amount wave function i • wave i))
  rw [pairing] at bound
  have square := pow_le_pow_left₀ total_nonneg bound 2
  rw [mul_pow, size_sum] at square
  obtain zero | positive := total_nonneg.eq_or_lt
  · rw [← zero]
    exact mul_nonneg waves.mass_pos.le (sq_nonneg _)
  · refine le_of_mul_le_mul_left ?_ positive
    linarith

omit [Fintype A] in
lemma isShare_wave (waves : IsOrthogonal wave mass) (function : B → ℂ) :
    IsShare (waveShare wave mass function) :=
  ⟨fun _ => div_nonneg (norm_nonneg _) (mul_nonneg (Real.sqrt_nonneg _) (size_nonneg _)), by
    simp only [waveShare, div_pow, ← sum_div, mul_pow, Real.sq_sqrt waves.mass_pos.le]
    exact div_le_one_of_le₀ (sum_amount_sq_le waves function)
      (mul_nonneg waves.mass_pos.le (sq_nonneg _))⟩

omit [Fintype I] in
/-- What a character adds to the correlation is at most the product of its three parts. -/
lemma abs_share_le (parts : IsParts part) (unit : ProductUnit A B A) (i : I) :
    |share wave part unit i| ≤ size (part i *ᵥ unit.1) * ‖amount wave unit.2.1 i‖ *
      size (part i *ᵥ star unit.2.2) := by
  have turned : unit.2.2 ⬝ᵥ part i *ᵥ unit.1 =
      star (part i *ᵥ star unit.2.2) ⬝ᵥ (part i *ᵥ unit.1) := by
    rw [← star_dotProduct_part parts, star_star]
  rw [share]
  refine (Complex.abs_re_le_norm _).trans ?_
  rw [norm_mul, turned]
  have h := mul_le_mul_of_nonneg_left
    (norm_pairing_le (part i *ᵥ star unit.2.2) (part i *ᵥ unit.1))
    (norm_nonneg (amount wave unit.2.1 i))
  refine h.trans_eq ?_
  ring

/-- What is known of a unit that has won most of what it can win. -/
structure IsLed (wave : I → B → ℂ) (part : I → Matrix A A ℂ) (mass : ℝ) (unit : ProductUnit A B A)
    (i : I) : Prop where
  /-- The product of the sizes is not small. -/
  volume_ge : √mass / 2 ≤ volume3 unit
  /-- It is not large. -/
  volume_le : volume3 unit ≤ 3 / 2 * √mass
  /-- The agreement is positive. -/
  agreement_pos : 0 < agreementOf wave part mass unit
  /-- It is at least `√(3 / 4)`. -/
  agreement_large : 3 / 4 ≤ agreementOf wave part mass unit ^ 2
  /-- It is at most `1`. -/
  agreement_le_one : agreementOf wave part mass unit ≤ 1
  /-- The character leads in the function of the first input. -/
  first : agreementOf wave part mass unit ≤ partShare part unit.1 i
  /-- It leads in the function of the second input. -/
  second : agreementOf wave part mass unit ≤ waveShare wave mass unit.2.1 i
  /-- It leads in the function of the answer. -/
  third : agreementOf wave part mass unit ≤ partShare part (star unit.2.2) i

/-- What is missing, in the product of the sizes and the agreement. -/
lemma missing_eq (waves : IsOrthogonal wave mass) (volume_ne : volume3 unit ≠ 0) :
    missing wave part mass unit =
      1 / 2 * ((volume3 unit - √mass * agreementOf wave part mass unit) ^ 2 +
        mass * (1 - agreementOf wave part mass unit ^ 2)) := by
  have root_ne : √mass ≠ 0 := (Real.sqrt_pos.mpr waves.mass_pos).ne'
  have own : correlation (formTable wave part) unit =
      agreementOf wave part mass unit * (√mass * volume3 unit) := by
    rw [agreementOf, div_mul_cancel₀ _ (mul_ne_zero root_ne volume_ne)]
  rw [missing, own]
  linear_combination (-agreementOf wave part mass unit ^ 2 / 2) * Real.sq_sqrt waves.mass_pos.le

/-- **A unit with at most a quarter missing has a leading character.** -/
lemma isLed_of_missing (parts : IsParts part) (waves : IsOrthogonal wave mass)
    (small : missing wave part mass unit ≤ mass / 8) : ∃ i, IsLed wave part mass unit i := by
  have root_pos := Real.sqrt_pos.mpr waves.mass_pos
  have root_sq := Real.sq_sqrt waves.mass_pos.le
  have volume_nonneg := volume3_nonneg unit
  have above := (abs_le.mp (abs_correlation_form_le parts waves unit)).2
  have total : (volume3 unit - √mass) ^ 2 ≤ (√mass / 2) ^ 2 := by
    rw [missing] at small
    change _ ≤ √mass * volume3 unit at above
    nlinarith
  have near := abs_le_of_sq_le_sq' total (by positivity)
  have volume_pos : 0 < volume3 unit := by linarith [near.1]
  have scale_pos : 0 < √mass * volume3 unit := mul_pos root_pos volume_pos
  have le_one : agreementOf wave part mass unit ≤ 1 := div_le_one_of_le₀ above scale_pos.le
  have positive : 0 < agreementOf wave part mass unit := by
    refine div_pos ?_ scale_pos
    rw [missing] at small
    nlinarith [waves.mass_pos]
  have large : 3 / 4 ≤ agreementOf wave part mass unit ^ 2 := by
    rw [missing_eq waves volume_pos.ne'] at small
    nlinarith [sq_nonneg (volume3 unit - √mass * agreementOf wave part mass unit), waves.mass_pos]
  have sum : agreementOf wave part mass unit ≤ ∑ i, partShare part unit.1 i *
      waveShare wave mass unit.2.1 i * partShare part (star unit.2.2) i := by
    have form := correlation_form (wave := wave) parts 1 unit
    rw [Complex.ofReal_one, one_smul, one_mul] at form
    rw [agreementOf, form, sum_div]
    refine sum_le_sum fun i _ => ?_
    refine (div_le_div_of_nonneg_right ((le_abs_self _).trans (abs_share_le parts unit i))
      scale_pos.le).trans_eq ?_
    rw [partShare, waveShare, partShare, size_star, volume3, div_mul_div_comm, div_mul_div_comm]
    congr 1
    ring
  obtain ⟨i, first, second, third⟩ := exists_leader (isShare_part parts unit.1)
    (isShare_wave waves unit.2.1) (isShare_part parts (star unit.2.2)) positive large sum
  exact ⟨i, by linarith [near.1], by linarith [near.2], positive, large, le_one, first, second,
    third⟩

end Transformer.TwoBases.SelfFound
