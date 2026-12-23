module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.TwoBasisConversionEnergy
public import Transformer.Grokking.FlatSpectrum.GaussSums

/-!
# From the powers of a character to the additive wave

Source: Field Notes, *Capri-Milli computes a / b + c in two bases*
(`experiments/rotate90_analytic/blog/src/two-bases.ts`), § *Can one wave be simple in both bases?*:
on the nonzero remainders an additive wave is a sum of the 96 Dirichlet characters, and the amounts
are Gauss sums over `96`.

Let `χ` be an injective multiplicative character of `ZMod 97` and `ψ` the standard additive one.
`conversion χ` is a vector of 97 coefficients with `∑ₖ χ x ^ k · conversion k = ψ x` for every
quotient `x`, zero included (`sum_pow_mul_conversion`):

* at `x = 0` only the power `0` is left and `ψ 0 = 1`, so `conversion 0 = 1`;
* at `x ≠ 0` the orthogonality of the characters asks for the coefficient
  `(∑_w conj (χ w ^ k) ψ w) / 96` of `χ ^ k`. For `0 < k < 96` it is the Gauss sum of `χ⁻¹ ^ k`
  over `96`, of size `√97 / 96` (`norm_conversion_middle`). For `k = 0` it is `-1 / 96`, shared by
  the powers `0` and `96`, which agree there: `conversion 96 = -1 / 96 - 1 = -97 / 96`.

The size of the vector is exact, `∑ₖ ‖conversion k‖² = 1 + (97 / 96)² + 95 · 97 / 96² = 145 / 48`
(`sum_norm_sq_conversion`), and no coefficient is larger than `97 / 96` (`norm_conversion_le`).
No other vector has this property (`eq_conversion_of_sum_pow_mul_eq`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix

local instance fact97TwoBasisConversion : Fact (Nat.Prime 97) := ⟨by decide⟩

variable {χ : MulChar (ZMod 97) ℂ}

/-- **The conversion of the powers of `χ` to the additive wave `ψ`**: `1` for the power `0`,
`-97 / 96` for the power `96`, and the Gauss sum of `χ⁻¹ ^ k` over `96` for the powers between. -/
noncomputable def conversion (χ : MulChar (ZMod 97) ℂ) (power : Fin 97) : ℂ :=
  if power = 0 then 1 else if power = Fin.last 96 then -97 / 96 else
    gaussSum (χ⁻¹ ^ (power : ℕ)) ZMod.stdAddChar / 96

lemma conversion_zero (χ : MulChar (ZMod 97) ℂ) : conversion χ 0 = 1 := ite_eq_left rfl

lemma conversion_last (χ : MulChar (ZMod 97) ℂ) : conversion χ (Fin.last 96) = -97 / 96 := by
  rw [conversion, ite_eq_right Fin.last_pos.ne', ite_eq_left rfl]

lemma conversion_middle (χ : MulChar (ZMod 97) ℂ) (power : Fin 95) :
    conversion χ power.succ.castSucc =
      gaussSum (χ⁻¹ ^ (power + 1 : ℕ)) ZMod.stdAddChar / 96 := by
  rw [conversion, ite_eq_right (by simp), ite_eq_right (Fin.castSucc_ne_last _), Fin.val_castSucc,
    Fin.val_succ]

/-- On the nonzero quotients the coefficient of every character `χ ^ k`, `k = 0` included, is the
Gauss sum of `χ⁻¹ ^ k` over `96`. -/
lemma foldedPowers_conversion (χ : MulChar (ZMod 97) ℂ) (power : Fin 96) :
    foldedPowers (conversion χ) power =
      gaussSum (χ⁻¹ ^ (power : ℕ)) ZMod.stdAddChar / 96 := by
  induction power using Fin.cases with
  | zero =>
    have wave : (ZMod.stdAddChar : AddChar (ZMod 97) ℂ) ≠ 1 := by
      simpa using ZMod.isPrimitive_stdAddChar 97 one_ne_zero
    rw [foldedPowers, ite_eq_left rfl, Fin.castSucc_zero, conversion_zero, conversion_last,
      Fin.val_zero, pow_zero, gaussSum_one_left wave]
    norm_num
  | succ power =>
    rw [foldedPowers, ite_eq_right (Fin.succ_ne_zero _), add_zero, conversion_middle, Fin.val_succ]

/-- The Gauss sums are the overlaps of the wave with the characters. -/
lemma conjTranspose_characterTable_mulVec_wave (χ : MulChar (ZMod 97) ℂ) :
    (characterTable χ)ᴴ *ᵥ (fun quotient => ZMod.stdAddChar (quotient : ZMod 97)) =
      (96 : ℂ) • foldedPowers (conversion χ) := by
  ext power
  rw [Pi.smul_apply, foldedPowers_conversion, smul_eq_mul, mul_div_cancel₀ _ (by norm_num),
    gaussSum, sum_eq_zero_add_sum_units, MulChar.map_zero, zero_mul, zero_add, mulVec, dotProduct]
  refine Finset.sum_congr rfl fun quotient _ => ?_
  rw [conjTranspose_apply, characterTable, Matrix.of_apply, star_pow, MulChar.star_apply',
    MulChar.pow_apply_coe]

/-- **The powers of a faithful character make the additive wave**: with one vector of coefficients,
`∑ₖ χ x ^ k · conversion k = ψ x` for every quotient `x`, zero included. -/
theorem sum_pow_mul_conversion (faithful : Function.Injective χ) (quotient : ZMod 97) :
    ∑ power : Fin 97, χ quotient ^ (power : ℕ) * conversion χ power =
      ZMod.stdAddChar quotient := by
  rcases eq_or_ne quotient 0 with zero | nonzero
  · rw [zero, sum_pow_mul_at_zero, conversion_zero, AddChar.map_zero_eq_one]
  · have inverse : characterTable χ *ᵥ foldedPowers (conversion χ) =
        fun quotient : (ZMod 97)ˣ => ZMod.stdAddChar (quotient : ZMod 97) := by
      have product := congrArg (characterTable χ *ᵥ ·)
        (conjTranspose_characterTable_mulVec_wave χ)
      simp only [mulVec_mulVec, characterTable_mul_conjTranspose faithful, mulVec_smul,
        smul_mulVec, one_mulVec] at product
      exact (smul_right_injective _ (by norm_num : (96 : ℂ) ≠ 0) product).symm
    exact (sum_pow_mul_at_unit χ (conversion χ) (Units.mk0 quotient nonzero)).trans
      (congrFun inverse _)

example : ∃ χ : MulChar (ZMod 97) ℂ, ∀ quotient : ZMod 97,
    ∑ power : Fin 97, χ quotient ^ (power : ℕ) * conversion χ power =
      ZMod.stdAddChar quotient := by
  obtain ⟨χ, faithful⟩ := exists_injective_mulChar (p := 97)
  exact ⟨χ, sum_pow_mul_conversion faithful⟩

/-- **The conversion is the only vector that makes the wave**, because the features determine a
vector (`le_sum_norm_sq_sum_pow`). -/
theorem eq_conversion_of_sum_pow_mul_eq (faithful : Function.Injective χ) {vector : Fin 97 → ℂ}
    (fits : ∀ quotient : ZMod 97, ∑ power : Fin 97, χ quotient ^ (power : ℕ) * vector power =
      ZMod.stdAddChar quotient) : vector = conversion χ := by
  have bound := le_sum_norm_sq_sum_pow faithful (vector - conversion χ)
  simp only [Pi.sub_apply, mul_sub, Finset.sum_sub_distrib, fits,
    sum_pow_mul_conversion faithful, sub_self, norm_zero] at bound
  have zero : ∑ power, ‖vector power - conversion χ power‖ ^ 2 = 0 :=
    le_antisymm (by norm_num at bound; linarith) (by positivity)
  funext power
  have term := (Finset.sum_eq_zero_iff_of_nonneg fun _ _ => by positivity).mp zero power
    (Finset.mem_univ _)
  simpa [sub_eq_zero] using term

example : ∃ χ : MulChar (ZMod 97) ℂ, ∃! vector : Fin 97 → ℂ, ∀ quotient : ZMod 97,
    ∑ power : Fin 97, χ quotient ^ (power : ℕ) * vector power = ZMod.stdAddChar quotient := by
  obtain ⟨χ, faithful⟩ := exists_injective_mulChar (p := 97)
  exact ⟨χ, conversion χ, sum_pow_mul_conversion faithful,
    fun _ fits => eq_conversion_of_sum_pow_mul_eq faithful fits⟩

/-- **The exact size of the conversion**: `∑ₖ ‖conversion k‖² = 145 / 48`. The wave has length
`√97` over the 97 quotients, and `sum_norm_sq_sum_pow` turns `97` into
`1 + 96 (1 / 96² + ∑_{0 < k < 96} ‖conversion k‖²)`. -/
theorem sum_norm_sq_conversion (faithful : Function.Injective χ) :
    ∑ power, ‖conversion χ power‖ ^ 2 = 145 / 48 := by
  have energy := sum_norm_sq_sum_pow faithful (conversion χ)
  simp_rw [sum_pow_mul_conversion faithful, AddChar.norm_apply] at energy
  rw [Fin.sum_univ_succ (n := 95)] at energy
  simp only [foldedPowers, Fin.succ_ne_zero, ite_true, ite_false, add_zero, Fin.castSucc_zero,
    conversion_zero, conversion_last] at energy
  rw [Fin.sum_univ_castSucc, Fin.sum_univ_succ, Fin.castSucc_zero, conversion_zero,
    conversion_last]
  norm_num at energy ⊢
  linarith

example : ∃ χ : MulChar (ZMod 97) ℂ, ∑ power, ‖conversion χ power‖ ^ 2 = 145 / 48 := by
  obtain ⟨χ, faithful⟩ := exists_injective_mulChar (p := 97)
  exact ⟨χ, sum_norm_sq_conversion faithful⟩

/-- The powers `0 < k < 96` of a faithful character are not trivial: its column in the table would
equal the column of the power `0`, but the two are orthogonal. -/
lemma inv_pow_succ_ne_one (faithful : Function.Injective χ) (power : Fin 95) :
    χ⁻¹ ^ (power + 1 : ℕ) ≠ 1 := by
  rw [inv_pow, inv_ne_one]
  intro trivial_power
  have columns : ∀ quotient, characterTable χ quotient power.succ =
      characterTable χ quotient 0 := fun quotient => by
    rw [characterTable, Matrix.of_apply, Matrix.of_apply, Fin.val_succ, ← MulChar.pow_apply_coe,
      trivial_power, MulChar.one_apply_coe, Fin.val_zero, pow_zero]
  have orthogonal := conjTranspose_mul_characterTable faithful
  have same : ((characterTable χ)ᴴ * characterTable χ) 0 power.succ =
      ((characterTable χ)ᴴ * characterTable χ) 0 0 := by
    simp_rw [Matrix.mul_apply, columns]
  rw [orthogonal, Matrix.smul_apply, Matrix.smul_apply, Matrix.one_apply_eq,
    Matrix.one_apply_ne (Fin.succ_ne_zero power).symm] at same
  norm_num at same

/-- **Every nontrivial character enters the wave in the same amount**, `√97 / 96`: the Gauss sums
have size `√97`. -/
theorem norm_conversion_middle (faithful : Function.Injective χ) (power : Fin 95) :
    ‖conversion χ power.succ.castSucc‖ = √97 / 96 := by
  have size := norm_gaussSum_mulShift (inv_pow_succ_ne_one faithful power)
    (one_ne_zero (α := ZMod 97))
  rw [AddChar.mulShift_one] at size
  rw [conversion_middle, norm_div, size]
  norm_num

/-- No coefficient of the conversion is larger than that of the power `96`, `97 / 96`. -/
theorem norm_conversion_le (faithful : Function.Injective χ) (power : Fin 97) :
    ‖conversion χ power‖ ≤ 97 / 96 := by
  induction power using Fin.lastCases with
  | last => rw [conversion_last]; norm_num
  | cast power =>
    induction power using Fin.cases with
    | zero => rw [Fin.castSucc_zero, conversion_zero]; norm_num
    | succ power =>
      rw [norm_conversion_middle faithful]
      have root : √97 ≤ 97 := Real.sqrt_le_iff.mpr ⟨by norm_num, by norm_num⟩
      linarith

example : ∃ χ : MulChar (ZMod 97) ℂ, χ⁻¹ ^ ((0 : Fin 95) + 1 : ℕ) ≠ 1 ∧
    ‖conversion χ 1‖ = √97 / 96 ∧ ∀ power, ‖conversion χ power‖ ≤ 97 / 96 := by
  obtain ⟨χ, faithful⟩ := exists_injective_mulChar (p := 97)
  exact ⟨χ, inv_pow_succ_ne_one faithful 0, norm_conversion_middle faithful 0,
    norm_conversion_le faithful⟩

end Transformer.Grokking.FlatSpectrum.DivisionSum
