module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.TwoBasisDefs
public import Transformer.Grokking.FlatSpectrum.JacobiSums
public import Transformer.Grokking.FlatSpectrum.ReadoutChoice

/-!
# The powers of a faithful character determine a vector

Source: Field Notes, *Capri-Milli computes a / b + c in two bases*
(`experiments/rotate90_analytic/blog/src/two-bases.ts`): every function of a nonzero remainder is
a sum of the 96 Dirichlet characters, in one way only.

Let `χ` be an injective multiplicative character of `ZMod 97`. The features of the quotient `x` are
the powers `χ x ^ 0, …, χ x ^ 96`. They form a square matrix, `97` quotients by `97` powers. This
file bounds the square of its smallest singular value from below.

* On the `96` nonzero quotients the powers `0, …, 95` are the `96` characters. Their table `F`
  satisfies `F Fᴴ = 96`: the entry of two quotients `u ≠ w` is the geometric sum of
  `z = χ u · conj (χ w)`, which is `0` because `z ^ 96 = 1` and `z ≠ 1`
  (`characterTable_mul_conjTranspose`). A square matrix commutes with its inverse, so
  `Fᴴ F = 96` too (`conjTranspose_mul_characterTable`).
* On the nonzero quotients the power `96` equals the power `0`, so their two coefficients are added
  (`foldedPowers`). At `x = 0` only the power `0` is left. Hence the exact identity
  `∑ₓ ‖∑ₖ χ x ^ k · v k‖² = ‖v 0‖² + 96 (‖v 0 + v 96‖² + ∑_{0 < k < 96} ‖v k‖²)`
  (`sum_norm_sq_sum_pow`).
* In `v 0` and `v 96` the right side is the form of the matrix `((97, 96), (96, 96))`, of trace
  `193` and determinant `96`. Its smallest eigenvalue is at least determinant over trace, so the
  constant is `96 / 193` (`le_sum_norm_sq_sum_pow`). It is close to the best one: no constant
  above `1 / 2` works (`exists_sum_norm_sq_sum_pow_eq_half`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix

local instance fact97TwoBasisConversionEnergy : Fact (Nat.Prime 97) := ⟨by decide⟩

variable {χ : MulChar (ZMod 97) ℂ}

/-- A sum over a finite field is the term of `0` and the sum over the units. -/
lemma sum_eq_zero_add_sum_units {F M : Type*} [Field F] [Fintype F] [DecidableEq F]
    [AddCommMonoid M] (f : F → M) : ∑ element, f element = f 0 + ∑ unit : Fˣ, f unit := by
  rw [Fintype.sum_eq_add_sum_compl 0]
  refine congrArg (f 0 + ·) (Eq.symm ?_)
  refine Finset.sum_bij (g := f) (fun unit _ => (unit : F)) (fun unit _ => ?_)
    (fun _ _ _ _ same => Units.ext same) (fun element nonzero => ?_) fun _ _ => rfl
  · simp
  · exact ⟨Units.mk0 element (by simpa using nonzero), Finset.mem_univ _, rfl⟩

/-- The characters `χ ^ 0, …, χ ^ 95` at the nonzero quotients. -/
noncomputable def characterTable (χ : MulChar (ZMod 97) ℂ) : Matrix (ZMod 97)ˣ (Fin 96) ℂ :=
  Matrix.of fun quotient power => χ (quotient : ZMod 97) ^ (power : ℕ)

/-- At a nonzero quotient `χ` is a root of unity of order dividing `96`. -/
lemma mulChar_unit_pow (χ : MulChar (ZMod 97) ℂ) (quotient : (ZMod 97)ˣ) :
    χ (quotient : ZMod 97) ^ 96 = 1 := by
  rw [← map_pow, ← Units.val_pow_eq_pow_val, ZMod.units_pow_card_sub_one_eq_one 97 quotient,
    Units.val_one, map_one]

/-- **The rows of the characters are orthogonal**: for two nonzero quotients
`∑ₖ χ u ^ k · conj (χ w ^ k)` is `96` if they are equal and `0` otherwise. -/
theorem characterTable_mul_conjTranspose (faithful : Function.Injective χ) :
    characterTable χ * (characterTable χ)ᴴ = (96 : ℂ) • 1 := by
  ext first second
  have unit_norm : χ (second : ZMod 97) * star (χ (second : ZMod 97)) = 1 := by
    rw [mul_comm]
    exact star_mulChar_mul_self χ second.ne_zero
  have geometric : (characterTable χ * (characterTable χ)ᴴ) first second =
      ∑ power ∈ Finset.range 96,
        (χ (first : ZMod 97) * star (χ (second : ZMod 97))) ^ power := by
    rw [← Fin.sum_univ_eq_sum_range, Matrix.mul_apply]
    exact Finset.sum_congr rfl fun power _ => by
      rw [conjTranspose_apply, characterTable, Matrix.of_apply, Matrix.of_apply, star_pow, mul_pow]
  rw [geometric, Matrix.smul_apply, smul_eq_mul]
  by_cases same : first = second
  · rw [same, unit_norm]
    simp
  · rw [Matrix.one_apply_ne same, mul_zero, geom_sum_eq fun one => same (Units.ext (faithful ?_)),
      mul_pow, ← star_pow, mulChar_unit_pow, mulChar_unit_pow]
    · simp
    · linear_combination χ (second : ZMod 97) * one - χ (first : ZMod 97) * unit_norm

/-- **The columns of the characters are orthogonal** too, because the table is square. -/
theorem conjTranspose_mul_characterTable (faithful : Function.Injective χ) :
    (characterTable χ)ᴴ * characterTable χ = (96 : ℂ) • 1 := by
  have inverse : characterTable χ * ((96 : ℂ)⁻¹ • (characterTable χ)ᴴ) = 1 := by
    rw [Matrix.mul_smul, characterTable_mul_conjTranspose faithful, smul_smul,
      inv_mul_cancel₀ (by norm_num), one_smul]
  have square : Fintype.card (ZMod 97)ˣ = Fintype.card (Fin 96) := by
    rw [ZMod.card_units, Fintype.card_fin]
  rw [Matrix.mul_eq_one_comm_of_card_eq _ _ _ square, Matrix.smul_mul] at inverse
  rw [← inverse, smul_smul, mul_inv_cancel₀ (by norm_num), one_smul]

example := (exists_injective_mulChar (p := 97)).imp fun _ faithful =>
  And.intro (characterTable_mul_conjTranspose faithful) (conjTranspose_mul_characterTable faithful)

/-- The coefficients of the characters `χ ^ 0, …, χ ^ 95` on the nonzero quotients: the power `96`
is the power `0` there, and its coefficient is added to that of the power `0`. -/
def foldedPowers (vector : Fin 97 → ℂ) (power : Fin 96) : ℂ :=
  vector power.castSucc + if power = 0 then vector (Fin.last 96) else 0

/-- At the quotient `0` only the power `0` is left. -/
lemma sum_pow_mul_at_zero (χ : MulChar (ZMod 97) ℂ) (vector : Fin 97 → ℂ) :
    ∑ power : Fin 97, χ 0 ^ (power : ℕ) * vector power = vector 0 := by
  rw [Fin.sum_univ_succ, MulChar.map_zero]
  simp

/-- At a nonzero quotient the features give the combination of the 96 characters with the folded
coefficients. -/
lemma sum_pow_mul_at_unit (χ : MulChar (ZMod 97) ℂ) (vector : Fin 97 → ℂ)
    (quotient : (ZMod 97)ˣ) :
    ∑ power : Fin 97, χ (quotient : ZMod 97) ^ (power : ℕ) * vector power =
      (characterTable χ *ᵥ foldedPowers vector) quotient := by
  rw [Fin.sum_univ_castSucc, Fin.val_last, mulChar_unit_pow, one_mul]
  simp [characterTable, foldedPowers, mulVec, dotProduct, mul_add, Finset.sum_add_distrib]

/-- The 96 characters stretch every length by `√96`. -/
lemma sum_norm_sq_characterTable_mulVec (faithful : Function.Injective χ)
    (vector : Fin 96 → ℂ) :
    ∑ quotient, ‖(characterTable χ *ᵥ vector) quotient‖ ^ 2 =
      96 * ∑ power, ‖vector power‖ ^ 2 := by
  have length {index : Type} [Fintype index] (entries : index → ℂ) :
      ((∑ position, ‖entries position‖ ^ 2 : ℝ) : ℂ) = star entries ⬝ᵥ entries := by
    push_cast
    exact Finset.sum_congr rfl fun position _ => (Complex.conj_mul' _).symm
  apply Complex.ofReal_injective
  rw [length, Complex.ofReal_mul, length, star_mulVec, ← dotProduct_mulVec, mulVec_mulVec,
    conjTranspose_mul_characterTable faithful, smul_mulVec, one_mulVec, dotProduct_smul,
    smul_eq_mul]
  norm_num

example := (exists_injective_mulChar (p := 97)).imp fun _ faithful =>
  sum_norm_sq_characterTable_mulVec faithful 1

/-- **The exact size of the features applied to a vector**: the coefficient of the power `0` once
from the quotient `0`, and `96` times the folded coefficients from the nonzero quotients. -/
theorem sum_norm_sq_sum_pow (faithful : Function.Injective χ) (vector : Fin 97 → ℂ) :
    ∑ quotient : ZMod 97, ‖∑ power : Fin 97, χ quotient ^ (power : ℕ) * vector power‖ ^ 2 =
      ‖vector 0‖ ^ 2 + 96 * ∑ power, ‖foldedPowers vector power‖ ^ 2 := by
  rw [sum_eq_zero_add_sum_units, sum_pow_mul_at_zero]
  simp_rw [sum_pow_mul_at_unit]
  rw [sum_norm_sq_characterTable_mulVec faithful]

example : ∃ χ : MulChar (ZMod 97) ℂ,
    ∑ quotient : ZMod 97, ‖∑ power : Fin 97, χ quotient ^ (power : ℕ) * (power : ℕ)‖ ^ 2 =
      ‖((0 : ℕ) : ℂ)‖ ^ 2 + 96 * ∑ power, ‖foldedPowers (fun power => (power : ℕ)) power‖ ^ 2 := by
  obtain ⟨χ, faithful⟩ := exists_injective_mulChar (p := 97)
  exact ⟨χ, sum_norm_sq_sum_pow faithful fun power => (power : ℕ)⟩

/-- The form of `((97, 96), (96, 96))` is at least determinant over trace, `96 / 193`: the
difference is `(‖97 a + 96 b‖² + ‖96 a + 96 b‖²) / 193`. -/
lemma le_norm_sq_add_norm_sq_add (constant last : ℂ) :
    96 / 193 * (‖constant‖ ^ 2 + ‖last‖ ^ 2) ≤ ‖constant‖ ^ 2 + 96 * ‖constant + last‖ ^ 2 := by
  have identity : ‖constant‖ ^ 2 + 96 * ‖constant + last‖ ^ 2 =
      96 / 193 * (‖constant‖ ^ 2 + ‖last‖ ^ 2) +
        (‖97 * constant + 96 * last‖ ^ 2 + ‖96 * constant + 96 * last‖ ^ 2) / 193 := by
    simp only [Complex.sq_norm, Complex.normSq_apply, Complex.add_re, Complex.add_im,
      Complex.mul_re, Complex.mul_im, Complex.re_ofNat, Complex.im_ofNat]
    ring
  rw [identity]
  exact le_add_of_nonneg_right (by positivity)

/-- **The features of the 97 quotients determine a vector, with the constant `96 / 193`**: for an
injective character, `96 / 193 · ∑ₖ ‖v k‖² ≤ ∑ₓ ‖∑ₖ χ x ^ k · v k‖²`. -/
theorem le_sum_norm_sq_sum_pow (faithful : Function.Injective χ) (vector : Fin 97 → ℂ) :
    96 / 193 * ∑ power, ‖vector power‖ ^ 2 ≤
      ∑ quotient : ZMod 97, ‖∑ power : Fin 97, χ quotient ^ (power : ℕ) * vector power‖ ^ 2 := by
  rw [sum_norm_sq_sum_pow faithful, Fin.sum_univ_castSucc, Fin.sum_univ_succ,
    Fin.sum_univ_succ (n := 95)]
  have ends := le_norm_sq_add_norm_sq_add (vector 0) (vector (Fin.last 96))
  have middle : 0 ≤ ∑ power : Fin 95, ‖vector power.succ.castSucc‖ ^ 2 := by positivity
  simp only [foldedPowers, Fin.succ_ne_zero, ite_true, ite_false, add_zero, Fin.castSucc_zero]
  linarith

example : ∃ χ : MulChar (ZMod 97) ℂ, 96 / 193 * ∑ power : Fin 97, ‖((power : ℕ) : ℂ)‖ ^ 2 ≤
    ∑ quotient : ZMod 97, ‖∑ power : Fin 97, χ quotient ^ (power : ℕ) * (power : ℕ)‖ ^ 2 := by
  obtain ⟨χ, faithful⟩ := exists_injective_mulChar (p := 97)
  exact ⟨χ, le_sum_norm_sq_sum_pow faithful fun power => (power : ℕ)⟩

/-- No constant above `1 / 2` works: the powers `0` and `96` with the coefficients `1` and `-1`
cancel at every nonzero quotient and give `1` at the quotient `0`. -/
theorem exists_sum_norm_sq_sum_pow_eq_half (faithful : Function.Injective χ) :
    ∃ vector : Fin 97 → ℂ, vector ≠ 0 ∧
      ∑ quotient : ZMod 97, ‖∑ power : Fin 97, χ quotient ^ (power : ℕ) * vector power‖ ^ 2 =
        1 / 2 * ∑ power, ‖vector power‖ ^ 2 := by
  have last : (Fin.last 96 : Fin 97) ≠ 0 := Fin.last_pos.ne'
  refine ⟨Pi.single 0 1 - Pi.single (Fin.last 96) 1, fun zero => ?_, ?_⟩
  · simpa [last.symm] using congrFun zero 0
  · rw [sum_norm_sq_sum_pow faithful, Fin.sum_univ_castSucc (n := 96), Fin.sum_univ_succ,
      Fin.sum_univ_succ (n := 95)]
    simp only [foldedPowers, Pi.sub_apply, Pi.single_apply, Fin.castSucc_zero, Fin.castSucc_ne_last,
      Fin.castSucc_eq_zero_iff, Fin.succ_ne_zero, last, last.symm, ite_true, ite_false]
    norm_num

example := (exists_injective_mulChar (p := 97)).imp fun _ => exists_sum_norm_sq_sum_pow_eq_half

end Transformer.Grokking.FlatSpectrum.DivisionSum
