module

public import Transformer.TwoBases.SelfFound.EndsAgree

/-!
# How well a unit serves the waves, by the characters that it holds

Source: the question which characters a unit of the first layer can hold beside a given set of
additive waves (`EndsServed`), for the training of all units at once in `TrainingJoint`.

A unit of the first layer is a product `f (a) * g (b)`.

* `service`: how much of a wave of the quotient a unit has, from `0` to `1`. It is `1` when its
  numerators are the best ones for its denominators at this wave.
* `characterPart`, `numeratorPart`: what `g` has of a Dirichlet character, and `f` of the best
  numerators of this character. `holding` is their product, for the sizes `1` of `f` and `g`. The
  moduli of the holdings add up to at most `1` (`sum_norm_holding_le`).
* `service_eq`: the service at the wave `x ↦ ψ (r x)` is `|∑ χ (r) * holding χ| ^ 2`. So the waves
  see the characters of a unit by the values of these characters at `r` alone.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

local notation "⟪" x ", " y "⟫" => inner ℂ x y

/-- The `96` Dirichlet characters are finitely many. -/
@[reducible] noncomputable def fintypeCharacter : Fintype (MulChar (ZMod 97) ℂ) :=
  Fintype.ofFinite _

attribute [local instance] fintypeCharacter

/-- **How well a product `f (a) * g (b)` serves a wave of `a / b`**: the square of what it has of
the wave, over the most that functions of these sizes can have (`service_le_one`). -/
noncomputable def service (wave : AddChar (ZMod 97) ℂ) (numerator : ZMod 97 → ℂ)
    (denominator : (ZMod 97)ˣ → ℂ) : ℝ :=
  (‖wavePairing wave numerator denominator‖ / (√97 * (size numerator * size denominator))) ^ 2

/-- What a function of the denominator has of a Dirichlet character, over `√96`. -/
noncomputable def characterPart (denominator : (ZMod 97)ˣ → ℂ) (character : MulChar (ZMod 97) ℂ) :
    ℂ :=
  ((√96 : ℝ) : ℂ)⁻¹ * ∑ b, denominator b * conj (character (b : ZMod 97))

/-- What a function of the numerator has of the best numerators of a Dirichlet character. These are
the same for every wave, up to a constant (`partner_character`). -/
noncomputable def numeratorPart (numerator : ZMod 97 → ℂ) (character : MulChar (ZMod 97) ℂ) : ℂ :=
  ⟪partner ZMod.stdAddChar fun b => ((√96 : ℝ) : ℂ)⁻¹ * character (b : ZMod 97),
    WithLp.toLp 2 numerator⟫

/-- **What a unit holds of a character**, for the sizes `1` of its two functions. -/
noncomputable def holding (numerator : ZMod 97 → ℂ) (denominator : (ZMod 97)ˣ → ℂ)
    (character : MulChar (ZMod 97) ℂ) : ℂ :=
  characterPart denominator character * numeratorPart numerator character /
    ((size numerator * size denominator : ℝ) : ℂ)

lemma service_nonneg (wave : AddChar (ZMod 97) ℂ) (numerator : ZMod 97 → ℂ)
    (denominator : (ZMod 97)ˣ → ℂ) : 0 ≤ service wave numerator denominator := sq_nonneg _

/-- No unit serves a wave better than with `1`. -/
lemma service_le_one {wave : AddChar (ZMod 97) ℂ} (wave_ne : wave ≠ 1) (numerator : ZMod 97 → ℂ)
    (denominator : (ZMod 97)ˣ → ℂ) : service wave numerator denominator ≤ 1 := by
  have bound := norm_wavePairing_le wave_ne numerator denominator
  have room : 0 ≤ √97 * (size numerator * size denominator) :=
    (norm_nonneg _).trans bound
  exact pow_le_one₀ (div_nonneg (norm_nonneg _) room) (div_le_one_of_le₀ bound room)

lemma sum_characters {M : Type*} [AddCommMonoid M] (value : MulChar (ZMod 97) ℂ → M) :
    ∑ character, value character = ∑ i, value (characterOf i) :=
  (Equiv.sum_comp characterOf value).symm

/-- A function of the denominator is the sum of its characters. -/
lemma sum_characterPart (denominator : (ZMod 97)ˣ → ℂ) (b : (ZMod 97)ˣ) :
    ∑ character, characterPart denominator character *
      (((√96 : ℝ) : ℂ)⁻¹ * character (b : ZMod 97)) = denominator b := by
  have complete := (sharedLines_characters univ).complete b
  have term (i b' : (ZMod 97)ˣ) : ((√96 : ℝ) : ℂ)⁻¹ *
      (denominator b' * conj (characterOf i (b' : ZMod 97))) *
        (((√96 : ℝ) : ℂ)⁻¹ * characterOf i (b : ZMod 97)) = denominator b' *
          (conj (((√96 : ℝ) : ℂ)⁻¹ * characterOf i (b' : ZMod 97)) *
            (((√96 : ℝ) : ℂ)⁻¹ * characterOf i (b : ZMod 97))) := by
    rw [map_mul, map_inv₀, Complex.conj_ofReal]
    ring
  simp only [sum_characters, characterPart, mul_sum, sum_mul, term]
  rw [sum_comm]
  simp only [← mul_sum, complete, mul_ite, mul_one, mul_zero, sum_ite_eq, mem_univ, ite_true]

/-- The best numerators for the characters are orthonormal. -/
lemma orthonormal_partner_character : Orthonormal ℂ fun character : MulChar (ZMod 97) ℂ =>
    partner ZMod.stdAddChar fun b => ((√96 : ℝ) : ℂ)⁻¹ * character (b : ZMod 97) := by
  classical
  refine orthonormal_iff_ite.mpr fun character another => ?_
  have h := (sharedLines_characters univ).orthonormal (characterOf.symm character)
    (characterOf.symm another)
  simp only [Equiv.apply_symm_apply, characterOf.symm.injective.eq_iff] at h
  rw [inner_partner stdAddChar_ne, h]

/-- The squares of what the numerators have of the characters add up to at most their own. -/
lemma sum_numeratorPart_le (numerator : ZMod 97 → ℂ) (characters : Finset (MulChar (ZMod 97) ℂ)) :
    ∑ character ∈ characters, ‖numeratorPart numerator character‖ ^ 2 ≤ size numerator ^ 2 := by
  have h := orthonormal_partner_character.sum_inner_products_le (s := characters)
    (WithLp.toLp 2 numerator)
  rwa [EuclideanSpace.norm_sq_eq, ← size_sq_eq_sum] at h

/-- The best numerators of a function are made of those of its characters. -/
lemma partner_eq_sum (denominator : (ZMod 97)ˣ → ℂ) :
    partner ZMod.stdAddChar denominator = ∑ character,
      conj (characterPart denominator character) •
        partner ZMod.stdAddChar fun b => ((√96 : ℝ) : ℂ)⁻¹ * character (b : ZMod 97) := by
  ext a
  simp only [partner, WithLp.ofLp_sum, WithLp.ofLp_smul, Finset.sum_apply, Pi.smul_apply,
    smul_eq_mul, mul_sum]
  rw [sum_comm]
  refine sum_congr rfl fun b _ => ?_
  rw [← sum_characterPart denominator b, map_sum, mul_sum, mul_sum]
  exact sum_congr rfl fun character _ => by rw [map_mul]; ring

/-- The squares of what the denominators have of the characters add up to their own. -/
lemma sum_characterPart_sq (denominator : (ZMod 97)ˣ → ℂ) :
    ∑ character, ‖characterPart denominator character‖ ^ 2 = size denominator ^ 2 := by
  have h := orthonormal_partner_character.inner_sum
    (fun character => conj (characterPart denominator character))
    (fun character => conj (characterPart denominator character)) univ
  simp only [← partner_eq_sum, Complex.conj_mul', RCLike.norm_conj] at h
  rw [inner_self_eq_norm_sq_to_K, norm_partner stdAddChar_ne] at h
  refine Complex.ofReal_injective ?_
  rw [Complex.ofReal_sum]
  simp only [Complex.ofReal_pow]
  exact h.symm

/-- **The service, by the characters.** The wave `x ↦ ψ (r x)` sees a character of the unit by its
value at `r` alone. -/
theorem service_eq (r : (ZMod 97)ˣ) (numerator : ZMod 97 → ℂ) (denominator : (ZMod 97)ˣ → ℂ) :
    service (waveAt r) numerator denominator = ‖∑ character : MulChar (ZMod 97) ℂ,
      character (r : ZMod 97) * holding numerator denominator character‖ ^ 2 := by
  have moved (character : MulChar (ZMod 97) ℂ) :
      characterPart (fun b => denominator (r * b)) character =
        character (r : ZMod 97) * characterPart denominator character := by
    have shifted : ∑ b, denominator (r * b) * conj (character (b : ZMod 97)) =
        ∑ b, character (r : ZMod 97) * (denominator b * conj (character (b : ZMod 97))) := by
      refine (sum_congr rfl fun b _ => ?_).trans (Equiv.sum_comp (Equiv.mulLeft r)
        fun b => character (r : ZMod 97) * (denominator b * conj (character (b : ZMod 97))))
      rw [Equiv.coe_mulLeft, Units.val_mul, map_mul, map_mul]
      linear_combination -(denominator (r * b) * conj (character (b : ZMod 97))) *
        character_mul_conj character r
    simp only [characterPart, shifted, ← mul_sum]
    ring
  have pairing : wavePairing (waveAt r) numerator denominator = ((√97 : ℝ) : ℂ) *
      ∑ character : MulChar (ZMod 97) ℂ, character (r : ZMod 97) *
        (characterPart denominator character * numeratorPart numerator character) := by
    rw [wavePairing_eq, waveAt, partner_mulShift, partner_eq_sum, sum_inner]
    refine congrArg _ (sum_congr rfl fun character _ => ?_)
    rw [inner_smul_left, Complex.conj_conj, moved, numeratorPart, mul_assoc]
  have parts : ∑ character : MulChar (ZMod 97) ℂ,
      character (r : ZMod 97) * holding numerator denominator character =
        (∑ character : MulChar (ZMod 97) ℂ, character (r : ZMod 97) *
          (characterPart denominator character * numeratorPart numerator character)) /
            ((size numerator * size denominator : ℝ) : ℂ) := by
    rw [sum_div]
    exact sum_congr rfl fun character _ => (mul_div_assoc _ _ _).symm
  rw [service, pairing, parts, norm_mul, norm_div, Complex.norm_real, Complex.norm_real,
    Real.norm_of_nonneg (Real.sqrt_nonneg _),
    Real.norm_of_nonneg (mul_nonneg (zero_le_size _) (zero_le_size _)),
    mul_div_mul_left _ _ (by positivity)]

/-- What a unit holds of some characters, by the shares of these in its two functions. -/
lemma sq_sum_norm_holding_le (numerator : ZMod 97 → ℂ) (denominator : (ZMod 97)ˣ → ℂ)
    (characters : Finset (MulChar (ZMod 97) ℂ)) :
    (∑ character ∈ characters, ‖holding numerator denominator character‖) ^ 2 *
        (size numerator * size denominator) ^ 2 ≤
      (∑ character ∈ characters, ‖characterPart denominator character‖ ^ 2) *
        ∑ character ∈ characters, ‖numeratorPart numerator character‖ ^ 2 := by
  by_cases zero : size numerator * size denominator = 0
  · rw [zero, zero_pow two_ne_zero, mul_zero]
    positivity
  refine le_of_eq_of_le ?_ (sum_mul_sq_le_sq_mul_sq characters _ _)
  rw [← mul_pow, sum_mul]
  refine congrArg (· ^ 2) (sum_congr rfl fun character _ => ?_)
  rw [holding, norm_div, norm_mul, Complex.norm_real, Real.norm_of_nonneg
    (mul_nonneg (zero_le_size _) (zero_le_size _)), div_mul_cancel₀ _ zero]

/-- The moduli of what a unit holds add up to at most `1`. -/
lemma sum_norm_holding_le (numerator : ZMod 97 → ℂ) (denominator : (ZMod 97)ˣ → ℂ) :
    ∑ character, ‖holding numerator denominator character‖ ≤ 1 := by
  by_cases zero : size numerator * size denominator = 0
  · simp [holding, zero]
  have h := sum_characterPart_sq denominator ▸ sq_sum_norm_holding_le numerator denominator univ
  have room := mul_le_mul_of_nonneg_left (sum_numeratorPart_le numerator univ)
    (sq_nonneg (size denominator))
  have square_pos : 0 < (size numerator * size denominator) ^ 2 := by positivity
  refine (sq_le_one_iff₀ (by positivity)).mp (le_of_mul_le_mul_right ?_ square_pos)
  linarith

end Transformer.TwoBases.SelfFound
