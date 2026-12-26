module

public import Transformer.TwoBases.SelfFound.SizeQuotientWaves
public import Transformer.TwoBases.SelfFound.TrainingSum
public import Mathlib.Analysis.InnerProductSpace.PiL2

/-!
# The best numerators for one wave

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

* `partner`: for one wave the best numerators for given denominators (`norm_wavePairing_le`,
  `wavePairing_partner`).
* `inner_partner`, `norm_partner`: it keeps all inner products, up to conjugation, and all sizes. So
  one wave prefers no function of `b` to another of the same size, and no basis of these functions.
* `half_norm_le_of_re_le`: a wave turned by any phase has a value with a real part of at least half
  its size.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

local notation "⟪" x ", " y "⟫" => inner ℂ x y

/-- The first additive wave is not constant. -/
lemma stdAddChar_ne : (ZMod.stdAddChar : AddChar (ZMod 97) ℂ) ≠ 1 := by
  have h := ZMod.isPrimitive_stdAddChar 97 one_ne_zero
  rwa [AddChar.mulShift_one] at h

/-- For one wave the best numerators for given denominators: together they pair with the wave of the
quotient by the full product of their sizes, and no others of the same size pair with it better
(`norm_wavePairing_le`, `wavePairing_partner`). -/
noncomputable def partner (wave : AddChar (ZMod 97) ℂ) (denominator : (ZMod 97)ˣ → ℂ) :
    EuclideanSpace ℂ (ZMod 97) :=
  WithLp.toLp 2 fun a => ((√97 : ℝ) : ℂ)⁻¹ *
    ∑ b : (ZMod 97)ˣ, wave (a / (b : ZMod 97)) * conj (denominator b)

lemma sqrt_ninety_seven_sq : ((√97 : ℝ) : ℂ) ^ 2 = 97 := by
  rw [← Complex.ofReal_pow, Real.sq_sqrt (by norm_num)]
  norm_num

lemma sqrt_ninety_seven_ne : ((√97 : ℝ) : ℂ) ≠ 0 := by
  rw [Complex.ofReal_ne_zero]
  positivity

/-- A wave of `a / b` and one of `a / b'` are orthogonal functions of `a` for `b ≠ b'`. -/
lemma sum_wave_quotients {wave : AddChar (ZMod 97) ℂ} (wave_ne : wave ≠ 1) (b b' : (ZMod 97)ˣ) :
    ∑ a : ZMod 97, conj (wave (a / (b : ZMod 97))) * wave (a / (b' : ZMod 97)) =
      if b = b' then 97 else 0 := by
  have h (a : ZMod 97) : conj (wave (a / (b : ZMod 97))) * wave (a / (b' : ZMod 97)) =
      wave (a * ((b' : ZMod 97)⁻¹ - (b : ZMod 97)⁻¹)) := by
    rw [← AddChar.map_neg_eq_conj, ← AddChar.map_add_eq_mul]
    congr 1
    ring
  simp only [h]
  split_ifs with same
  · subst same
    simp only [sub_self, mul_zero, AddChar.map_zero_eq_one, sum_const, card_univ, ZMod.card,
      nsmul_eq_mul, mul_one]
    norm_num
  · have differs : (b' : ZMod 97)⁻¹ - (b : ZMod 97)⁻¹ ≠ 0 := fun zero => same
      (Units.ext (inv_injective (sub_eq_zero.mp zero)).symm)
    exact (Equiv.sum_comp (Equiv.mulRight₀ _ differs) fun x => wave x).trans
      (AddChar.sum_eq_zero_of_ne_one wave_ne)

/-- **One wave prefers no basis of the functions of `b`**: the partners have the inner products of
the denominators, conjugated. -/
lemma inner_partner {wave : AddChar (ZMod 97) ℂ} (wave_ne : wave ≠ 1)
    (first second : (ZMod 97)ˣ → ℂ) :
    ⟪partner wave first, partner wave second⟫ = ∑ b, first b * conj (second b) := by
  simp only [partner, PiLp.inner_apply, RCLike.inner_apply, map_mul, map_inv₀,
    Complex.conj_ofReal, map_sum, Complex.conj_conj]
  have h (a : ZMod 97) : ((√97 : ℝ) : ℂ)⁻¹ * (∑ b : (ZMod 97)ˣ, wave (a / (b : ZMod 97)) *
      conj (second b)) * (((√97 : ℝ) : ℂ)⁻¹ * ∑ b : (ZMod 97)ˣ,
        conj (wave (a / (b : ZMod 97))) * first b) =
      ∑ b : (ZMod 97)ˣ, ∑ b' : (ZMod 97)ˣ, (97 : ℂ)⁻¹ * (first b * conj (second b')) *
        (conj (wave (a / (b : ZMod 97))) * wave (a / (b' : ZMod 97))) := by
    have root : ((√97 : ℝ) : ℂ)⁻¹ * ((√97 : ℝ) : ℂ)⁻¹ = (97 : ℂ)⁻¹ := by
      rw [← mul_inv, ← sq, sqrt_ninety_seven_sq]
    rw [mul_mul_mul_comm, root, mul_comm (∑ b : (ZMod 97)ˣ, wave (a / (b : ZMod 97)) * _),
      sum_mul_sum, mul_sum]
    refine sum_congr rfl fun b _ => ?_
    rw [mul_sum]
    exact sum_congr rfl fun b' _ => by ring
  simp only [h]
  rw [sum_comm]
  refine sum_congr rfl fun b _ => ?_
  rw [sum_comm]
  simp only [← mul_sum, sum_wave_quotients wave_ne, mul_ite, mul_zero, sum_ite_eq, mem_univ,
    ite_true]
  rw [mul_right_comm, inv_mul_cancel₀ (by norm_num), one_mul]

lemma norm_partner {wave : AddChar (ZMod 97) ℂ} (wave_ne : wave ≠ 1)
    (denominator : (ZMod 97)ˣ → ℂ) : ‖partner wave denominator‖ = size denominator := by
  rw [← sq_eq_sq₀ (norm_nonneg _) (zero_le_size _), size_sq_eq_sum]
  have h := inner_partner wave_ne denominator denominator
  rw [inner_self_eq_norm_sq_to_K] at h
  simp only [Complex.mul_conj'] at h
  refine Complex.ofReal_injective ?_
  rw [Complex.ofReal_sum]
  simp only [Complex.ofReal_pow]
  exact h

/-- What a product of a function of `a` and a function of `b` shares with a wave of the quotient. -/
noncomputable def wavePairing (wave : AddChar (ZMod 97) ℂ) (numerator : ZMod 97 → ℂ)
    (denominator : (ZMod 97)ˣ → ℂ) : ℂ :=
  ∑ a, ∑ b : (ZMod 97)ˣ, numerator a * denominator b * conj (wave (a / (b : ZMod 97)))

lemma wavePairing_eq (wave : AddChar (ZMod 97) ℂ) (numerator : ZMod 97 → ℂ)
    (denominator : (ZMod 97)ˣ → ℂ) : wavePairing wave numerator denominator =
      ((√97 : ℝ) : ℂ) * ⟪partner wave denominator, WithLp.toLp 2 numerator⟫ := by
  simp only [wavePairing, partner, PiLp.inner_apply, RCLike.inner_apply, map_mul, map_inv₀,
    Complex.conj_ofReal, map_sum, Complex.conj_conj, mul_sum]
  refine sum_congr rfl fun a _ => sum_congr rfl fun b _ => ?_
  linear_combination -(numerator a * denominator b * conj (wave (a / (b : ZMod 97)))) *
    mul_inv_cancel₀ sqrt_ninety_seven_ne

/-- **No numerators pair better with a wave** than by `√97` times the product of the sizes. -/
lemma norm_wavePairing_le {wave : AddChar (ZMod 97) ℂ} (wave_ne : wave ≠ 1)
    (numerator : ZMod 97 → ℂ) (denominator : (ZMod 97)ˣ → ℂ) :
    ‖wavePairing wave numerator denominator‖ ≤ √97 * (size numerator * size denominator) := by
  have h := norm_inner_le_norm (𝕜 := ℂ) (partner wave denominator) (WithLp.toLp 2 numerator)
  rw [norm_partner wave_ne, EuclideanSpace.norm_eq (WithLp.toLp 2 numerator), mul_comm] at h
  rw [wavePairing_eq, norm_mul, Complex.norm_real, Real.norm_of_nonneg (Real.sqrt_nonneg _)]
  exact mul_le_mul_of_nonneg_left h (Real.sqrt_nonneg _)

/-- **The partner reaches this bound.** -/
lemma wavePairing_partner {wave : AddChar (ZMod 97) ℂ} (wave_ne : wave ≠ 1)
    (denominator : (ZMod 97)ˣ → ℂ) :
    wavePairing wave (partner wave denominator) denominator =
      ((√97 * size denominator ^ 2 : ℝ) : ℂ) := by
  have h : ⟪partner wave denominator, partner wave denominator⟫ =
      ((size denominator ^ 2 : ℝ) : ℂ) := by
    rw [inner_self_eq_norm_sq_to_K, norm_partner wave_ne]
    norm_cast
  rw [wavePairing_eq, Complex.ofReal_mul, ← h]

/-- A wave turned by any phase has a value with a real part of at least half its size. -/
lemma half_norm_le_of_re_le {wave : AddChar (ZMod 97) ℂ} (wave_ne : wave ≠ 1) (turned : ℂ)
    {most : ℝ} (le : ∀ q, (turned * conj (wave q)).re ≤ most) : ‖turned‖ / 2 ≤ most := by
  have flat : ∑ q, wave q = 0 := AddChar.sum_eq_zero_of_ne_one wave_ne
  have flatConj : ∑ q, conj (wave q) = 0 := by rw [← map_sum, flat, map_zero]
  have flatSquare : ∑ q, wave q * wave q = 0 := by
    have two_ne : (2 : ZMod 97) ≠ 0 := by decide
    calc _ = ∑ q, wave (Equiv.mulLeft₀ 2 two_ne q) := sum_congr rfl fun q _ => by
          rw [← AddChar.map_add_eq_mul, ← two_mul]
          rfl
      _ = 0 := (Equiv.sum_comp _ fun q => wave q).trans flat
  have total : ∑ q, (turned * conj (wave q)).re = 0 := by
    rw [← Complex.re_sum, ← mul_sum, flatConj, mul_zero, Complex.zero_re]
  have share : ∑ q, wave q * ((most - (turned * conj (wave q)).re : ℝ) : ℂ) =
      -(97 / 2 * turned) := by
    have term (q : ZMod 97) : wave q * ((most - (turned * conj (wave q)).re : ℝ) : ℂ) =
        most * wave q - turned / 2 - conj turned / 2 * (wave q * wave q) := by
      have unimodular : wave q * conj (wave q) = 1 := by
        rw [Complex.mul_conj', AddChar.norm_apply]; norm_num
      rw [Complex.ofReal_sub, Complex.re_eq_add_conj, map_mul, Complex.conj_conj]
      linear_combination -(turned / 2) * unimodular
    simp only [term, sum_sub_distrib, ← mul_sum, flat, flatSquare, sum_const, card_univ, ZMod.card,
      nsmul_eq_mul]
    push_cast
    ring
  have bound : ‖∑ q, wave q * ((most - (turned * conj (wave q)).re : ℝ) : ℂ)‖ ≤ 97 * most := by
    refine (norm_sum_le _ _).trans ?_
    simp only [norm_mul, AddChar.norm_apply, one_mul, Complex.norm_real,
      Real.norm_of_nonneg (sub_nonneg.mpr (le _)), sum_sub_distrib, total, sum_const, card_univ,
      ZMod.card, nsmul_eq_mul]
    norm_num
  rw [share, norm_neg, norm_mul] at bound
  norm_num at bound
  linarith

end Transformer.TwoBases.SelfFound
