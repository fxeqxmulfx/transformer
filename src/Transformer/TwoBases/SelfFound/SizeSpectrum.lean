module

public import Transformer.TwoBases.SelfFound.SizeCarries

/-!
# The cheapest layer is the whole Fourier transform, each character once and equally loud

Source: the question whether weight decay makes product units find their bases by themselves, for
one operation.

* `spectrum_of_least_decay`: in a layer of least weight decay among those that reproduce the labels
  of the sum, every character of `G` has exactly one unit, all other units are zero, and all three
  functions of every unit have the same amplitude `|G| ^ (-1/3)`. So the layer is the discrete
  Fourier transform, up to the order of the units and to phases of product `1` in each unit.
  `exists_least_decay` shows that such a layer exists at every width of at least `|G|`.

The width is free: a layer with more units than characters leaves the surplus at zero. Morwani,
Edelman, Oncescu, Zhao and Kakade (arXiv 2311.07568, §4) prove one frequency in each neuron for the
activation `x²`, for networks that maximize a margin in the norm `L_{2,3}`. Here the units multiply
and fit the labels, and the ordinary weight decay, the sum of all squares, is enough.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate

variable {G : Type*} [AddCommGroup G] {k : Type*} {left right out : k → G → ℂ}
  [Fintype G] [DecidableEq G] [Fintype k]

omit [DecidableEq G] in
/-- When each character has one unit and nothing else is left, the least weight decay makes the
three amplitudes of every unit equal. -/
lemma amplitudes_of_least_decay
    (attained : weightDecay left right out = 3 * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ))
    {unit : AddChar G ℂ → k} (injective : Function.Injective unit)
    (rest : ∀ j ∉ Set.range unit, left j = 0 ∧ right j = 0 ∧ out j = 0)
    (carries : ∀ character, IsCharacterUnit left right out (unit character) character)
    (product : ∀ character, left (unit character) 0 * right (unit character) 0 *
      out (unit character) 0 * Fintype.card G = 1) (character : AddChar G ℂ) :
    ‖left (unit character) 0‖ = ((Fintype.card G : ℝ) ^ (1 / 3 : ℝ))⁻¹ ∧
      ‖right (unit character) 0‖ = ((Fintype.card G : ℝ) ^ (1 / 3 : ℝ))⁻¹ ∧
      ‖out (unit character) 0‖ = ((Fintype.card G : ℝ) ^ (1 / 3 : ℝ))⁻¹ := by
  classical
  have hcard : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  rw [rpow_four_thirds hcard] at attained
  have hcube := rpow_third_cube hcard.le
  have hroot : 0 < (Fintype.card G : ℝ) ^ (1 / 3 : ℝ) := Real.rpow_pos_of_pos hcard _
  generalize (Fintype.card G : ℝ) ^ (1 / 3 : ℝ) = root at attained hcube hroot ⊢
  set energy : AddChar G ℂ → ℝ := fun character =>
    ‖left (unit character) 0‖ ^ 2 + ‖right (unit character) 0‖ ^ 2 + ‖out (unit character) 0‖ ^ 2
    with henergy
  have hdecay : weightDecay left right out = ∑ character, Fintype.card G * energy character := by
    refine (Fintype.sum_of_injective unit injective _ _ (fun j hj => ?_) fun character => ?_).symm
    · obtain ⟨hl, hr, ho⟩ := rest j hj
      simp [hl, hr, ho, size]
    · rw [size_sq_of_norm (carries character).norm_left,
        size_sq_of_norm (carries character).norm_right,
        size_sq_of_norm (carries character).norm_out, henergy]
      ring
  have hsquares : ∀ character, ‖left (unit character) 0‖ ^ 2 * ‖right (unit character) 0‖ ^ 2 *
      ‖out (unit character) 0‖ ^ 2 = ((root⁻¹) ^ 2) ^ 3 := fun character => by
    have h := congrArg norm (product character)
    rw [norm_mul, norm_mul, norm_mul, norm_one, Complex.norm_natCast, ← hcube] at h
    rw [← mul_pow, ← mul_pow, eq_inv_of_mul_eq_one_left h]
    ring
  have hleast : ∀ character, 3 * (root⁻¹) ^ 2 ≤ energy character := fun character => by
    have h := mul_le_mean_cube (sq_nonneg ‖left (unit character) 0‖)
      (sq_nonneg ‖right (unit character) 0‖) (sq_nonneg ‖out (unit character) 0‖)
    rw [hsquares] at h
    have := le_of_pow_le_pow_left₀ three_ne_zero (by positivity) h
    rw [henergy]
    linarith
  have hsum : ∑ _character : AddChar G ℂ, Fintype.card G * (3 * (root⁻¹) ^ 2) =
      ∑ character, Fintype.card G * energy character := by
    rw [← hdecay, attained, Finset.sum_const, Finset.card_univ, AddChar.card_eq, nsmul_eq_mul,
      ← hcube]
    field_simp
  have heq := (Finset.sum_eq_sum_iff_of_le fun character _ =>
    mul_le_mul_of_nonneg_left (hleast character) hcard.le).mp hsum character (mem_univ _)
  obtain ⟨hl, hr, ho⟩ := eq_of_mean_cube (sq_nonneg _) (sq_nonneg _) (sq_nonneg _) (by positivity)
    (hsquares character) (mul_left_cancel₀ hcard.ne' heq).symm
  have hinv : 0 ≤ root⁻¹ := by positivity
  exact ⟨(sq_eq_sq₀ (norm_nonneg _) hinv).mp hl, (sq_eq_sq₀ (norm_nonneg _) hinv).mp hr,
    (sq_eq_sq₀ (norm_nonneg _) hinv).mp ho⟩

/-- **The cheapest layer is the discrete Fourier transform.** In a layer of least weight decay that
reproduces the labels of the sum, each character of `G` has exactly one unit, the units left over
are zero, the three amplitudes of each unit are all `|G| ^ (-1/3)`, and their product is
`1 / |G|`, so the phases of a unit cancel. -/
theorem spectrum_of_least_decay (fits : FitsLabels left right out)
    (attained : weightDecay left right out = 3 * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ)) :
    ∃ unit : AddChar G ℂ ↪ k,
      (∀ j ∉ Set.range unit, left j = 0 ∧ right j = 0 ∧ out j = 0) ∧
      ∀ character, IsCharacterUnit left right out (unit character) character ∧
        left (unit character) 0 * right (unit character) 0 * out (unit character) 0 *
          Fintype.card G = 1 ∧
        ‖left (unit character) 0‖ = ((Fintype.card G : ℝ) ^ (1 / 3 : ℝ))⁻¹ ∧
        ‖right (unit character) 0‖ = ((Fintype.card G : ℝ) ^ (1 / 3 : ℝ))⁻¹ ∧
        ‖out (unit character) 0‖ = ((Fintype.card G : ℝ) ^ (1 / 3 : ℝ))⁻¹ := by
  classical
  have hcard : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  have single : ∀ j, (left j = 0 ∧ right j = 0 ∧ out j = 0) ∨
      ∃ other, IsCharacterUnit left right out j other := fun j =>
    (exists_character_of_least_decay fits attained j).imp_right
      fun ⟨hl, hr, ho, character, h⟩ => ⟨character, hl, hr, ho, h⟩
  -- the amplitude of a character at the answer `0`, through the labels
  have hlabel : ∀ character : AddChar G ℂ,
      ∑ j, ∑ x, conj (character x) * (left j x * right j 0 * out j 0) = 1 := fun character => by
    rw [Finset.sum_comm]
    have hx : ∀ x, ∑ j, conj (character x) * (left j x * right j 0 * out j 0) =
        if x = 0 then 1 else 0 := fun x => by
      rw [← Finset.mul_sum]
      have h : ∑ j, left j x * right j 0 * out j 0 = if 0 = x + 0 then 1 else 0 := fits x 0 0
      rw [h, add_zero]
      by_cases hx : x = 0 <;> simp [hx, eq_comm]
    simp [hx]
  have hexists : ∀ character, ∃ j, IsCharacterUnit left right out j character := fun character => by
    by_contra! h
    have := hlabel character
    rw [Finset.sum_eq_zero fun j _ => (sum_conj_mul_unit character j (single j)).2 (h j)] at this
    exact zero_ne_one this
  choose unit hunit using hexists
  have hinjective : Function.Injective unit := fun first second h => by
    ext x
    exact mul_left_cancel₀ (hunit first).1
      (((hunit first).2.2.2.1 x).symm.trans (h ▸ (hunit second).2.2.2.1 x))
  have hrest : ∀ j ∉ Set.range unit, left j = 0 ∧ right j = 0 ∧ out j = 0 := fun j hj =>
    (single j).resolve_right fun ⟨other, hother⟩ =>
      hj ⟨other, character_unit_unique fits attained (hunit other) hother⟩
  have hproduct : ∀ character, left (unit character) 0 * right (unit character) 0 *
      out (unit character) 0 * Fintype.card G = 1 := fun character => by
    have h := hlabel character
    rw [Finset.sum_eq_single (unit character) (fun j _ hj =>
      (sum_conj_mul_unit character j (single j)).2 fun hc =>
        hj (character_unit_unique fits attained hc (hunit character))) (by simp),
      (sum_conj_mul_unit character _ (single _)).1 (hunit character)] at h
    rw [← h, mul_comm]
  exact ⟨⟨unit, hinjective⟩, hrest, fun character => ⟨hunit character, hproduct character,
    amplitudes_of_least_decay attained hinjective hrest hunit hproduct character⟩⟩

end Transformer.TwoBases.SelfFound
