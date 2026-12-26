module

public import Transformer.TwoBases.SelfFound.EndsMixtures
public import Mathlib.GroupTheory.Index

/-!
# More than half of the waves ask for the characters

Source: the question below which loss a run on `a / b + c` modulo 97 must end with Dirichlet
characters (`EndsMain`).

* `SharedLines.exists_character`: lines that more than `48` waves share are multiples of Dirichlet
  characters. For `48` waves this is false: `exists_shared_not_character`.

A function that a wave turns by a constant is turned by constants by the whole subgroup that these
waves generate. A proper subgroup of the `96` nonzero residues has at most `48` elements. What the
`48` squares leave is two characters in a line at most (`two_characters_of_squares` in
`EndsAgree`).
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

/-- The residues that turn a function by a constant. -/
def turners (function : (ZMod 97)ˣ → ℂ) (nonzero : function ≠ 0) : Subgroup (ZMod 97)ˣ where
  carrier := {r | ∃ factor, ∀ b, function (r * b) = factor * function b}
  one_mem' := ⟨1, fun b => by rw [one_mul, one_mul]⟩
  mul_mem' := fun ⟨factor, turned⟩ ⟨other, also⟩ => ⟨factor * other, fun b => by
    rw [mul_assoc, turned, also, mul_assoc]⟩
  inv_mem' := fun {r} ⟨factor, turned⟩ => ⟨factor⁻¹, fun b => by
    have factor_ne : factor ≠ 0 := fun zero => nonzero (funext fun b => by
      have h := turned (r⁻¹ * b)
      rwa [mul_inv_cancel_left, zero, zero_mul] at h)
    rw [eq_inv_mul_iff_mul_eq₀ factor_ne, ← turned, mul_inv_cancel_left]⟩

lemma mem_turners {function : (ZMod 97)ˣ → ℂ} (nonzero : function ≠ 0) (r : (ZMod 97)ˣ) :
    r ∈ turners function nonzero ↔ ∃ factor, ∀ b, function (r * b) = factor * function b :=
  Iff.rfl

/-- A function that more than `48` residues turn by constants is turned so by all of them. -/
lemma turners_eq_top {function : (ZMod 97)ˣ → ℂ} (nonzero : function ≠ 0)
    {waves : Finset (ZMod 97)ˣ} (many : 48 < waves.card)
    (turned : ∀ r ∈ waves, r ∈ turners function nonzero) : turners function nonzero = ⊤ := by
  have inside : (waves : Set (ZMod 97)ˣ) ⊆ (turners function nonzero : Set (ZMod 97)ˣ) :=
    fun r member => turned r (mem_coe.mp member)
  have count : waves.card ≤ Nat.card (turners function nonzero) :=
    (Set.ncard_coe_finset waves).symm.trans_le (Set.ncard_le_ncard inside (Set.toFinite _))
  have parts := (turners function nonzero).index_mul_card
  rw [show Nat.card (ZMod 97)ˣ = 96 from Nat.card_eq_fintype_card.trans card_nonzero] at parts
  refine Subgroup.index_eq_one.mp (le_antisymm ?_ (Nat.pos_of_ne_zero fun zero => ?_))
  · by_contra more
    have := Nat.mul_le_mul (not_le.mp more) (many.trans_le count)
    omega
  · rw [zero, zero_mul] at parts
    omega

/-- **More than half of the waves ask for the characters**: each line that more than `48` waves
share is a multiple of a Dirichlet character. -/
theorem SharedLines.exists_character {waves : Finset (ZMod 97)ˣ}
    {line turn : (ZMod 97)ˣ → (ZMod 97)ˣ → ℂ} (lines : SharedLines waves line turn)
    (many : 48 < waves.card) (i : (ZMod 97)ˣ) :
    ∃ character : MulChar (ZMod 97) ℂ, ∃ scale ≠ 0, ∀ b : (ZMod 97)ˣ,
      line i b = scale * character (b : ZMod 97) := by
  have nonzero : line i ≠ 0 := fun zero => by
    have own := lines.orthonormal i i
    simp [zero] at own
  have all := turners_eq_top nonzero many fun r member => ⟨turn i r, lines.turned i r member⟩
  have turned (r : (ZMod 97)ˣ) : ∃ factor, ∀ b, line i (r * b) = factor * line i b := by
    rw [← mem_turners nonzero, all]
    exact Subgroup.mem_top r
  choose factor turned using turned
  have scale_ne : line i 1 ≠ 0 := fun zero => nonzero (funext fun b => by
    have h := turned b 1
    rwa [mul_one, zero, mul_zero] at h)
  let hom : (ZMod 97)ˣ →* ℂ :=
    { toFun := factor
      map_one' := by
        have h := turned 1 1
        rw [one_mul] at h
        exact (mul_eq_right₀ scale_ne).mp h.symm
      map_mul' := fun r other => by
        have h := turned (r * other) 1
        rw [mul_assoc, turned, turned, ← mul_assoc] at h
        exact (mul_right_cancel₀ scale_ne h).symm }
  refine ⟨MulChar.ofUnitHom hom.toHomUnits, line i 1, scale_ne, fun b => ?_⟩
  have h := turned b 1
  rw [mul_one] at h
  rw [MulChar.ofUnitHom_coe, MonoidHom.coe_toHomUnits, mul_comm, h]
  rfl

local notation "evenLine" => mixedLine (fun _ => √(1 / 2)) fun _ => √(1 / 2)

/-- **For `48` waves this is false**: the waves of the squares share the even mixtures of two
characters (`mixedLine`), and none of these is a multiple of a character. -/
theorem exists_shared_not_character : ∃ (waves : Finset (ZMod 97)ˣ)
    (line turn : (ZMod 97)ˣ → (ZMod 97)ˣ → ℂ), waves.card = 48 ∧ SharedLines waves line turn ∧
      ∀ i, ¬∃ character : MulChar (ZMod 97) ℂ, ∃ scale, ∀ b : (ZMod 97)ˣ,
        line i b = scale * character (b : ZMod 97) := by
  refine ⟨squares, evenLine, _, card_squares,
    sharedLines_mixed proportions_even, ?_⟩
  rintro i ⟨character, scale, values⟩
  have unimodular (b : (ZMod 97)ˣ) : character (b : ZMod 97) * conj (character (b : ZMod 97)) =
      1 := by
    rw [conj_character, ← MulChar.mul_apply, mul_inv_cancel, MulChar.one_apply_coe]
  have part := norm_sq_mixedLine_le (fun _ => √(1 / 2)) (fun _ => √(1 / 2)) i character
  beta_reduce at part
  rw [max_self, Real.sq_sqrt (by norm_num)] at part
  have own := (sharedLines_mixed proportions_even).orthonormal i i
  have first : ∑ b, evenLine i b * conj (character (b : ZMod 97)) =
      96 * scale := by
    simp only [values, mul_assoc, unimodular, mul_one, sum_const, card_univ, card_nonzero,
      nsmul_eq_mul]
    norm_num
  have second : ∑ b, evenLine i b * conj (evenLine i b) =
      96 * (scale * conj scale) := by
    have term (b : (ZMod 97)ˣ) : evenLine i b *
        conj (evenLine i b) = scale * conj scale := by
      rw [values, map_mul]
      linear_combination scale * conj scale * unimodular b
    simp only [term, sum_const, card_univ, card_nonzero, nsmul_eq_mul]
    norm_num
  rw [ite_eq_left rfl, second, Complex.mul_conj'] at own
  have square : 96 * ‖scale‖ ^ 2 = 1 := by exact_mod_cast own
  rw [first, norm_mul, mul_pow, Complex.norm_ofNat] at part
  linarith

/-- All `96` waves share the characters. -/
example (i : (ZMod 97)ˣ) := (sharedLines_characters univ).exists_character
  (by rw [card_univ, card_nonzero]; norm_num) i

end Transformer.TwoBases.SelfFound
