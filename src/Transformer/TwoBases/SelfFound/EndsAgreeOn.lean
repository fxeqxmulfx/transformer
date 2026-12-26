module

public import Transformer.TwoBases.SelfFound.EndsAgree
public import Mathlib.GroupTheory.Index

/-!
# Characters that a set of waves cannot tell apart

Source: the question which characters a unit of the first layer can hold beside a given set of
additive waves (`EndsServed`).

* `AgreeOn`: two Dirichlet characters have the same value at every ratio of two of the waves.
* `AgreeOn.at_closure`: then they agree on the subgroup that the ratios generate, the `ratioGroup`.
* `AgreeOn.eq_of_closure`, `ratioGroup_eq_top`: if that is all of the nonzero residues they are
  equal, and with more than `48` waves it is.
* `agreeOn_squares`: for the waves of the `48` squares they are equal or differ by the Legendre
  symbol.
-/


@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {waves : Finset (ZMod 97)ˣ} {character another : MulChar (ZMod 97) ℂ}

/-- Two characters have the same value at the ratio of any two of the waves. -/
def AgreeOn (waves : Finset (ZMod 97)ˣ) (character another : MulChar (ZMod 97) ℂ) : Prop :=
  ∀ r ∈ waves, ∀ s ∈ waves,
    character ((r / s : (ZMod 97)ˣ) : ZMod 97) = another ((r / s : (ZMod 97)ˣ) : ZMod 97)

/-- The subgroup that the ratios of the waves generate. -/
def ratioGroup (waves : Finset (ZMod 97)ˣ) : Subgroup (ZMod 97)ˣ :=
  Subgroup.closure {ratio | ∃ r ∈ waves, ∃ s ∈ waves, ratio = r / s}

/-- **Characters that agree at the ratios agree on the subgroup that these generate.** -/
lemma AgreeOn.at_closure (agree : AgreeOn waves character another) {b : (ZMod 97)ˣ}
    (member : b ∈ ratioGroup waves) : character (b : ZMod 97) = another (b : ZMod 97) := by
  let same : Subgroup (ZMod 97)ˣ :=
    (MulChar.toUnitHom character).eqLocus (MulChar.toUnitHom another)
  have inside : ratioGroup waves ≤ same := by
    refine (Subgroup.closure_le _).mpr ?_
    rintro _ ⟨r, hr, s, hs, rfl⟩
    exact Units.ext (by simpa only [MulChar.coe_toUnitHom] using agree r hr s hs)
  have h := congrArg Units.val (inside member)
  simpa only [MulChar.coe_toUnitHom] using h

/-- If the ratios generate all nonzero residues, one character is left. -/
lemma AgreeOn.eq_of_closure (agree : AgreeOn waves character another)
    (generates : ratioGroup waves = ⊤) : another = character :=
  MulChar.ext fun b => (agree.at_closure (generates ▸ Subgroup.mem_top b)).symm

lemma norm_character (character : MulChar (ZMod 97) ℂ) (b : (ZMod 97)ˣ) :
    ‖character (b : ZMod 97)‖ = 1 := by
  have h := character_mul_conj character b
  rw [Complex.mul_conj', ← Complex.ofReal_pow] at h
  exact (pow_eq_one_iff_of_nonneg (norm_nonneg _) two_ne_zero).mp (by exact_mod_cast h)

/-- Two characters agree at the ratios if their quotient is the same at all waves. -/
lemma agreeOn_of_quotient (same : ∀ r ∈ waves, ∀ s ∈ waves,
    (character * another⁻¹) (r : ZMod 97) = (character * another⁻¹) (s : ZMod 97)) :
    AgreeOn waves character another := fun r hr s hs => by
  have h := same r hr s hs
  have split (one : MulChar (ZMod 97) ℂ) : one ((r / s : (ZMod 97)ˣ) : ZMod 97) =
      one (r : ZMod 97) * conj (one (s : ZMod 97)) := by
    have whole : one ((r / s : (ZMod 97)ˣ) : ZMod 97) * one (s : ZMod 97) =
        one (r : ZMod 97) := by
      rw [← map_mul, ← Units.val_mul, div_mul_cancel]
    rw [← whole, mul_assoc, character_mul_conj, mul_one]
  rw [MulChar.mul_apply, MulChar.mul_apply, ← conj_character, ← conj_character] at h
  rw [split, split]
  linear_combination another (r : ZMod 97) * conj (character (s : ZMod 97)) * h -
    character (r : ZMod 97) * conj (character (s : ZMod 97)) * character_mul_conj another r +
    another (r : ZMod 97) * conj (another (s : ZMod 97)) * character_mul_conj character s

/-- **More than `48` waves tell all characters apart.** -/
lemma ratioGroup_eq_top (many : 48 < waves.card) : ratioGroup waves = ⊤ := by
  obtain ⟨s, hs⟩ := card_pos.mp ((Nat.zero_le _).trans_lt many)
  have inside : (waves.image (· / s) : Set (ZMod 97)ˣ) ⊆ (ratioGroup waves : Set (ZMod 97)ˣ) := by
    rw [coe_image]
    rintro _ ⟨r, hr, rfl⟩
    exact Subgroup.subset_closure ⟨r, hr, s, hs, rfl⟩
  have count : waves.card ≤ Nat.card (ratioGroup waves) := by
    rw [← card_image_of_injective waves (div_left_injective (b := s))]
    exact (Set.ncard_coe_finset _).symm.trans_le (Set.ncard_le_ncard inside (Set.toFinite _))
  have parts := (ratioGroup waves).index_mul_card
  rw [show Nat.card (ZMod 97)ˣ = 96 from Nat.card_eq_fintype_card.trans card_nonzero] at parts
  refine Subgroup.index_eq_one.mp (le_antisymm ?_ (Nat.pos_of_ne_zero fun zero => ?_))
  · by_contra more
    have := Nat.mul_le_mul (not_le.mp more) (many.trans_le count)
    omega
  · rw [zero, zero_mul] at parts
    omega

/-- **The waves of the squares leave a character and its product with the Legendre symbol.** -/
lemma agreeOn_squares (agree : AgreeOn squares character another) :
    another = character ∨ another = character * legendre :=
  eq_or_mul_legendre fun r member => by
    simpa only [div_one] using agree r member 1 ((mem_squares 1).mpr (by simp))

/-- The waves of the squares cannot tell a character from its product with the Legendre symbol. -/
example (character : MulChar (ZMod 97) ℂ) : AgreeOn squares character (character * legendre) :=
  agreeOn_of_quotient fun r hr s hs => by
    rw [MulChar.mul_apply, MulChar.mul_apply, ← conj_character, ← conj_character,
      MulChar.mul_apply, MulChar.mul_apply, legendre_of_mem hr, legendre_of_mem hs, mul_one,
      mul_one, character_mul_conj, character_mul_conj]

end Transformer.TwoBases.SelfFound
