module

public import Transformer.TwoBases.SelfFound.EndsServedConjugate

/-!
# What the waves say of units with real weights

Source: the question what the waves of an end say of the characters in its first layer
(`EndsServed`), for the real weights of a trained network.

A real function of the denominator has a Dirichlet character and its conjugate with the same
modulus. Where the waves tell the two apart, a unit cannot serve all of the waves with `1`: its mean
service is at most `(1 + blur) / 2` (`meanService_le_of_told` in `EndsServedMost`). With few waves
that can be near `1` too.

* `real_unit_of_service`: for real weights the characters of `exists_class_of_service` agree with
  their own conjugates at the ratios of the waves, or half of the unit is the most that one class of
  characters can have, and the class and its conjugate together have the share
  `(2 * (service - blur) / (1 - blur)) ^ 2`.
* `real_unit_of_all_waves`: for all `96` waves a real unit with a mean service above `1 / 2` holds
  the trivial character or the Legendre symbol, and all other units hold mostly one character with
  its conjugate if their service is near `1 / 2`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97 fintypeCharacter

variable {waves : Finset (ZMod 97)ˣ} {numerator : ZMod 97 → ℂ} {denominator : (ZMod 97)ˣ → ℂ}

open scoped Classical in
/-- The class of `exists_class_holding` for real values: it is its own conjugate, or the conjugate
class holds as much. -/
lemma exists_real_class_holding (first : ∀ a, conj (numerator a) = numerator a)
    (second : ∀ b, conj (denominator b) = denominator b) (nonempty : waves.Nonempty) :
    ∃ character, (AgreeOn waves character character⁻¹ ∧
      meanService waves numerator denominator - blur waves ≤ (1 - blur waves) *
        ∑ another with AgreeOn waves character another, ‖holding numerator denominator another‖) ∨
      (¬AgreeOn waves character character⁻¹ ∧
      2 * (meanService waves numerator denominator - blur waves) ≤ (1 - blur waves) *
        ∑ another with AgreeOn waves character another ∨ AgreeOn waves character⁻¹ another,
          ‖holding numerator denominator another‖) := by
  obtain ⟨character, reach⟩ := exists_class_holding (numerator := numerator)
    (denominator := denominator) nonempty
  refine ⟨character, ?_⟩
  by_cases own : AgreeOn waves character character⁻¹
  · exact Or.inl ⟨own, reach⟩
  have mirrored : ∑ another with AgreeOn waves character⁻¹ another,
      ‖holding numerator denominator another‖ = ∑ another with AgreeOn waves character another,
        ‖holding numerator denominator another‖ := by
    refine sum_equiv (Equiv.inv _) (fun another => ?_) fun another _ =>
      (norm_holding_inv first second another).symm
    rw [mem_filter_univ, mem_filter_univ, Equiv.inv_apply, ← agreeOn_inv, inv_inv]
  have apart : Disjoint (univ.filter fun another => AgreeOn waves character another)
      (univ.filter fun another => AgreeOn waves character⁻¹ another) :=
    disjoint_left.mpr fun another left right => own fun r hr s hs =>
      ((mem_filter.mp left).2 r hr s hs).trans ((mem_filter.mp right).2 r hr s hs).symm
  refine Or.inr ⟨own, ?_⟩
  rw [filter_or, sum_union apart, mirrored]
  linarith

open scoped Classical in
/-- **What the waves say of a unit with real weights.** Take a nonempty set of waves and a unit
`f (a) * g (b)` with real values whose mean service over these waves is at least their blur. Let
`share` be `(service - blur) / (1 - blur)`. There is a character for which one of two cases holds.

* It agrees with its conjugate at all ratios of the waves, and the characters that agree with it
  have at least the share `share ^ 2` of the square of `g`.
* It does not. Then `share` is at most `1 / 2`, and the characters that agree with it or with its
  conjugate have at least the share `(2 * share) ^ 2`.

**What it does not say.** A trained network can have a mean service below the blur of its waves, and
then nothing follows. -/
theorem real_unit_of_service (first : ∀ a, conj (numerator a) = numerator a)
    (second : ∀ b, conj (denominator b) = denominator b) (nonempty : waves.Nonempty)
    (served : blur waves ≤ meanService waves numerator denominator) :
    ∃ character, (AgreeOn waves character character⁻¹ ∧
      ((meanService waves numerator denominator - blur waves) / (1 - blur waves)) ^ 2 *
        size denominator ^ 2 ≤ ∑ another with AgreeOn waves character another,
          ‖characterPart denominator another‖ ^ 2) ∨
      (¬AgreeOn waves character character⁻¹ ∧
      (meanService waves numerator denominator - blur waves) / (1 - blur waves) ≤ 1 / 2 ∧
      (2 * ((meanService waves numerator denominator - blur waves) / (1 - blur waves))) ^ 2 *
        size denominator ^ 2 ≤ ∑ another with AgreeOn waves character another ∨
          AgreeOn waves character⁻¹ another, ‖characterPart denominator another‖ ^ 2) := by
  have room : 0 < 1 - blur waves := sub_pos.mpr blur_lt_one
  set share := (meanService waves numerator denominator - blur waves) / (1 - blur waves) with hshare
  have share_nonneg : 0 ≤ share := div_nonneg (sub_nonneg.mpr served) room.le
  obtain ⟨character, ⟨own, reach⟩ | ⟨apart, reach⟩⟩ := exists_real_class_holding
    (waves := waves) first second nonempty
  · exact ⟨character, Or.inl ⟨own,
      (sq_mul_le_of_holding share_nonneg ((div_le_iff₀' room).mpr reach)).1⟩⟩
  have double := (div_le_iff₀' room).mpr reach
  rw [mul_div_assoc, ← hshare] at double
  have whole := double.trans ((sum_le_univ_sum_of_nonneg fun another =>
    norm_nonneg (holding numerator denominator another)).trans
      (sum_norm_holding_le numerator denominator))
  exact ⟨character, Or.inr ⟨apart, by linarith, (sq_mul_le_of_holding (by linarith) double).1⟩⟩

/-- A character that is its own conjugate is the trivial one or the Legendre symbol. -/
lemma eq_one_or_legendre {character : MulChar (ZMod 97) ℂ} (own : character⁻¹ = character) :
    character = 1 ∨ character = legendre := by
  have square : character * character = 1 := by
    nth_rewrite 1 [← own]
    exact inv_mul_cancel character
  have agree : ∀ r ∈ squares,
      (1 : MulChar (ZMod 97) ℂ) (r : ZMod 97) = character (r : ZMod 97) := by
    intro r member
    have quadratic : quadraticChar (ZMod 97) (r : ZMod 97) = 1 := by
      have h := legendre_of_mem member
      rw [legendre, MulChar.ringHomComp_apply, eq_intCast] at h
      exact_mod_cast h
    obtain ⟨x, root⟩ := (quadraticChar_one_iff_isSquare r.ne_zero).mp quadratic
    have x_ne : x ≠ 0 := fun zero => r.ne_zero (by rw [root, zero, zero_mul])
    rw [MulChar.one_apply_coe, root, map_mul, ← MulChar.mul_apply, square,
      MulChar.one_apply x_ne.isUnit]
  simpa only [one_mul] using eq_or_mul_legendre agree

/-- **Real units and all `96` waves.** Take a unit `f (a) * g (b)` with real values and its mean
service over all `96` waves. Either the trivial character or the Legendre symbol has at least the
square of the service as its share of the square of `g`. Or the service is at most `1 / 2`, and one
character and its conjugate together have the share `(2 * service) ^ 2`.

**What it does not say.** It speaks of all waves. A trained network has few of them, and there the
`blur` counts (`real_unit_of_service`). -/
theorem real_unit_of_all_waves (first : ∀ a, conj (numerator a) = numerator a)
    (second : ∀ b, conj (denominator b) = denominator b) :
    ∃ character, ((character = 1 ∨ character = legendre) ∧
      meanService univ numerator denominator ^ 2 * size denominator ^ 2 ≤
        ‖characterPart denominator character‖ ^ 2) ∨
      (meanService univ numerator denominator ≤ 1 / 2 ∧
      (2 * meanService univ numerator denominator) ^ 2 * size denominator ^ 2 ≤
        ‖characterPart denominator character‖ ^ 2 +
          ‖characterPart denominator character⁻¹‖ ^ 2) := by
  classical
  have generates := ratioGroup_eq_top (waves := univ) (by rw [card_univ, card_nonzero]; norm_num)
  obtain ⟨character, cases⟩ := real_unit_of_service first second univ_nonempty
    (blur_univ.trans_le meanService_nonneg)
  simp only [blur_univ, sub_zero, div_one] at cases
  refine ⟨character, cases.imp (fun ⟨own, share⟩ => ⟨eq_one_or_legendre
    (own.eq_of_closure generates), share.trans ?_⟩) fun ⟨apart, half, share⟩ => ⟨half,
      share.trans ?_⟩⟩
  · exact (sum_le_sum_of_subset_of_nonneg (t := {character}) (fun another member =>
      mem_singleton.mpr ((mem_filter.mp member).2.eq_of_closure generates))
        fun _ _ _ => sq_nonneg _).trans_eq (sum_singleton _ _)
  · have differs : character ≠ character⁻¹ := fun same => apart (by
      rw [← same]
      exact fun _ _ _ _ => rfl)
    refine (sum_le_sum_of_subset_of_nonneg (t := {character, character⁻¹})
      (fun another member => ?_) fun _ _ _ => sq_nonneg _).trans_eq (sum_pair differs)
    rcases (mem_filter.mp member).2 with same | other
    · exact mem_insert.mpr (Or.inl (same.eq_of_closure generates))
    · exact mem_insert.mpr (Or.inr (mem_singleton.mpr (other.eq_of_closure generates)))

/-- The trivial character with its best numerators is a real unit that serves every wave with `1`.
It satisfies the hypotheses of both theorems, and only the first of their cases can hold. A unit for
the second case is in `EndsServedSampleReaches`. -/
example := real_unit_of_all_waves (denominator := fun _ => 1) partner_one_real fun _ => map_one _

example := real_unit_of_service (waves := squares) (denominator := fun _ => 1) partner_one_real
  (fun _ => map_one _) (card_pos.mp (by rw [card_squares]; norm_num))
    (blur_squares.trans_le meanService_nonneg)

/-- Its service. -/
example (r : (ZMod 97)ˣ) : service (waveAt r) (partner (waveAt 1) fun _ => 1) (fun _ => 1) = 1 :=
  service_partner (fun zero => one_ne_zero (α := ℂ) (congrFun zero 1)) (factor := 1) fun _ =>
    (one_mul 1).symm

end Transformer.TwoBases.SelfFound
