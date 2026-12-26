module

public import Transformer.TwoBases.SelfFound.EndsBlur
public import Transformer.TwoBases.SelfFound.EndsService

/-!
# A unit that serves a set of waves holds characters that agree at their ratios

Source: the question what the waves of an end say of the characters in its first layer. At some
local minima of the loss on `a / b + c` modulo 97 each unit of the first layer mixes a Dirichlet
character with its product with the Legendre symbol (`EndsMain`). They have the waves of the `48`
squares, whose ratios cannot tell these two apart. Here is the statement for any set of waves, and
for a unit that serves them only in part. All of it can be computed from the weights of one unit.

* `meanService`: the mean of the `service` of a unit over a set of waves, from `0` to `1`.
* `exists_class_of_service`: if it is above the `blur` of the set, characters that agree at all
  ratios of the waves hold an explicit share of the denominators and of the numerators.

`EndsServedCases` has the cases of all waves, of the squares, and of waves whose ratios generate all
nonzero residues.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97 fintypeCharacter

variable {waves : Finset (ZMod 97)ˣ} {numerator : ZMod 97 → ℂ} {denominator : (ZMod 97)ˣ → ℂ}

/-- The mean over some waves of how well a unit serves them. -/
noncomputable def meanService (waves : Finset (ZMod 97)ˣ) (numerator : ZMod 97 → ℂ)
    (denominator : (ZMod 97)ˣ → ℂ) : ℝ :=
  (∑ r ∈ waves, service (waveAt r) numerator denominator) / waves.card

lemma meanService_nonneg : 0 ≤ meanService waves numerator denominator :=
  div_nonneg (sum_nonneg fun _ _ => service_nonneg _ _ _) (Nat.cast_nonneg _)

lemma meanService_le_one : meanService waves numerator denominator ≤ 1 := by
  refine div_le_one_of_le₀ ((sum_le_sum fun r _ => service_le_one (waveAt_ne r) _ _).trans_eq ?_)
    (Nat.cast_nonneg _)
  rw [sum_const, nsmul_eq_mul, mul_one]

open scoped Classical in
/-- **Two characters in one unit help each other as far as the waves cannot tell them apart.** -/
lemma meanService_le_sum (nonempty : waves.Nonempty) :
    meanService waves numerator denominator ≤ ∑ character, ∑ another,
      ‖holding numerator denominator character‖ * ‖holding numerator denominator another‖ *
        if AgreeOn waves character another then 1 else blur waves := by
  have card_pos : (0 : ℝ) < waves.card := Nat.cast_pos.mpr (card_pos.mpr nonempty)
  rw [meanService, div_le_iff₀ card_pos]
  set held := holding numerator denominator with hheld
  have expand : ((∑ r ∈ waves, service (waveAt r) numerator denominator : ℝ) : ℂ) =
      ∑ character, ∑ another, held character * conj (held another) *
        ∑ r ∈ waves, character (r : ZMod 97) * conj (another (r : ZMod 97)) := by
    have term (r : (ZMod 97)ˣ) : ((service (waveAt r) numerator denominator : ℝ) : ℂ) =
        ∑ character, ∑ another, held character * conj (held another) *
          (character (r : ZMod 97) * conj (another (r : ZMod 97))) := by
      rw [service_eq, Complex.ofReal_pow, ← Complex.mul_conj', map_sum, sum_mul_sum]
      refine sum_congr rfl fun character _ => sum_congr rfl fun another _ => ?_
      rw [map_mul]
      ring
    rw [Complex.ofReal_sum]
    simp only [term, mul_sum]
    rw [sum_comm]
    exact sum_congr rfl fun character _ => sum_comm
  have bound : ‖((∑ r ∈ waves, service (waveAt r) numerator denominator : ℝ) : ℂ)‖ ≤
      ∑ character, ∑ another, ‖held character‖ * ‖held another‖ *
        ((if AgreeOn waves character another then 1 else blur waves) * waves.card) := by
    rw [expand]
    refine norm_sum_le_of_le _ fun character _ => norm_sum_le_of_le _ fun another _ => ?_
    rw [norm_mul, norm_mul, RCLike.norm_conj]
    refine mul_le_mul_of_nonneg_left ?_ (by positivity)
    split_ifs with agree
    · rw [one_mul]
      exact norm_sum_mul_conj_le_card
    · exact norm_sum_mul_conj_le agree
  rw [Complex.norm_real] at bound
  refine (le_abs_self _).trans (bound.trans_eq ?_)
  simp only [sum_mul, mul_assoc]

open scoped Classical in
/-- Some class of characters that agree at the ratios holds as much as the mean service asks. -/
lemma exists_class_holding (nonempty : waves.Nonempty) :
    ∃ character, meanService waves numerator denominator - blur waves ≤ (1 - blur waves) *
      ∑ another with AgreeOn waves character another, ‖holding numerator denominator another‖ := by
  have room : 0 < 1 - blur waves := sub_pos.mpr blur_lt_one
  set held := fun character => ‖holding numerator denominator character‖ with hheld
  have held_nonneg (character) : 0 ≤ held character := norm_nonneg _
  have total : ∑ character, held character ≤ 1 := sum_norm_holding_le numerator denominator
  obtain ⟨character, largest⟩ := Finite.exists_max
    fun character => ∑ another with AgreeOn waves character another, held another
  refine ⟨character, ?_⟩
  set most := ∑ another with AgreeOn waves character another, held another with hmost
  have most_nonneg : 0 ≤ most := sum_nonneg fun _ _ => held_nonneg _
  have row (first : MulChar (ZMod 97) ℂ) : ∑ another, held first * held another *
      (if AgreeOn waves first another then 1 else blur waves) ≤
        held first * (blur waves + (1 - blur waves) * most) := by
    have split : ∑ another, held first * held another *
        (if AgreeOn waves first another then 1 else blur waves) =
          held first * (blur waves * ∑ another, held another + (1 - blur waves) *
            ∑ another with AgreeOn waves first another, held another) := by
      rw [sum_filter, mul_sum, mul_sum, ← sum_add_distrib, mul_sum]
      refine sum_congr rfl fun another _ => ?_
      split_ifs <;> ring
    rw [split]
    refine mul_le_mul_of_nonneg_left (add_le_add ?_ ?_) (held_nonneg _)
    · exact mul_le_of_le_one_right (blur_nonneg (waves := waves)) total
    · have small := largest first
      exact mul_le_mul_of_nonneg_left small room.le
  have bound := (meanService_le_sum (numerator := numerator) (denominator := denominator)
    nonempty).trans (sum_le_sum fun first _ => row first)
  rw [← sum_mul] at bound
  have base : 0 ≤ blur waves + (1 - blur waves) * most := by
    have first := blur_nonneg (waves := waves)
    have second := mul_nonneg room.le most_nonneg
    linarith
  have reach := bound.trans (mul_le_mul_of_nonneg_right total base)
  rw [one_mul] at reach
  linarith

/-- Characters of which a unit holds `share` or more have at least the share `share ^ 2` of the
squares of its two functions. -/
lemma sq_mul_le_of_holding {characters : Finset (MulChar (ZMod 97) ℂ)} {share : ℝ}
    (share_nonneg : 0 ≤ share)
    (share_le : share ≤ ∑ another ∈ characters, ‖holding numerator denominator another‖) :
    share ^ 2 * size denominator ^ 2 ≤
        ∑ another ∈ characters, ‖characterPart denominator another‖ ^ 2 ∧
      share ^ 2 * size numerator ^ 2 ≤
        ∑ another ∈ characters, ‖numeratorPart numerator another‖ ^ 2 := by
  have product := (mul_le_mul_of_nonneg_right (pow_le_pow_left₀ share_nonneg share_le 2)
    (sq_nonneg (size numerator * size denominator))).trans
      (sq_sum_norm_holding_le numerator denominator _)
  have first := sum_numeratorPart_le numerator characters
  have second := (sum_le_univ_sum_of_nonneg (s := characters)
    fun another => sq_nonneg ‖characterPart denominator another‖).trans_eq
      (sum_characterPart_sq denominator)
  by_cases zero : size numerator * size denominator = 0
  · have none : share = 0 := le_antisymm (share_le.trans_eq (by simp [holding, zero])) share_nonneg
    rw [none]
    simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, zero_mul]
    exact ⟨sum_nonneg fun _ _ => sq_nonneg _, sum_nonneg fun _ _ => sq_nonneg _⟩
  have numerator_pos := (zero_le_size numerator).lt_of_ne' (left_ne_zero_of_mul zero)
  have denominator_pos := (zero_le_size denominator).lt_of_ne' (right_ne_zero_of_mul zero)
  constructor
  · refine le_of_mul_le_mul_right ?_ (pow_pos numerator_pos 2)
    calc _ = share ^ 2 * (size numerator * size denominator) ^ 2 := by ring
      _ ≤ _ := product.trans (mul_le_mul_of_nonneg_left first (by positivity))
  · refine le_of_mul_le_mul_right ?_ (pow_pos denominator_pos 2)
    calc _ = share ^ 2 * (size numerator * size denominator) ^ 2 := by ring
      _ ≤ _ := product.trans (mul_le_mul_of_nonneg_right second (by positivity))
      _ = _ := mul_comm _ _

open scoped Classical in
/-- **What the waves of a unit say of its characters.** Take a unit `f (a) * g (b)` and any
nonempty set of waves. If its mean service over these waves is at least their blur, there is a
character such that those that agree with it at all ratios of the waves hold at least the share
`((service - blur) / (1 - blur)) ^ 2` of the square of `g`, and the same share of the square of
`f`, for `f` in the best numerators of these characters.

**What it does not say.** It says nothing for a service below the blur, and the blur of a few waves
can be near `1`. It does not say which characters agree: for one wave all do. For real weights a
unit whose characters the waves all tell from their conjugates has a service of at most
`(1 + blur) / 2` (`meanService_le_of_told` in `EndsServedMost`). That a trained unit serves its
waves well is a hypothesis here. -/
theorem exists_class_of_service (nonempty : waves.Nonempty)
    (served : blur waves ≤ meanService waves numerator denominator) :
    ∃ character,
      ((meanService waves numerator denominator - blur waves) / (1 - blur waves)) ^ 2 *
        size denominator ^ 2 ≤ ∑ another with AgreeOn waves character another,
          ‖characterPart denominator another‖ ^ 2 ∧
      ((meanService waves numerator denominator - blur waves) / (1 - blur waves)) ^ 2 *
        size numerator ^ 2 ≤ ∑ another with AgreeOn waves character another,
          ‖numeratorPart numerator another‖ ^ 2 := by
  obtain ⟨character, reach⟩ := exists_class_holding (numerator := numerator)
    (denominator := denominator) nonempty
  have room : 0 < 1 - blur waves := sub_pos.mpr blur_lt_one
  exact ⟨character, sq_mul_le_of_holding (div_nonneg (sub_nonneg.mpr served) room.le)
    ((div_le_iff₀' room).mpr reach)⟩

end Transformer.TwoBases.SelfFound
