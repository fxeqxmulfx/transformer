module

public import Transformer.TwoBases.SelfFound.SpeedBlindLayer
public import Transformer.TwoBases.SelfFound.SpeedNetwork

/-!
# A start whose first layer the labels never pull

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, here how many steps are needed, for the training of `Main`.

`blindStart` is written down with whole numbers. In both layers the first unit is blind for the
labels and the others write nothing (`SpeedBlindLayer`). The reason is a sum: the only function of
the denominator that occurs is `1` at `b = 1` and `-1` at `b = -1`, the first layer writes at the
numerator `0` alone, and there the quotient does not depend on `b`. So its two values cancel in
every gradient.

`scaledBlindStart` is the same start with every function of every unit scaled by a real number of
its own. The cancellation does not see the scales, so what is proved of one start holds for all of
them.

`isUnpulled_first` is the first layer. The second one, which reads it, is in `SpeedBlindSecond`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate Matrix
open Transformer.Grokking.FlatSpectrum.DivisionSum

local instance fact97Blind : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- The function of the denominator that is `1` at `1` and `-1` at `-1`. -/
def oddPair (denominator : (ZMod 97)ˣ) : ℂ :=
  if denominator = 1 then 1 else if denominator = -1 then -1 else 0

/-- The function that is `1` off `0`. -/
def offZero (place : ZMod 97) : ℂ := if place = 0 then 0 else 1

/-- The start of the first layer. -/
def blindFirst : FirstLayer := fun j =>
  if j = 0 then (Pi.single 0 1, oddPair, offZero) else (0, oddPair, Pi.single 0 1)

/-- The start of the second layer. -/
def blindSecond : SecondLayer := fun unit =>
  if unit = 0 then (offZero, Pi.single 0 1, Pi.single 1 2) else (0, Pi.single 1 1, Pi.single 1 2)

/-- The start of the network. -/
def blindStart : ProductNetwork := (blindFirst, blindSecond)

/-- The same start with every function of every unit scaled. -/
noncomputable def scaledBlindStart (scales : (Fin 97 → ℝ × ℝ × ℝ) × (Fin 97 → ℝ × ℝ × ℝ)) :
    ProductNetwork :=
  (fun j => faded (scales.1 j) (blindFirst j), fun unit => faded (scales.2 unit) (blindSecond unit))

lemma blindStart_eq : blindStart = scaledBlindStart (fun _ => (1, 1, 1), fun _ => (1, 1, 1)) := by
  simp [blindStart, scaledBlindStart, faded]

lemma one_ne_neg_one : (1 : (ZMod 97)ˣ) ≠ -1 := by decide

lemma conj_oddPair (denominator : (ZMod 97)ˣ) :
    conj (oddPair denominator) = oddPair denominator := by
  unfold oddPair
  split_ifs <;> simp

/-- **What does not depend on the denominator cancels.** -/
lemma sum_oddPair_mul (value : ℂ) : ∑ denominator, oddPair denominator * value = 0 := by
  have split (denominator : (ZMod 97)ˣ) : oddPair denominator =
      (if denominator = 1 then 1 else 0) - if denominator = -1 then 1 else 0 := by
    unfold oddPair
    by_cases first : denominator = 1
    · simp [first, one_ne_neg_one]
    · by_cases second : denominator = -1 <;> simp [second, one_ne_neg_one.symm, first]
  rw [← sum_mul]
  simp [split]

lemma sum_oddPair_sq : ∑ denominator, oddPair denominator * oddPair denominator = 2 := by
  have split (denominator : (ZMod 97)ˣ) : oddPair denominator * oddPair denominator =
      (if denominator = 1 then 1 else 0) + if denominator = -1 then 1 else 0 := by
    unfold oddPair
    by_cases first : denominator = 1
    · simp [first, one_ne_neg_one]
    · by_cases second : denominator = -1 <;> simp [second, one_ne_neg_one.symm, first]
  simp only [split, sum_add_distrib, sum_ite_eq', mem_univ, ite_true]
  norm_num

lemma sum_offZero_sq : ∑ place, offZero place * offZero place = 96 := by
  have split (place : ZMod 97) :
      offZero place * offZero place = 1 - if place = 0 then 1 else 0 := by
    unfold offZero
    split_ifs <;> simp
  simp only [split, sum_sub_distrib, sum_ite_eq', mem_univ, ite_true, sum_const, card_univ,
    ZMod.card, nsmul_eq_mul]
  norm_num

lemma quotient_at_zero (denominator : (ZMod 97)ˣ) (summand : ZMod 97) :
    answer ((0, denominator), summand) = summand := by
  simp [answer]

section First

lemma readThrough_numerator (function : ZMod 97 → ℂ) :
    readThrough numeratorInput function = function := by
  funext numerator
  simp [readThrough, numeratorInput]

lemma gather_numerator (values : ZMod 97 → ℂ) : gather numeratorInput values = values := by
  funext channel
  simp [gather, numeratorInput]

/-- The pull of the labels on the first function, for a function of the answer that is constant off
`0`. -/
lemma pullLeft_quotient {out : ZMod 97 → ℂ} {inside outside : ℂ}
    (form : ∀ place, out place = if place = 0 then inside else outside) :
    pullLeft quotientLabels oddPair out = 0 := by
  funext numerator
  have reads (denominator : (ZMod 97)ˣ) :
      ∑ candidate, quotientLabels numerator denominator candidate *
        (conj (oddPair denominator) * conj (out candidate)) =
          oddPair denominator * conj (if numerator = 0 then inside else outside) := by
    simp only [quotientLabels, ite_mul, one_mul, zero_mul, sum_ite_eq', mem_univ, ite_true,
      conj_oddPair, form]
    simp only [answer, add_zero, div_eq_zero_iff, Units.ne_zero, or_false]
  rw [pullLeft, sum_congr rfl fun denominator _ => reads denominator, sum_oddPair_mul]
  rfl

lemma isUnpulled_first : IsUnpulled numeratorInput quotientLabels 1 (blindFirst 0) where
  gram_nonneg := zero_le_one
  own := by rw [readThrough_numerator, gather_numerator, Complex.ofReal_one, one_smul]
  left := by
    rw [gather_numerator]
    exact pullLeft_quotient (inside := 0) (outside := 1) fun _ => rfl
  right := by
    rw [readThrough_numerator]
    funext denominator
    simp [blindFirst, pullRight, quotientLabels, quotient_at_zero, offZero, Pi.single_apply,
      apply_ite]
  out := by
    rw [readThrough_numerator]
    funext candidate
    have reads (numerator : ZMod 97) (denominator : (ZMod 97)ˣ) :
        quotientLabels numerator denominator candidate * (conj ((blindFirst 0).1 numerator) *
          conj ((blindFirst 0).2.1 denominator)) = if numerator = 0 then
            oddPair denominator * (if candidate = 0 then 1 else 0) else 0 := by
      by_cases zero : numerator = 0
      · simp [blindFirst, quotientLabels, quotient_at_zero, zero, conj_oddPair]
      · simp [blindFirst, zero]
    simp only [pullAnswer, reads]
    rw [sum_eq_single 0 (fun _ _ other => by simp [other]) (by simp)]
    simpa using sum_oddPair_mul (if candidate = 0 then 1 else 0)

lemma size_oddPair : size oddPair ^ 2 = 2 := by
  have h := star_dotProduct_self oddPair
  rw [dotProduct, sum_congr rfl fun denominator _ => by
    rw [Pi.star_apply, RCLike.star_def, conj_oddPair], sum_oddPair_sq] at h
  exact_mod_cast h.symm

lemma conj_offZero (place : ZMod 97) : conj (offZero place) = offZero place := by
  unfold offZero
  split_ifs <;> simp

lemma size_offZero : size offZero ^ 2 = 96 := by
  have h := star_dotProduct_self offZero
  rw [dotProduct, sum_congr rfl fun place _ => by
    rw [Pi.star_apply, RCLike.star_def, conj_offZero], sum_offZero_sq] at h
  exact_mod_cast h.symm

lemma size_single_sq (place : ZMod 97) (value : ℂ) :
    size (Pi.single place value : ZMod 97 → ℂ) ^ 2 = ‖value‖ ^ 2 := by
  rw [size_sq, sum_eq_single place (fun other _ differ => by
    rw [Pi.single_eq_of_ne differ, norm_zero, zero_pow two_ne_zero]) (by simp), Pi.single_eq_same]

end First

end Transformer.TwoBases.SelfFound
