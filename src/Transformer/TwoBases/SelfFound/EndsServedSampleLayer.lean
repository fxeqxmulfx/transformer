module

public import Transformer.TwoBases.SelfFound.EndsServedSampleReaches

/-!
# Layers with one unit, whose excess can be computed

Source: the question what the waves of an end say of the characters in its first layer
(`EndsServed`). The theorems on the excess of a first layer ask for an example where the excess is
above `0`, and for one with real weights.

* `loneUnit`: a first layer with one unit, and a reader for each wave that takes all of it. Its
  excess is `excess_loneUnit`.
* `sampleMixture_layer`: with the unit of `EndsServedSampleMixture` the excess is above `0`, and
  `characters_of_small_excess` leaves more than `88 / 100` of its denominators to one class.
* `sampleReal_layer`: with the real unit of `EndsServedSampleReal` the `realExcess` is `0`.

These layers serve four waves with one unit. They are no local minima of the loss, and no training
is claimed to lead to them.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97 fintypeCharacter

variable {waves : Finset (ZMod 97)ˣ} (numerator : ZMod 97 → ℂ) (denominator : (ZMod 97)ˣ → ℂ)

/-- A first layer with one unit, which writes `1` into the first channel, and a reader of this
channel for each wave. -/
def loneUnit (waves : Finset (ZMod 97)ˣ) (numerator : ZMod 97 → ℂ) (denominator : (ZMod 97)ˣ → ℂ) :
    AllWeights Unit waves := WithLp.toLp 2 fun
  | .inl (_, .inl a) => numerator a
  | .inl (_, .inr (.inl b)) => denominator b
  | .inl (_, .inr (.inr channel)) => if channel = 0 then 1 else 0
  | .inr (_, .inl channel) => if channel = 0 then 1 else 0
  | .inr (_, .inr _) => 0

local notation "network" => loneUnit waves numerator denominator
local notation "every" => Function.Embedding.refl waves

lemma numerators_loneUnit : numerators network () = numerator := rfl

lemma denominators_loneUnit : denominators network () = denominator := rfl

lemma takes_loneUnit (r : waves) : takes every network () r = 1 := by
  simp [takes, reads, writes, loneUnit]

lemma pathSize_loneUnit : pathSize every network () =
    size numerator * size denominator * √waves.card := by
  rw [pathSize, numerators_loneUnit, denominators_loneUnit]
  simp [size, takes_loneUnit]

/-- What the readers get is the root of the service at their waves. -/
lemma delivered_loneUnit : delivered every network = √97 * (size numerator * size denominator) *
    ∑ r ∈ waves, √(service (waveAt r) numerator denominator) := by
  rw [delivered_eq, mul_sum, ← sum_coe_sort waves]
  refine sum_congr rfl fun r _ => ?_
  have product := mul_nonneg (zero_le_size numerator) (zero_le_size denominator)
  rw [Fintype.sum_unique, show (default : Unit) = () from rfl, takes_loneUnit, one_mul,
    numerators_loneUnit, denominators_loneUnit, ← Real.sqrt_sq (norm_nonneg (wavePairing _ _ _)),
    norm_wavePairing_sq, Real.sqrt_mul (by positivity), Real.sqrt_mul (by norm_num),
    Real.sqrt_sq product]

lemma delivered_loneUnit_div (nonempty : waves.Nonempty) :
    delivered every network / √(97 * waves.card) = pathSize every network () *
      ((∑ r ∈ waves, √(service (waveAt r) numerator denominator)) / waves.card) := by
  have card_pos : (0 : ℝ) < waves.card := Nat.cast_pos.mpr (card_pos.mpr nonempty)
  have root := Real.mul_self_sqrt card_pos.le
  have root_pos := Real.sqrt_pos.mpr card_pos
  rw [delivered_loneUnit, pathSize_loneUnit, Real.sqrt_mul (by norm_num)]
  nth_rewrite 3 [← root]
  field_simp

/-- **The excess of one unit**: what the roots of its services lack in the mean. -/
lemma excess_loneUnit (nonempty : waves.Nonempty) : excess every network =
    pathSize every network () *
      (1 - (∑ r ∈ waves, √(service (waveAt r) numerator denominator)) / waves.card) := by
  rw [excess, delivered_loneUnit_div numerator denominator nonempty, Fintype.sum_unique,
    show (default : Unit) = () from rfl]
  ring

/-- **An excess above `0`, a blur above `0`, and a class with more than `88 / 100`** of the
denominators of the unit, by `characters_of_small_excess`. -/
theorem sampleMixture_layer : ∃ weights : AllWeights Unit sampleWaves,
    0 < excess (Function.Embedding.refl _) weights ∧
      0 < pathSize (Function.Embedding.refl _) weights () ∧ 0 < blur sampleWaves ∧
        ∃ character, 88 / 100 < characterShare (denominators weights ())
          (agreeing sampleWaves character) := by
  obtain ⟨character, even, differs⟩ := exists_even_character
  have mean := sampleMixture_service even differs
  have nontrivial : character ≠ 1 := fun one => differs (by
    rw [one, MulChar.one_apply_coe, one_pow])
  set best : ZMod 97 → ℂ := ⇑(partner (waveAt six) (sampleMixture character)) with hbest
  set weights := loneUnit sampleWaves best (sampleMixture character) with hweights
  have size_pos : 0 < size (sampleMixture character) := by
    refine (zero_le_size _).lt_of_ne' fun zero => ?_
    have h := size_sampleMixture nontrivial
    rw [zero] at h
    norm_num at h
  have best_size : size best = size (sampleMixture character) := by
    rw [hbest, ← norm_partner (waveAt_ne six) (sampleMixture character), EuclideanSpace.norm_eq,
      size]
  have living : 0 < pathSize (Function.Embedding.refl _) weights () := by
    rw [pathSize_loneUnit, best_size, card_sampleWaves]
    positivity
  have value := excess_loneUnit best (sampleMixture character) sampleWaves_nonempty
  have roots : 10051 / 10201 ≤
      (∑ r ∈ sampleWaves, √(service (waveAt r) best (sampleMixture character))) /
        sampleWaves.card := by
    rw [← mean, meanService]
    refine div_le_div_of_nonneg_right (sum_le_sum fun r _ => ?_) (Nat.cast_nonneg _)
    exact Real.le_sqrt_of_sq_le (pow_le_of_le_one (service_nonneg _ _ _)
      (service_le_one (waveAt_ne r) _ _) two_ne_zero)
  have positive : 0 < excess (Function.Embedding.refl _) weights := by
    refine lt_of_lt_of_le (mul_pos living (sub_pos.mpr ?_)) ((sum_lack_le_excess
      (Function.Embedding.refl _) weights sampleWaves_nonempty).trans_eq' (Fintype.sum_unique _))
    exact (Real.sqrt_lt' one_pos).mpr (mean.trans_lt (by norm_num))
  obtain ⟨best_class, share⟩ := characters_of_small_excess (Function.Embedding.refl _) weights
    sampleWaves_nonempty living
  refine ⟨weights, positive, living, by rw [blur_sampleWaves]; norm_num, best_class,
    lt_of_lt_of_le ?_ share⟩
  rw [value, blur_sampleWaves, mul_left_comm, mul_div_mul_left _ _ living.ne',
    show (1 - 1 / 2 : ℝ) = 1 / 2 by norm_num]
  linarith

/-- **A real layer without `realExcess`.** All weights are real, the unit holds nothing of the
characters that are their own conjugates at the ratios, and it has a path size. So
`real_pairs_of_layer` says that one class and that of the conjugates have all of it. -/
theorem sampleReal_layer : ∃ weights : AllWeights Unit sampleWaves,
    (∀ place, conj (weights place) = weights place) ∧
      realExcess (Function.Embedding.refl _) weights = 0 ∧
        0 < pathSize (Function.Embedding.refl _) weights () ∧
          ownHolding sampleWaves (numerators weights ()) (denominators weights ()) = 0 := by
  obtain ⟨character, odd, differs⟩ := exists_odd_character
  obtain ⟨told, -, most⟩ := sampleReal_reaches odd differs
  have none := ownHolding_eq_zero (numerator := sampleNumerators character) told
  refine ⟨loneUnit sampleWaves (sampleNumerators character) (sampleReal character), ?_, ?_, ?_,
    none⟩
  · rintro (⟨_, a | b | channel⟩ | ⟨_, channel | c | q⟩)
    · exact sampleNumerators_real odd a
    · exact sampleReal_real b
    all_goals simp [loneUnit, apply_ite]
  · rw [realExcess, delivered_loneUnit_div _ _ sampleWaves_nonempty, Fintype.sum_unique,
      show (default : Unit) = () from rfl, numerators_loneUnit, denominators_loneUnit,
      mostService_eq (none.trans_le (by norm_num)), most,
      sum_congr rfl fun r member => by rw [sampleReal_service odd differs member], sum_const,
      nsmul_eq_mul, mul_div_cancel_left₀ _ (by rw [card_sampleWaves]; norm_num), sub_self]
  · have squared := size_sampleReal (square_ne_one differs)
    have turned : size (sampleNumerators character) = size (sampleReal character) := by
      have same : size (fun b => Complex.I * sampleReal character b) =
          size (sampleReal character) := by simp only [size, norm_mul, Complex.norm_I, one_mul]
      rw [← same, ← norm_partner (waveAt_ne 1), EuclideanSpace.norm_eq, size]
      rfl
    rw [pathSize_loneUnit, turned, ← sq, squared, card_sampleWaves]
    positivity

end Transformer.TwoBases.SelfFound
