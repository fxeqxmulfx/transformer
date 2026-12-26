module

public import Transformer.TwoBases.SelfFound.EndsServedSampleReaches

/-!
# Networks with one unit in each layer, whose excess can be computed

Source: the question what the waves of an end say of the characters in its first layer
(`EndsServed`). The theorems on the excess of a first layer ask for an example where the excess is
above `0`, and for one with real weights.

* `loneUnit`: a network with one unit in each layer. That of the second takes the writes of the
  first alike for all of the waves. Its excess is `excess_loneUnit`.
* `sampleMixture_layer`: with the unit of `EndsServedSampleMixture` the excess is above `0`, and
  `characters_of_small_excess` leaves more than `88 / 100` of its denominators to one class.
* `sampleReal_layer`: with the real unit of `EndsServedSampleReal` the `realExcess` is `0`.

These networks serve four waves with one unit. Nothing is said of their loss or of a training that
leads to them.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97 fintypeCharacter

variable {waves : Finset (ZMod 97)ˣ} (numerator : ZMod 97 → ℂ) (denominator : (ZMod 97)ˣ → ℂ)

/-- A network with one unit in each layer, which are joined by the first channel. The unit of the
second layer has all of the waves alike. -/
noncomputable def loneUnit (waves : Finset (ZMod 97)ˣ) (numerator : ZMod 97 → ℂ)
    (denominator : (ZMod 97)ˣ → ℂ) : AllWeights Unit Unit := WithLp.toLp 2 fun
  | .inl (_, .inl a) => numerator a
  | .inl (_, .inr (.inl b)) => denominator b
  | .inl (_, .inr (.inr channel)) => if channel = 0 then 1 else 0
  | .inr (_, .inl channel) => if channel = 0 then 1 else 0
  | .inr (_, .inr (.inl c)) => ∑ r ∈ waves, waveAt r c
  | .inr (_, .inr (.inr q)) => 97⁻¹ * ∑ r ∈ waves, conj (waveAt r q)

local notation "network" => loneUnit waves numerator denominator

lemma numerators_loneUnit : numerators network () = numerator := rfl

lemma denominators_loneUnit : denominators network () = denominator := rfl

lemma takes_loneUnit (r : waves) : takes waves network () r = 1 := by
  have orthogonal (s : (ZMod 97)ˣ) :
      ∑ c, conj (waveAt r c) * waveAt s c = if (r : (ZMod 97)ˣ) = s then 97 else 0 := by
    rw [sum_conj_mul_character, ZMod.card]
    simp only [waveAt_injective.eq_iff, Nat.cast_ofNat]
  have summand : ∑ c, (∑ s ∈ waves, waveAt s c) * conj (waveAt r c) = 97 := by
    simp only [sum_mul]
    rw [sum_comm, sum_congr rfl fun s _ => (sum_congr rfl fun c _ => mul_comm _ _).trans
      (orthogonal s), sum_ite_eq, ite_eq_left r.2]
  have out : ∑ q, 97⁻¹ * (∑ s ∈ waves, conj (waveAt s q)) * waveAt r q = 1 := by
    have h := congrArg conj summand
    simp only [map_sum, map_mul, Complex.conj_conj, map_ofNat] at h
    rw [sum_congr rfl fun q _ => mul_assoc _ _ _, ← mul_sum, h]
    norm_num
  have had : pull (waveAt r) (summands network ()) (outs network ()) = 1 := by
    rw [pull, show ∑ c, summands network () c * conj (waveAt r c) = 97 from summand,
      show ∑ q, outs network () q * waveAt r q = 1 from out]
    norm_num
  simp only [takes, waveRead, Fintype.sum_unique, show (default : Unit) = () from rfl, had]
  simp [reads, writes, loneUnit]

lemma pathSize_loneUnit : pathSize waves network () =
    size numerator * size denominator * √waves.card := by
  rw [pathSize, numerators_loneUnit, denominators_loneUnit]
  simp [size, takes_loneUnit]

/-- What the scores have of a wave is the root of the service. -/
lemma delivered_loneUnit : delivered waves network = √97 * (size numerator * size denominator) *
    ∑ r ∈ waves, √(service (waveAt r) numerator denominator) := by
  rw [delivered_eq, mul_sum, ← sum_coe_sort waves]
  refine sum_congr rfl fun r _ => ?_
  have product := mul_nonneg (zero_le_size numerator) (zero_le_size denominator)
  rw [Fintype.sum_unique, show (default : Unit) = () from rfl, takes_loneUnit, one_mul,
    numerators_loneUnit, denominators_loneUnit, ← Real.sqrt_sq (norm_nonneg (wavePairing _ _ _)),
    norm_wavePairing_sq, Real.sqrt_mul (by positivity), Real.sqrt_mul (by norm_num),
    Real.sqrt_sq product]

lemma delivered_loneUnit_div (nonempty : waves.Nonempty) :
    delivered waves network / √(97 * waves.card) = pathSize waves network () *
      ((∑ r ∈ waves, √(service (waveAt r) numerator denominator)) / waves.card) := by
  have card_pos : (0 : ℝ) < waves.card := Nat.cast_pos.mpr (card_pos.mpr nonempty)
  have root := Real.mul_self_sqrt card_pos.le
  have root_pos := Real.sqrt_pos.mpr card_pos
  rw [delivered_loneUnit, pathSize_loneUnit, Real.sqrt_mul (by norm_num)]
  nth_rewrite 3 [← root]
  field_simp

/-- **The excess of one unit**: what the roots of its services lack in the mean. -/
lemma excess_loneUnit (nonempty : waves.Nonempty) : excess waves network =
    pathSize waves network () *
      (1 - (∑ r ∈ waves, √(service (waveAt r) numerator denominator)) / waves.card) := by
  rw [excess, delivered_loneUnit_div numerator denominator nonempty, Fintype.sum_unique,
    show (default : Unit) = () from rfl]
  ring

/-- **An excess above `0`, a blur above `0`, and a class with more than `88 / 100`** of the
denominators of the unit, by `characters_of_small_excess`. -/
theorem sampleMixture_layer : ∃ weights : AllWeights Unit Unit,
    0 < excess sampleWaves weights ∧
      0 < pathSize sampleWaves weights () ∧ 0 < blur sampleWaves ∧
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
  have living : 0 < pathSize sampleWaves weights () := by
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
  have positive : 0 < excess sampleWaves weights := by
    refine lt_of_lt_of_le (mul_pos living (sub_pos.mpr ?_)) ((sum_lack_le_excess
      weights sampleWaves_nonempty).trans_eq' (Fintype.sum_unique _))
    exact (Real.sqrt_lt' one_pos).mpr (mean.trans_lt (by norm_num))
  obtain ⟨best_class, share⟩ := characters_of_small_excess weights
    sampleWaves_nonempty living
  refine ⟨weights, positive, living, by rw [blur_sampleWaves]; norm_num, best_class,
    lt_of_lt_of_le ?_ share⟩
  rw [value, blur_sampleWaves, mul_left_comm, mul_div_mul_left _ _ living.ne',
    show (1 - 1 / 2 : ℝ) = 1 / 2 by norm_num]
  linarith

/-- **A real layer without `realExcess`.** All weights are real, the unit holds nothing of the
characters that are their own conjugates at the ratios, and it has a path size. So
`real_pairs_of_layer` says that one class and that of the conjugates have all of it. -/
theorem sampleReal_layer : ∃ weights : AllWeights Unit Unit,
    (∀ place, conj (weights place) = weights place) ∧
      realExcess sampleWaves weights = 0 ∧
        0 < pathSize sampleWaves weights () ∧
          ownHolding sampleWaves (numerators weights ()) (denominators weights ()) = 0 := by
  obtain ⟨character, odd, differs⟩ := exists_odd_character
  obtain ⟨told, -, most⟩ := sampleReal_reaches odd differs
  have none := ownHolding_eq_zero (numerator := sampleNumerators character) told
  refine ⟨loneUnit sampleWaves (sampleNumerators character) (sampleReal character), ?_, ?_, ?_,
    none⟩
  · rintro (⟨_, a | b | channel⟩ | ⟨_, channel | c | q⟩)
    · exact sampleNumerators_real odd a
    · exact sampleReal_real b
    · simp [loneUnit, apply_ite]
    · simp [loneUnit, apply_ite]
    · change conj (∑ r ∈ sampleWaves, waveAt r c) = _
      rw [map_sum, conj_sum_sampleWaves]
      rfl
    · change conj (97⁻¹ * ∑ r ∈ sampleWaves, conj (waveAt r q)) = _
      rw [conj_sum_sampleWaves, map_mul, map_sum, map_inv₀, map_ofNat]
      rfl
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
