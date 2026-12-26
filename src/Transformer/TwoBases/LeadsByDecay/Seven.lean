module

public import Transformer.TwoBases.LeadsByDecay.SevenWaves

/-!
# Modulo 7 the least layers are known

Source: `experiments/capri_milli_mixed/README.md`, § *Weight decay and the hidden pairs*. With `7` for `97` and
every pair seen the least weight decay of a layer that leads by `1` can be computed.

* `isLeast_decay_seven`: **`9 · 28 ^ (1/3) = 27.33` over all layers with complex weights**, of any width. The
  clock with all three waves, one unit for each, has it.
* `isLeast_real_clock_decay_seven`: **`18 · 21 ^ (1/3) = 49.66` over the clocks with real weights** that lead at
  some pair. The clock with all three waves, three units for each, has it.

**What it does not say.** Of layers with real weights that are not clocks: `SevenWrong` has one of less weight
decay that leads at every pair but one. With every pair seen the search of `experiments/capri_milli_convergence`
finds none, which is not a proof. Of other orders it says nothing.
-/

@[expose] public section

namespace Transformer.TwoBases.LeadsByDecay

open Finset
open scoped ComplexConjugate
open Transformer.TwoBases.SelfFound
open Transformer.TwoBases.TablePrice

/-- **What every layer pays that leads by `1` at every pair modulo 7.** -/
theorem decay_ge_seven {layer : Layer (ZMod 7)} (leads : layer.Leads univ) :
    63 * (2 / 7 : ℝ) ^ (2 / 3 : ℝ) ≤ layer.decay := by
  refine le_trans ?_ (sum_volumes_le_decay layer)
  have pair (character : AddChar (ZMod 7) ℂ) :
      |7 / 2 * ((volumeOf layer character).re + (volumeOf layer (-character)).re)| ^ (2 / 3 : ℝ) ≤
        (7 / 2 : ℝ) ^ (2 / 3 : ℝ) * (‖volumeOf layer character‖ ^ (2 / 3 : ℝ) +
          ‖volumeOf layer (-character)‖ ^ (2 / 3 : ℝ)) := by
    rw [abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 7 / 2), Real.mul_rpow (by norm_num) (abs_nonneg _)]
    gcongr
    refine (Real.rpow_le_rpow (abs_nonneg _) ((abs_add_le _ _).trans (add_le_add
      (Complex.abs_re_le_norm _) (Complex.abs_re_le_norm _))) (by norm_num)).trans ?_
    exact Real.rpow_add_le_add_rpow (norm_nonneg _) (norm_nonneg _) (by norm_num) (by norm_num)
  have total := three_le_sum_pairs leads
  rw [ZMod.card, sum_sevenWave fun character => ‖volumeOf layer character‖ ^ (2 / 3 : ℝ)]
  have zero : 0 ≤ ‖volumeOf layer 0‖ ^ (2 / 3 : ℝ) := by positivity
  have inverse : (2 / 7 : ℝ) ^ (2 / 3 : ℝ) * (7 / 2 : ℝ) ^ (2 / 3 : ℝ) = 1 := by
    rw [← Real.mul_rpow (by norm_num) (by norm_num)]
    norm_num
  have sum := mul_le_mul_of_nonneg_left (total.trans (add_le_add (add_le_add (pair (sevenWave 1))
    (pair (sevenWave 2))) (pair (sevenWave 3)))) (show (0 : ℝ) ≤ (2 / 7) ^ (2 / 3 : ℝ) by positivity)
  rw [← mul_add, ← mul_add, ← mul_assoc, inverse, one_mul] at sum
  push_cast
  linarith

/-- **What every clock with real weights pays that leads by `1` at some pair modulo 7.** -/
theorem real_clock_decay_ge_seven {layer : Layer (ZMod 7)} (clock : layer.IsClock) (real : layer.IsReal)
    {seen : Finset (ZMod 7 × ZMod 7)} (nonempty : seen.Nonempty) (leads : layer.Leads seen) :
    126 * ((3 : ℝ) ^ (1 / 3 : ℝ) * (1 / 7 : ℝ) ^ (2 / 3 : ℝ)) ≤ layer.decay := by
  have odd : Odd (Fintype.card (ZMod 7)) := by rw [ZMod.card]; decide
  refine le_trans ?_ (sum_volumes_real_le_decay odd clock real)
  have opposite (character : AddChar (ZMod 7) ℂ) :
      volumeOf layer (-character) = conj (volumeOf layer character) := by
    rw [volumeOf, volumeOf, map_sum]
    refine sum_congr rfl fun unit _ => ?_
    simp only [unitVolume, map_mul, map_inv₀, map_natCast,
      ← transform_neg_of_real (fun x => (real unit x).1), ← transform_neg_of_real (fun x => (real unit x).2.1),
      ← transform_neg_of_real (fun x => (real unit x).2.2)]
  have pair (character : AddChar (ZMod 7) ℂ) :
      |7 / 2 * ((volumeOf layer character).re + (volumeOf layer (-character)).re)| ^ (2 / 3 : ℝ) ≤
        (7 : ℝ) ^ (2 / 3 : ℝ) * ‖volumeOf layer character‖ ^ (2 / 3 : ℝ) := by
    rw [opposite, Complex.conj_re, ← two_mul, ← mul_assoc, show (7 / 2 * 2 : ℝ) = 7 by norm_num, abs_mul,
      abs_of_pos (by norm_num : (0 : ℝ) < 7), Real.mul_rpow (by norm_num) (abs_nonneg _)]
    gcongr
    exact Complex.abs_re_le_norm _
  have total := three_le_sum_pairs (clock.leads_univ nonempty leads)
  have inverse : (1 / 7 : ℝ) ^ (2 / 3 : ℝ) * (7 : ℝ) ^ (2 / 3 : ℝ) = 1 := by
    rw [← Real.mul_rpow (by norm_num) (by norm_num)]
    norm_num
  have sum := mul_le_mul_of_nonneg_left (total.trans (add_le_add (add_le_add (pair (sevenWave 1))
    (pair (sevenWave 2))) (pair (sevenWave 3)))) (show (0 : ℝ) ≤ (1 / 7) ^ (2 / 3 : ℝ) by positivity)
  rw [← mul_add, ← mul_add, ← mul_assoc, inverse, one_mul] at sum
  have waves : ∑ character : AddChar (ZMod 7) ℂ with character ≠ 0,
      ‖volumeOf layer character‖ ^ (2 / 3 : ℝ) = 2 * (‖volumeOf layer (sevenWave 1)‖ ^ (2 / 3 : ℝ) +
        ‖volumeOf layer (sevenWave 2)‖ ^ (2 / 3 : ℝ) + ‖volumeOf layer (sevenWave 3)‖ ^ (2 / 3 : ℝ)) := by
    have nonzero {frequency : ZMod 7} (other : frequency ≠ 0) : sevenWave frequency ≠ 0 :=
      sevenWave_zero ▸ sevenWave_injective.ne other
    rw [sum_filter, sum_sevenWave]
    simp only [ne_eq, not_true_eq_false, ite_false, neg_eq_zero, nonzero (show (1 : ZMod 7) ≠ 0 by decide),
      nonzero (show (2 : ZMod 7) ≠ 0 by decide), nonzero (show (3 : ZMod 7) ≠ 0 by decide),
      not_false_eq_true, ite_true, opposite, RCLike.norm_conj, zero_add]
    ring
  rw [waves, ZMod.card]
  push_cast
  linarith [mul_le_mul_of_nonneg_left sum (show (0 : ℝ) ≤ 3 ^ (1 / 3 : ℝ) by positivity)]

/-- The three waves lead by `7 / 2`. -/
lemma gap_seven : ∀ distance : ZMod 7, distance ≠ 0 →
    (7 / 2 : ℝ) ≤ ∑ i : Fin 3, (1 - (sevenWave (![1, 2, 3] i) distance).re) := by
  have sum := isSevenWeights.sum
  simp only [Fin.sum_univ_three, Matrix.cons_val, re_sevenWave, one_mul]
  intro distance other
  have cases : distance = 1 ∨ distance = 2 ∨ distance = 3 ∨ distance = -1 ∨ distance = -2 ∨ distance = -3 := by
    revert distance
    decide
  rcases cases with rfl | rfl | rfl | rfl | rfl | rfl <;>
    simp only [mul_neg, turn_neg, mul_one, show (2 : ZMod 7) * 2 = -3 by decide,
      show (3 : ZMod 7) * 2 = -1 by decide, show (2 : ZMod 7) * 3 = -1 by decide,
      show (3 : ZMod 7) * 3 = 2 by decide] <;>
    linarith

/-- The two ways to write the first number. -/
lemma seven_number : 63 * (2 / 7 : ℝ) ^ (2 / 3 : ℝ) = 9 * (28 : ℝ) ^ (1 / 3 : ℝ) := by
  refine (pow_left_inj₀ (by positivity) (by positivity) three_ne_zero).mp ?_
  rw [mul_pow, mul_pow, rpow_two_thirds_cube (by norm_num), rpow_third_cube (by norm_num)]
  norm_num

/-- The two ways to write the second number. -/
lemma seven_real_number :
    126 * ((3 : ℝ) ^ (1 / 3 : ℝ) * (1 / 7 : ℝ) ^ (2 / 3 : ℝ)) = 18 * (21 : ℝ) ^ (1 / 3 : ℝ) := by
  refine (pow_left_inj₀ (by positivity) (by positivity) three_ne_zero).mp ?_
  rw [mul_pow, mul_pow, mul_pow, rpow_two_thirds_cube (by norm_num), rpow_third_cube (by norm_num),
    rpow_third_cube (by norm_num)]
  norm_num

/-- **Modulo 7, with every pair seen, the least weight decay of a layer that leads by `1` is
`9 · 28 ^ (1/3) = 27.33`.** The weights are complex, the width is any, and a clock attains it. -/
theorem isLeast_decay_seven : IsLeast (Layer.decay '' {layer : Layer (ZMod 7) | layer.Leads univ})
    (9 * (28 : ℝ) ^ (1 / 3 : ℝ)) := by
  rw [← seven_number]
  obtain ⟨clock, leads, -, decay⟩ := exists_clock_of_waves (by norm_num) gap_seven
  refine ⟨⟨clock, leads, decay.trans ?_⟩, ?_⟩
  · refine (pow_left_inj₀ (by positivity) (by positivity) three_ne_zero).mp ?_
    have square : √(7 : ℝ) ^ 2 = 7 := Real.sq_sqrt (by norm_num)
    rw [mul_pow, mul_pow, mul_pow, rpow_two_thirds_cube (by positivity), rpow_two_thirds_cube (by norm_num),
      Fintype.card_fin, ZMod.card, div_pow, ← pow_mul, pow_mul' _ 3 2]
    push_cast
    rw [square]
    norm_num
  · rintro _ ⟨layer, leads, rfl⟩
    exact decay_ge_seven leads

/-- **Modulo 7 the least weight decay of a clock with real weights that leads by `1` is
`18 · 21 ^ (1/3) = 49.66`**, whatever pairs it has seen, if any. It is not said that no other layer with real
weights has less. -/
theorem isLeast_real_clock_decay_seven {seen : Finset (ZMod 7 × ZMod 7)} (nonempty : seen.Nonempty) :
    IsLeast (Layer.decay '' {layer : Layer (ZMod 7) | layer.Leads seen ∧ layer.IsClock ∧ layer.IsReal})
      (18 * (21 : ℝ) ^ (1 / 3 : ℝ)) := by
  rw [← seven_real_number]
  obtain ⟨clock, leads, is_clock, real, decay⟩ := exists_real_clock_of_waves (by rw [ZMod.card]; decide)
    (fun i => sevenWave_zero ▸ sevenWave_injective.ne (by fin_cases i <;> decide)) (by norm_num) gap_seven
  refine ⟨⟨clock, ⟨fun pair _ => leads pair (mem_univ pair), is_clock, real⟩, decay.trans ?_⟩, ?_⟩
  · refine (pow_left_inj₀ (by positivity) (by positivity) three_ne_zero).mp ?_
    have square : √(7 / 2 : ℝ) ^ 2 = 7 / 2 := Real.sq_sqrt (by norm_num)
    rw [mul_pow, mul_pow, mul_pow, mul_pow, mul_pow, rpow_two_thirds_cube (by positivity),
      rpow_two_thirds_cube (by norm_num), rpow_third_cube (by norm_num), Fintype.card_fin, ZMod.card, div_pow,
      mul_pow, ← pow_mul, pow_mul' _ 3 2]
    push_cast
    rw [square]
    norm_num
  · rintro _ ⟨layer, ⟨leads, is_clock, real⟩, rfl⟩
    exact real_clock_decay_ge_seven is_clock real nonempty leads

example := isLeast_real_clock_decay_seven (singleton_nonempty ((0, 0) : ZMod 7 × ZMod 7))

end Transformer.TwoBases.LeadsByDecay
