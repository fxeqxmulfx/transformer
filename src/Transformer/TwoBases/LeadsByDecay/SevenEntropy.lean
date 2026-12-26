module

public import Transformer.TwoBases.LeadsByDecay.Hidden
public import Transformer.TwoBases.LeadsByDecay.SevenWrong

/-!
# The same for the cross-entropy with a penalty on the weights

Source: `experiments/capri_milli_mixed/README.md`, § *Weight decay and the hidden pairs*. The runs lower the
cross-entropy at the seen pairs, and their weights decay. `penalized` is the sum of the cross-entropies at the seen
pairs and a coefficient times the squares of all weights. As the coefficient goes to zero, a layer of least
value has large leads, and what counts is the weight decay for a given lead.

`clocks_beaten_by_wrong_layer`: **modulo 7 with one pair hidden, for every positive coefficient up to `exp (-3000000)`,
some layer with real weights has a smaller value than every clock with real weights, and it is wrong at this pair.**
The layer is that of `SevenWrong`, made louder.

**What it does not say.** Anything of a coefficient in use: `exp (-3000000)` is the bound of a crude proof, and no
computation could work with it. The search of `experiments/capri_milli_convergence/leads_by_decay` finds the same at
coefficients from `1 / 100` to `1 / 1000000` of the mean over the pairs, which is no proof. The layer is compared with
clocks only: that it has the least value of all is not said, nor that training ends there.
-/

@[expose] public section

namespace Transformer.TwoBases.LeadsByDecay

open Finset
open Transformer.DirichletClocks
open Transformer.TwoBases.SelfFound
open Transformer.TwoBases.TablePrice

/-- **What a run is asked to lower**: the cross-entropies at the seen pairs and a penalty on the weights. -/
noncomputable def penalized (coefficient : ℝ) (seen : Finset (ZMod 7 × ZMod 7)) (layer : Layer (ZMod 7)) : ℝ :=
  ∑ pair ∈ seen, crossEntropy (fun q => (layer.scores pair.1 pair.2 q).re) (pair.1 + pair.2) +
    coefficient * layer.decay

/-- A lead leaves a part of the cross-entropy. -/
lemma half_exp_le_crossEntropy {ι : Type*} [Fintype ι] {scores : ι → ℝ} {answer other : ι}
    (wrong : other ≠ answer) {lead : ℝ} (nonneg : 0 ≤ lead) (le : scores answer ≤ scores other + lead) :
    Real.exp (-lead) / 2 ≤ crossEntropy scores answer := by
  classical
  have two : Real.exp (scores answer) * (1 + Real.exp (-lead)) ≤ ∑ q, Real.exp (scores q) := by
    calc _ = Real.exp (scores answer) + Real.exp (scores answer + -lead) := by rw [Real.exp_add]; ring
      _ ≤ Real.exp (scores answer) + Real.exp (scores other) := by gcongr; linarith
      _ ≤ _ := by
        rw [← sum_pair (f := fun q => Real.exp (scores q)) wrong.symm]
        exact sum_le_sum_of_subset_of_nonneg (subset_univ _) fun q _ _ => (Real.exp_pos _).le
  have small : Real.exp (-lead) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
  have positive := Real.exp_pos (-lead)
  have bound : Real.exp (-lead) / 2 ≤ Real.log (1 + Real.exp (-lead)) := by
    refine le_trans ?_ (Real.le_log_one_add_of_nonneg positive.le)
    rw [div_le_div_iff₀ two_pos (by linarith)]
    nlinarith
  have logs := Real.log_le_log (by positivity) two
  rw [Real.log_mul (Real.exp_pos _).ne' (by positivity), Real.log_exp] at logs
  rw [crossEntropy]
  linarith

/-- A lead over every other candidate bounds the cross-entropy. -/
lemma crossEntropy_le_of_lead {scores : ZMod 7 → ℝ} {answer : ZMod 7} {lead : ℝ}
    (leads : ∀ other, other ≠ answer → scores other + lead ≤ scores answer) :
    crossEntropy scores answer ≤ 6 * Real.exp (-lead) := by
  have total : ∑ q, Real.exp (scores q) ≤ Real.exp (scores answer) * (1 + 6 * Real.exp (-lead)) := by
    rw [← add_sum_erase _ _ (mem_univ answer), mul_add, mul_one]
    refine add_le_add_right ((sum_le_card_nsmul _ _ (Real.exp (scores answer + -lead)) fun other member =>
      Real.exp_le_exp.mpr (by linarith [leads other (ne_of_mem_erase member)])).trans_eq ?_) _
    rw [card_erase_of_mem (mem_univ _), card_univ, ZMod.card, Real.exp_add]
    norm_num
    ring
  have logs := Real.log_le_log (sum_exp_pos scores answer) total
  rw [Real.log_mul (Real.exp_pos _).ne' (by positivity), Real.log_exp] at logs
  have h := Real.log_le_sub_one_of_pos (show 0 < 1 + 6 * Real.exp (-lead) by positivity)
  rw [crossEntropy]
  linarith

/-- **What a clock with real weights pays for a lead.** Some wrong answer is not further behind than `lead`, the
same one at every pair, and the weight decay is what this lead costs. -/
lemma exists_lead_of_real_clock {clock : Layer (ZMod 7)} (real : clock.IsReal) (is_clock : clock.IsClock) :
    ∃ distance : ZMod 7, distance ≠ 0 ∧ ∃ lead : ℝ, 0 ≤ lead ∧
      (∀ x c, (clock.scores x c (x + c)).re ≤ (clock.scores x c (x + c + distance)).re + lead) ∧
      18 * (21 : ℝ) ^ (1 / 3 : ℝ) * lead ^ (2 / 3 : ℝ) ≤ clock.decay := by
  obtain ⟨function, value⟩ := is_clock
  obtain ⟨distance, member, largest⟩ := exists_max_image (univ.erase (0 : ZMod 7)) (fun d => (function d).re)
    ⟨1, by decide⟩
  have here (x c distance : ZMod 7) : x + c + distance - x - c = distance := by ring
  have at_answer (x c : ZMod 7) : x + c - x - c = 0 := by ring
  refine ⟨distance, ne_of_mem_erase member, max ((function 0).re - (function distance).re) 0, le_max_right _ _,
    fun x c => ?_, ?_⟩
  · rw [value, value, here, at_answer]
    linarith [le_max_left ((function 0).re - (function distance).re) 0]
  rcases le_or_gt ((function 0).re - (function distance).re) 0 with behind | ahead
  · rw [max_eq_right behind, Real.zero_rpow (by norm_num), mul_zero]
    exact decay_nonneg clock
  rw [max_eq_left ahead.le]
  set lead := (function 0).re - (function distance).re with lead_def
  have root_pos : 0 < lead ^ (1 / 3 : ℝ) := Real.rpow_pos_of_pos ahead _
  set factor := (lead ^ (1 / 3 : ℝ))⁻¹ with factor_def
  have cube : factor ^ 3 = lead⁻¹ := by rw [factor_def, inv_pow, rpow_third_cube ahead.le]
  have least := (isLeast_real_clock_decay_seven (univ_nonempty (α := ZMod 7 × ZMod 7))).2
    ⟨louder factor clock, ⟨fun pair _ answer wrong => ?_, ⟨fun d => ((factor ^ 3 : ℝ) : ℂ) * function d,
      fun x c q => by rw [scores_louder, value]⟩, isReal_louder real⟩, rfl⟩
  · have square : lead ^ (2 / 3 : ℝ) = (lead ^ (1 / 3 : ℝ)) ^ 2 := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul ahead.le]; norm_num
    rw [decay_louder (inv_pos.mpr root_pos).le, inv_pow, inv_mul_eq_div,
      le_div_iff₀ (pow_pos root_pos 2), ← square] at least
    exact least
  · have behind := largest (answer - pair.1 - pair.2) (mem_erase.mpr ⟨fun zero =>
      wrong (sub_sub_eq_zero.mp zero), mem_univ _⟩)
    rw [scores_louder, scores_louder, value, value, at_answer, Complex.re_ofReal_mul, Complex.re_ofReal_mul, cube]
    have one : lead⁻¹ * lead = 1 := inv_mul_cancel₀ ahead.ne'
    have scaled := mul_le_mul_of_nonneg_left (show (function (answer - pair.1 - pair.2)).re + lead ≤
      (function 0).re by linarith) (inv_pos.mpr ahead).le
    linarith

/-- The arithmetic of the comparison, at the coefficient `exp (-time)`. -/
lemma time_enough {time : ℝ} (late : 3000000 ≤ time) :
    288 + 49.545312 * time ^ (2 / 3 : ℝ) < 24 * Real.exp (3 / 1000 * time) ∧
      288 + 49.545312 * time ^ (2 / 3 : ℝ) < 18 * (21 : ℝ) ^ (1 / 3 : ℝ) * (997 / 1000 * time) ^ (2 / 3 : ℝ) := by
  have positive : 0 ≤ time := by linarith
  constructor
  · have power := Real.rpow_le_self_of_one_le (show 1 ≤ time by linarith) (show (2 / 3 : ℝ) ≤ 1 by norm_num)
    have grows := Real.quadratic_le_exp_of_nonneg (show 0 ≤ 3 / 1000 * time by linarith)
    nlinarith
  · have many : 20800 ≤ time ^ (2 / 3 : ℝ) := by
      refine le_of_pow_le_pow_left₀ three_ne_zero (by positivity) ?_
      rw [rpow_two_thirds_cube positive]
      nlinarith
    have rate : 49.56 ≤ 18 * (21 : ℝ) ^ (1 / 3 : ℝ) * (997 / 1000 : ℝ) ^ (2 / 3 : ℝ) := by
      refine le_of_pow_le_pow_left₀ three_ne_zero (by positivity) ?_
      rw [mul_pow, mul_pow, rpow_third_cube (by norm_num), rpow_two_thirds_cube (by norm_num)]
      norm_num
    rw [Real.mul_rpow (by norm_num) positive, ← mul_assoc]
    nlinarith [mul_le_mul_of_nonneg_right rate (show 0 ≤ time ^ (2 / 3 : ℝ) by positivity)]

/-- **No clock has the least cross-entropy with a very small penalty**, modulo 7 with one pair hidden, whichever it is,
and with real weights. For every positive coefficient up to `exp (-3000000)` some layer has a smaller value than all
clocks, and at the hidden pair every wrong answer beats the right one. This coefficient is far below any in use. That
the layer has the least value, or less than those that are right at the hidden pair, is not said. -/
theorem clocks_beaten_by_wrong_layer (hidden : ZMod 7 × ZMod 7) {coefficient : ℝ} (positive : 0 < coefficient)
    (small : coefficient ≤ Real.exp (-3000000)) : ∃ layer : Layer (ZMod 7), layer.IsReal ∧
      (∀ clock : Layer (ZMod 7), clock.IsReal → clock.IsClock →
        penalized coefficient {hidden}ᶜ layer < penalized coefficient {hidden}ᶜ clock) ∧
      ∀ answer, answer ≠ hidden.1 + hidden.2 →
        (layer.scores hidden.1 hidden.2 (hidden.1 + hidden.2)).re < (layer.scores hidden.1 hidden.2 answer).re := by
  obtain ⟨time, rfl⟩ : ∃ time, coefficient = Real.exp (-time) :=
    ⟨-Real.log coefficient, by rw [neg_neg, Real.exp_log positive]⟩
  have late : 3000000 ≤ time := by linarith [Real.exp_le_exp.mp small]
  have time_pos : 0 < time := by linarith
  have cube : (time ^ (1 / 3 : ℝ)) ^ 3 = time := rpow_third_cube time_pos.le
  set wrong_layer := movedTo sevenWrong hidden with wrong_layer_def
  have scaled (x c q : ZMod 7) : ((louder (time ^ (1 / 3 : ℝ)) wrong_layer).scores x c q).re =
      time * (wrong_layer.scores x c q).re := by rw [scores_louder, Complex.re_ofReal_mul, cube]
  refine ⟨louder (time ^ (1 / 3 : ℝ)) wrong_layer, isReal_louder (isReal_movedTo_sevenWrong hidden),
    fun clock real is_clock => ?_, fun answer wrong => ?_⟩
  · have count : #({hidden}ᶜ : Finset (ZMod 7 × ZMod 7)) = 48 := by
      rw [card_compl, card_singleton, Fintype.card_prod, ZMod.card]
    have above : penalized (Real.exp (-time)) {hidden}ᶜ (louder (time ^ (1 / 3 : ℝ)) wrong_layer) ≤
        Real.exp (-time) * (288 + 49.545312 * time ^ (2 / 3 : ℝ)) := by
      have entropies := sum_le_card_nsmul ({hidden}ᶜ : Finset (ZMod 7 × ZMod 7)) (fun pair => crossEntropy
        (fun q => ((louder (time ^ (1 / 3 : ℝ)) wrong_layer).scores pair.1 pair.2 q).re) (pair.1 + pair.2))
        (6 * Real.exp (-time)) fun pair seen => crossEntropy_le_of_lead fun other wrong => by
          rw [scaled, scaled]
          nlinarith [leads_movedTo_sevenWrong hidden pair seen other wrong]
      have square : (time ^ (1 / 3 : ℝ)) ^ 2 = time ^ (2 / 3 : ℝ) := by
        rw [← Real.rpow_natCast, ← Real.rpow_mul time_pos.le]; norm_num
      rw [count, nsmul_eq_mul] at entropies
      push_cast at entropies
      rw [penalized, decay_louder (by positivity), decay_movedTo, decay_sevenWrong, square]
      linarith
    obtain ⟨distance, other, lead, lead_nonneg, behind, costs⟩ := exists_lead_of_real_clock real is_clock
    have below : 24 * Real.exp (-lead) + Real.exp (-time) * (18 * (21 : ℝ) ^ (1 / 3 : ℝ) *
        lead ^ (2 / 3 : ℝ)) ≤ penalized (Real.exp (-time)) {hidden}ᶜ clock := by
      have entropies := card_nsmul_le_sum ({hidden}ᶜ : Finset (ZMod 7 × ZMod 7)) (fun pair => crossEntropy
        (fun q => (clock.scores pair.1 pair.2 q).re) (pair.1 + pair.2)) (Real.exp (-lead) / 2) fun pair _ =>
          half_exp_le_crossEntropy (other := pair.1 + pair.2 + distance) (by simpa using other) lead_nonneg
            (behind pair.1 pair.2)
      rw [count, nsmul_eq_mul] at entropies
      push_cast at entropies
      rw [penalized]
      linarith [mul_le_mul_of_nonneg_left costs (Real.exp_pos (-time)).le]
    refine above.trans_lt (lt_of_lt_of_le ?_ below)
    obtain ⟨quiet, loud⟩ := time_enough late
    have penalty_nonneg : 0 ≤ Real.exp (-time) * (18 * (21 : ℝ) ^ (1 / 3 : ℝ) * lead ^ (2 / 3 : ℝ)) := by positivity
    rcases le_total lead (997 / 1000 * time) with less | more
    · have grown : Real.exp (-time) * Real.exp (3 / 1000 * time) ≤ Real.exp (-lead) := by
        rw [← Real.exp_add]
        exact Real.exp_le_exp.mpr (by linarith)
      nlinarith [mul_lt_mul_of_pos_left quiet (Real.exp_pos (-time))]
    · have power : (997 / 1000 * time) ^ (2 / 3 : ℝ) ≤ lead ^ (2 / 3 : ℝ) :=
        Real.rpow_le_rpow (by positivity) more (by norm_num)
      have price : 18 * (21 : ℝ) ^ (1 / 3 : ℝ) * (997 / 1000 * time) ^ (2 / 3 : ℝ) ≤
          18 * (21 : ℝ) ^ (1 / 3 : ℝ) * lead ^ (2 / 3 : ℝ) := by gcongr
      linarith [mul_lt_mul_of_pos_left (loud.trans_le price) (Real.exp_pos (-time)), Real.exp_pos (-lead)]
  · rw [scaled, scaled]
    nlinarith [movedTo_sevenWrong_wrong hidden wrong]

example := clocks_beaten_by_wrong_layer (0, 0) (Real.exp_pos (-3000000)) le_rfl

end Transformer.TwoBases.LeadsByDecay
