module

public import Transformer.TwoBases.TableAtRest.AnswerGain
public import Transformer.TwoBases.TableAtRest.RaceWinner

/-!
# At which weight decay anything stands in the race

Source: `experiments/capri_milli_convergence/task.md`, *What is known*, 2 and 3, on the model of
`Race.lean` with the cross-entropy of 97 candidates whose wrong ones all have one score. A block has
the lead `1` at the weight decay `C`, so its gain is `C ^ (-3/2)`. The least share does not depend on
the coefficient `decay`, but whether there is anything to win does.

* `leadLoss`, `leadPull`: the loss `log (1 + 96 exp (-lead))` and how fast it falls.
* `none_lowest`: if `decay · C` is at least `2.92` for both blocks, no lengths have a lower loss plus
  decay than no weights. Then the hypothesis `low` of `IsRace.clock_takes_over` and
  `IsRace.table_stays` holds for no start.
* `exists_lower`: if it is at most `2.8`, the block alone is lower at some length.

That both blocks die from every start if it is at least `10` for both is `RaceDies.lean`.
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Set Filter Topology

/-- The cross-entropy of an answer that leads all 96 other candidates by `lead`. -/
noncomputable def leadLoss (lead : ℝ) : ℝ := Real.log (1 + 96 * Real.exp (-lead))

/-- How fast that loss falls with the lead: the part that softmax gives the wrong candidates. -/
noncomputable def leadPull (lead : ℝ) : ℝ := 96 * Real.exp (-lead) / (1 + 96 * Real.exp (-lead))

lemma leadPull_pos (lead : ℝ) : 0 < leadPull lead := by
  unfold leadPull
  positivity

lemma leadPull_le (lead : ℝ) : leadPull lead ≤ 1 ∧ leadPull lead ≤ 96 * Real.exp (-lead) := by
  have positive := Real.exp_pos (-lead)
  rw [leadPull, div_le_iff₀ (by positivity), div_le_iff₀ (by positivity)]
  exact ⟨by linarith, by nlinarith⟩

lemma continuous_leadPull : Continuous leadPull := by
  unfold leadPull
  exact Continuous.div (by fun_prop) (by fun_prop) fun lead => by positivity

lemma hasDerivAt_leadLoss (lead : ℝ) : HasDerivAt leadLoss (-leadPull lead) lead := by
  have inner := (((hasDerivAt_neg lead).exp).const_mul 96).const_add 1
  refine (inner.log (by positivity)).congr_deriv ?_
  rw [leadPull]
  ring

lemma antitone_leadLoss : Antitone leadLoss := fun first second le =>
  Real.log_le_log (by positivity) (by gcongr)

lemma leadLoss_zero : leadLoss 0 = Real.log 97 := by norm_num [leadLoss]

/-- It is the cross-entropy of a peak. -/
lemma leadLoss_eq (lead : ℝ) :
    DirichletClocks.crossEntropy (Pi.single 0 lead : ZMod 97 → ℝ) 0 = leadLoss lead := by
  have total : ∑ q, Real.exp ((Pi.single 0 lead : ZMod 97 → ℝ) q) = Real.exp lead + 96 := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ 0), Finset.sum_congr rfl fun q member => by
      rw [Pi.single_eq_of_ne (Finset.ne_of_mem_erase member), Real.exp_zero]]
    simp [Finset.card_erase_of_mem, ZMod.card]
  have split : Real.exp lead + 96 = Real.exp lead * (1 + 96 * Real.exp (-lead)) := by
    rw [mul_add, mul_one, mul_left_comm, ← Real.exp_add, add_neg_cancel, Real.exp_zero, mul_one]
  rw [DirichletClocks.crossEntropy, total, split, Real.log_mul (Real.exp_pos _).ne' (by positivity),
    Real.log_exp, Pi.single_eq_same, leadLoss, add_sub_cancel_left]

/-- **What a lead takes off the loss at most**, against its weight decay, which goes with the lead
to the power `2/3`. -/
lemma leadLoss_drop_le {side : ℝ} (nonneg : 0 ≤ side) :
    leadLoss 0 - leadLoss (side ^ 3) ≤ 146 / 100 * side ^ 2 := by
  have lines := crossEntropy_ge_97 (ZMod.card 97) (Pi.single 0 (side ^ 3)) (0 : ZMod 97)
  rw [leadLoss_eq, Finset.sum_pi_single', Pi.single_eq_same,
    ite_eq_left (Finset.mem_univ _)] at lines
  rw [leadLoss_zero]
  obtain ⟨first, second⟩ := lines
  rcases le_total side (147 / 100) with small | large
  · nlinarith [mul_nonneg (sq_nonneg side) (sub_nonneg.mpr small)]
  rcases le_total side (185 / 100) with middle | far
  · nlinarith [mul_nonneg (sub_nonneg.mpr large) (sub_nonneg.mpr middle),
      mul_nonneg (mul_nonneg (sub_nonneg.mpr large) (sub_nonneg.mpr middle)) nonneg]
  · have positive : 0 ≤ leadLoss (side ^ 3) := Real.log_nonneg (by
      have := Real.exp_pos (-side ^ 3)
      linarith)
    nlinarith [log_97_le]

/-- The gain of a block that has the lead `1` at the weight decay `own`, as a cube. -/
lemma gain_eq_cube {own : ℝ} (positive : 0 < own) :
    own ^ (-(3 / 2) : ℝ) = (√own)⁻¹ ^ 3 := by
  rw [Real.sqrt_eq_rpow, ← Real.rpow_neg positive.le, ← Real.rpow_natCast, ← Real.rpow_mul positive.le]
  norm_num

/-- **The common lead of two blocks against their weight decay**: the lead is at most the cube of
`side`, and `side²` is the sum of the squares, each divided by its own weight decay. -/
lemma exists_side {clockDecay tableDecay clock table : ℝ} (clock_pos : 0 < clockDecay)
    (table_pos : 0 < tableDecay) (first : 0 ≤ clock) (second : 0 ≤ table) :
    ∃ side : ℝ, 0 ≤ side ∧ side ^ 2 = clock ^ 2 / clockDecay + table ^ 2 / tableDecay ∧
      0 ≤ commonLead (clockDecay ^ (-(3 / 2) : ℝ)) (tableDecay ^ (-(3 / 2) : ℝ)) clock table ∧
      commonLead (clockDecay ^ (-(3 / 2) : ℝ)) (tableDecay ^ (-(3 / 2) : ℝ)) clock table ≤
        side ^ 3 := by
  have total : 0 ≤ clock ^ 2 / clockDecay + table ^ 2 / tableDecay := by positivity
  refine ⟨√(clock ^ 2 / clockDecay + table ^ 2 / tableDecay), Real.sqrt_nonneg _,
    Real.sq_sqrt total, by unfold commonLead; positivity, ?_⟩
  set side := √(clock ^ 2 / clockDecay + table ^ 2 / tableDecay)
  have square : side ^ 2 = clock ^ 2 / clockDecay + table ^ 2 / tableDecay := Real.sq_sqrt total
  have part : ∀ {own length : ℝ}, 0 < own → ((√own)⁻¹ * length) ^ 2 = length ^ 2 / own :=
    fun positive => by rw [mul_pow, inv_pow, Real.sq_sqrt positive.le, inv_mul_eq_div]
  have clock_part := part (length := clock) clock_pos
  have table_part := part (length := table) table_pos
  have clock_le : (√clockDecay)⁻¹ * clock ≤ side := Real.le_sqrt_of_sq_le (by
    rw [clock_part]
    exact le_add_of_nonneg_right (by positivity))
  have table_le : (√tableDecay)⁻¹ * table ≤ side := Real.le_sqrt_of_sq_le (by
    rw [table_part]
    exact le_add_of_nonneg_left (by positivity))
  rw [commonLead, gain_eq_cube clock_pos, gain_eq_cube table_pos, ← mul_pow, ← mul_pow]
  calc _ = ((√clockDecay)⁻¹ * clock) * (clock ^ 2 / clockDecay) +
        ((√tableDecay)⁻¹ * table) * (table ^ 2 / tableDecay) := by
        rw [← clock_part, ← table_part]
        ring
    _ ≤ side * (clock ^ 2 / clockDecay) + side * (table ^ 2 / tableDecay) := by gcongr
    _ = _ := by rw [← mul_add, ← square]; ring

/-- **With much decay nothing is lower than no weights.** Two blocks have the lead `1` at the weight
decays `clockDecay` and `tableDecay`. If `decay` times each is at least `2.92`, no lengths of the two
have a lower loss plus decay than no weights at all. So the hypothesis `low` of
`IsRace.clock_takes_over` and of `IsRace.table_stays` cannot hold there. -/
theorem none_lowest {clockDecay tableDecay decay clock table : ℝ} (clock_pos : 0 < clockDecay)
    (table_pos : 0 < tableDecay) (clock_dear : 292 / 100 ≤ decay * clockDecay)
    (table_dear : 292 / 100 ≤ decay * tableDecay) (first : 0 ≤ clock) (second : 0 ≤ table) :
    leadLoss 0 ≤ sharedObjective leadLoss (clockDecay ^ (-(3 / 2) : ℝ))
      (tableDecay ^ (-(3 / 2) : ℝ)) decay clock table := by
  obtain ⟨side, nonneg, square, -, most⟩ := exists_side clock_pos table_pos first second
  have drop := leadLoss_drop_le nonneg
  have falls := antitone_leadLoss most
  have price : ∀ {own length : ℝ}, 0 < own → 292 / 100 ≤ decay * own →
      146 / 100 * (length ^ 2 / own) ≤ decay / 2 * length ^ 2 := fun {own length} positive dear => by
    rw [mul_div_assoc', div_le_iff₀ positive]
    nlinarith [mul_nonneg (sq_nonneg length) (sub_nonneg.mpr dear)]
  have clock_price := price (length := clock) clock_pos clock_dear
  have table_price := price (length := table) table_pos table_dear
  rw [sharedObjective, ← commonLead]
  rw [square] at drop
  linarith

/-- At the lead `1.6³ = 4.096` the loss is lower than without a lead by more than `3.584`. -/
lemma leadLoss_low : leadLoss (512 / 125) + 3584 / 1000 < Real.log 97 := by
  have euler := Real.exp_one_gt_d9
  have above : (598 : ℝ) / 10 ≤ Real.exp (512 / 125) := by
    have split : Real.exp (512 / 125 : ℝ) = Real.exp 1 ^ 4 * Real.exp (12 / 125) := by
      rw [← Real.exp_natCast_mul, ← Real.exp_add]
      norm_num
    have small := Real.add_one_le_exp (12 / 125 : ℝ)
    have four := pow_le_pow_left₀ (by norm_num) euler.le 4
    rw [split]
    refine le_trans (by norm_num) (mul_le_mul four small (by norm_num) (by positivity))
  have wrong : 96 * Real.exp (-(512 / 125)) ≤ 96 / (598 / 10) := by
    rw [Real.exp_neg, ← div_eq_mul_inv]
    gcongr
  have rest : Real.exp (3584 / 1000) < 37 := by
    have fifth : Real.exp (3584 / 1000 : ℝ) ^ 5 < 37 ^ 5 := by
      rw [← Real.exp_natCast_mul]
      refine lt_of_le_of_lt (Real.exp_le_exp.mpr (show _ ≤ ((18 : ℕ) : ℝ) * 1 by norm_num)) ?_
      rw [Real.exp_natCast_mul]
      exact lt_of_le_of_lt (pow_le_pow_left₀ (Real.exp_pos _).le Real.exp_one_lt_d9.le 18)
        (by norm_num)
    exact lt_of_pow_lt_pow_left₀ 5 (by norm_num) fifth
  have product : (1 + 96 * Real.exp (-(512 / 125))) * Real.exp (3584 / 1000) < 97 := by
    refine lt_of_le_of_lt (mul_le_mul (add_le_add_right wrong 1) rest.le (Real.exp_pos _).le
      (by norm_num)) (by norm_num)
  have logs := Real.log_lt_log (by positivity) product
  rwa [Real.log_mul (by positivity) (Real.exp_pos _).ne', Real.log_exp] at logs

/-- **With little decay one block alone is lower than no weights**: if `decay` times its own weight
decay is at most `2.8`, it is so at the length `1.6 √own`, where it leads by `1.6³ = 4.096`. -/
theorem exists_lower {own decay : ℝ} (positive : 0 < own) (cheap : decay * own ≤ 28 / 10)
    (gain : ℝ) : sharedObjective leadLoss (own ^ (-(3 / 2) : ℝ)) gain decay (16 / 10 * √own) 0 <
      leadLoss 0 := by
  have root : √own ≠ 0 := (Real.sqrt_pos.mpr positive).ne'
  have lead : own ^ (-(3 / 2) : ℝ) * (16 / 10 * √own) ^ 3 + gain * 0 ^ 3 = 512 / 125 := by
    rw [gain_eq_cube positive]
    field_simp
    norm_num
  have low := leadLoss_low
  rw [sharedObjective, lead, mul_pow, Real.sq_sqrt positive.le, leadLoss_zero]
  nlinarith

/-- Two blocks that have the lead `1` at the weight decays `1` and `2`, at the decays `3` and `1`. -/
example (clock table : ℝ) (first : 0 ≤ clock) (second : 0 ≤ table) :=
  none_lowest (clockDecay := 1) (tableDecay := 2) (decay := 3) one_pos two_pos (by norm_num)
    (by norm_num) first second

example := exists_lower (own := 2) (decay := 1) two_pos (by norm_num) 1

end Transformer.TwoBases.TableAtRest
