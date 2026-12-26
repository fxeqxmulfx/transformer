module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits.LowerLoss
public import Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits.OneUnit

/-!
# At every width there is a second-order limit that is not empty and answers two of `97`

Source: as in `OneUnit`. The statements are not there.

One unit in use for one seen question brings the mean cross-entropy below its value at equal logits
(`exists_lower_loss`), and for a small decay the penalty does not make up for that. So the least point
of the penalized loss of one unit is not empty (`exists_one_unit_minimum`). Padded with units without
weights, it is a second-order limit at every width (`exists_one_unit_limit`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits

open Filter Topology
open Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.Protocol.AdamConvergence

attribute [local instance] fact97

variable {pair summand candidate : Type*} [Fintype pair] [Fintype summand] [Fintype candidate]
  {seen : Finset (pair × summand)} {label : pair × summand → candidate}

/-- The penalty of a number that is `0` or `1` is at most twice the decay, for a decay of at most
`1 / 2`. -/
lemma adamPenalty_indicator_le {decay value : ℝ} (decay_pos : 0 < decay) (decay_le : decay ≤ 1 / 2)
    (indicator : value = 0 ∨ value = 1) : adamPenalty decay value ≤ 2 * decay := by
  rcases indicator with rfl | rfl
  · rw [adamPenalty_zero]
    linarith
  · have bound := adamPenalty_le (t := 1) decay_pos (by rw [abs_one]; linarith)
    rw [abs_one] at bound
    refine bound.trans ?_
    have quotient : decay ^ 2 * 1 ^ 3 / (1 - decay * 1) ≤ decay := by
      rw [div_le_iff₀ (by linarith)]
      nlinarith
    linarith

/-- **A second-order limit with one unit that is not empty.** For every nonempty set of seen
questions, three candidates or more and every `ε > 0` there is a bound on the decay, and for every
smaller decay one unit has weights with the identity of a limit of AdamW, a second-order form that is
not negative, and a logit that is not `0`. -/
theorem exists_one_unit_minimum (nonempty : seen.Nonempty) (many : 3 ≤ Fintype.card candidate)
    {eps : ℝ} (eps_pos : 0 < eps) :
    ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound →
      ∃ weights : SharedPlace pair summand candidate Unit → ℝ,
        (∀ place, decay * weights place = -(lossField (sharedLoss seen label) weights place /
          (|lossField (sharedLoss seen label) weights place| + eps))) ∧
        (∀ direction, 0 ≤
          penalizedCurvature (lossField (sharedLoss seen label)) eps decay weights direction) ∧
        ∃ question option, sharedLogit weights question option ≠ 0 := by
  obtain ⟨witness, indicator, lower⟩ := exists_lower_loss (label := label) nonempty many
  set start := sharedLoss seen label (0 : EuclideanSpace ℝ (SharedPlace pair summand candidate Unit))
  set places : ℝ := (Fintype.card (SharedPlace pair summand candidate Unit) : ℝ)
  have places_nonneg : 0 ≤ places := Nat.cast_nonneg _
  have gap_pos : 0 < start - sharedLoss seen label (WithLp.toLp 2 witness) := sub_pos.2 lower
  refine ⟨min (1 / 2) ((start - sharedLoss seen label (WithLp.toLp 2 witness)) /
    (2 * eps * (places + 1))), by positivity, fun decay decay_pos decay_lt => ?_⟩
  have decay_half : decay < 1 / 2 := decay_lt.trans_le (min_le_left _ _)
  obtain ⟨weights, least, balance, curved⟩ := exists_least_second_order
    (analyticAt_sharedLoss (width := Unit) (seen := seen) (label := label)) sharedLoss_nonneg eps_pos
      decay_pos
  refine ⟨weights, balance, curved, ?_⟩
  by_contra! zero
  have inside (place : SharedPlace pair summand candidate Unit) : decay * |weights place| < 1 :=
    ((decay_mul_eq_iff decay_pos eps_pos).1 (balance place)).1
  have below := least witness fun place => by
    rcases indicator place with same | same
    · rw [same]
      simp
    · rw [same, abs_one]
      linarith
  have penalty : 0 ≤ ∑ place, adamPenalty decay (weights place) := Finset.sum_nonneg fun place _ =>
    le_trans (by positivity) (adamPenalty_lower decay_pos (inside place))
  have paid : ∑ place, adamPenalty decay (witness place) ≤ places * (2 * decay) := by
    refine (Finset.sum_le_sum fun place _ => adamPenalty_indicator_le decay_pos decay_half.le
      (indicator place)).trans_eq ?_
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  have small : decay * (2 * eps * (places + 1)) <
      start - sharedLoss seen label (WithLp.toLp 2 witness) :=
    (lt_div_iff₀ (by positivity)).1 (decay_lt.trans_le (min_le_right _ _))
  simp only [penalizedLoss, sharedLoss_eq_of_logit_zero zero] at below
  change start + eps * ∑ place, adamPenalty decay (weights place) ≤
    sharedLoss seen label (WithLp.toLp 2 witness) + eps * ∑ place, adamPenalty decay (witness place)
      at below
  have first := mul_nonneg eps_pos.le penalty
  have second := mul_le_mul_of_nonneg_left paid eps_pos.le
  have third := mul_pos eps_pos decay_pos
  linarith

/-- **At every width there is a second-order limit that is not empty and answers at most two of `97`
questions**, on `(a / b + c) mod 97` with free logits and a readout that all summands share. The seen
set is any that is not empty, `ε > 0`, and the decay is below a bound that depends on both and not on
the width. One unit is in use; the weights of the `extra` units are `0`.

Not promised: that a run ends there; a value of the bound on the decay. -/
theorem exists_one_unit_limit {seen : Finset Question} (nonempty : seen.Nonempty) {eps : ℝ}
    (eps_pos : 0 < eps) :
    ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound →
      ∀ (extra : Type) [Fintype extra],
        ∃ weights : SharedPlace Pair (ZMod 97) (ZMod 97) (Unit ⊕ extra) → ℝ,
          (∀ place, decay * weights place = -(lossField (sharedLoss seen answer) weights place /
            (|lossField (sharedLoss seen answer) weights place| + eps))) ∧
          (∀ direction, 0 ≤
            penalizedCurvature (lossField (sharedLoss seen answer)) eps decay weights direction) ∧
          (∃ question option, sharedLogit weights question option ≠ 0) ∧
          {question : Question | ∀ option, option ≠ answer question →
            sharedLogit weights question option <
              sharedLogit weights question (answer question)}.ncard ≤ 18624 := by
  obtain ⟨decayBound, decayBound_pos, limits⟩ := exists_one_unit_minimum (label := answer) nonempty
    (by rw [ZMod.card]; norm_num) eps_pos
  refine ⟨decayBound, decayBound_pos, fun decay decay_pos decay_lt extra _ => ?_⟩
  obtain ⟨weights, balance, curved, question, option, used⟩ := limits decay decay_pos decay_lt
  have wide := padded_second_order (extra := extra) eps_pos decay_pos le_rfl balance fun direction =>
    by simpa using curved direction
  refine ⟨padded weights, wide.1, fun direction => by simpa using wide.2 direction,
    ⟨question, option, by rwa [sharedLogit_padded]⟩, ?_⟩
  simp only [sharedLogit_padded]
  exact ncard_one_unit_answers_le weights

/-- All questions, `ε = 10⁻⁸`, and with `127` more units the width `128`. -/
example : ∃ decayBound > (0 : ℝ), ∀ decay, 0 < decay → decay < decayBound →
    ∃ weights : SharedPlace Pair (ZMod 97) (ZMod 97) (Unit ⊕ Fin 127) → ℝ,
      ∃ question option, sharedLogit weights question option ≠ 0 := by
  obtain ⟨decayBound, decayBound_pos, limits⟩ := exists_one_unit_limit
    (seen := Finset.univ) Finset.univ_nonempty (eps := 1 / 10 ^ 8) (by norm_num)
  refine ⟨decayBound, decayBound_pos, fun decay decay_pos decay_lt => ?_⟩
  obtain ⟨weights, -, -, used, -⟩ := limits decay decay_pos decay_lt (Fin 127)
  exact ⟨weights, used⟩

end Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits
