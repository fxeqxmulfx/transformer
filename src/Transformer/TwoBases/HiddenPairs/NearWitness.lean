module

public import Transformer.TwoBases.HiddenPairs.NearFewHidden
public import Transformer.TwoBases.HiddenPairs.SolutionWitness

/-!
# The witnesses near the least cost

Source: the argument for `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, carried
from the least layer to layers near it. The witnesses of `Trade`, `FewTrades`, `NearLeast`,
`SmallDecay` and `Readable`: modulo 11 the pair `(0, 0)` is hidden and every other one is seen, and the
layer is the clock. The pair has a trade by `exists_trade`, and `readable_of_few_hidden` gives weights
and a trade that satisfy all the conditions together.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.TwoBases.SelfFound

lemma outside_eleven : ((0, 0) : ZMod 11 × ZMod 11) ∉ allButOne := by simp

lemma fitsSeen_eleven : FitsSeen allButOne (clockRead (G := ZMod 11)) clockRead clockWrite :=
  fitsSeen_of_fitsLabels fitsLabels_clock _

/-- The hidden pair is readable with `240`. -/
lemma readable_eleven : Readable allButOne ((0, 0) : ZMod 11 × ZMod 11) 240 :=
  readable_of_few_hidden few_hidden_eleven outside_eleven

example := exists_trade most_eleven small_eleven outside_eleven

example := norm_error_le_of_readable (by norm_num) outside_eleven readable_eleven fitsSeen_eleven

example := norm_error_le_of_readable_of_decay (by norm_num) outside_eleven readable_eleven one_pos
  (objective_clock _ 1).le

/-- The witness of `sum_disturbed`. -/
example (scale : ℂ) (shift : ZMod 11) : ∃ weight trade : ZMod 11 → ZMod 11 → ℝ,
    ∑ character, (weightedPairing weight (clockRead character) (clockRead character)
        (clockWrite character) + scale * weightedPairing trade (clockRead character)
          (clockRead character) fun z => clockWrite character (z + shift)) =
      (Fintype.card (ZMod 11) : ℂ) ^ 2 +
        scale * error clockRead clockRead clockWrite 0 0 (0 + 0 + shift) +
          seenPart allButOne weight trade scale clockRead clockRead clockWrite shift :=
  let ⟨weight, trade, _, _, balanced, traded, _⟩ := readable_eleven
  ⟨weight, trade, sum_disturbed balanced traded outside_eleven scale _ _ _ shift⟩

/-- The witness of `mul_norm_error_le`, for any layer. -/
example {k : Type*} [Fintype k] (left right out : k → ZMod 11 → ℂ) (shift : ZMod 11) :
    √(Fintype.card (ZMod 11)) / 240 * ‖error left right out 0 0 (0 + 0 + shift)‖ ≤
      √(Fintype.card (ZMod 11)) * cost left right out - Fintype.card (ZMod 11) ^ 2 +
        √2 * Fintype.card (ZMod 11) * √(misfit allButOne left right out) :=
  let ⟨_, _, _, _, balanced, traded, spread_nonneg, reach_nonneg, steady, small⟩ := readable_eleven
  mul_norm_error_le balanced traded outside_eleven spread_nonneg reach_nonneg (by positivity) small
    steady left right out shift

/-- The witness of `norm_error_le_of_fitsSeen`. -/
example (candidate : ZMod 11) : √(Fintype.card (ZMod 11)) / 240 *
    ‖error clockRead clockRead clockWrite 0 0 candidate‖ ≤ √(Fintype.card (ZMod 11)) *
      (cost (clockRead (G := ZMod 11)) clockRead clockWrite -
        (Fintype.card (ZMod 11) : ℝ) ^ (3 / 2 : ℝ)) :=
  let ⟨_, _, _, _, balanced, traded, spread_nonneg, reach_nonneg, steady, small⟩ := readable_eleven
  norm_error_le_of_fitsSeen balanced traded outside_eleven spread_nonneg reach_nonneg (by positivity)
    small steady fitsSeen_eleven candidate

/-- The witness of `norm_error_le_of_decay`. -/
example {decay : ℝ} (decay_pos : 0 < decay) (candidate : ZMod 11) :
    √(Fintype.card (ZMod 11)) / 240 * ‖error clockRead clockRead clockWrite 0 0 candidate‖ ≤
      decay * (Fintype.card (ZMod 11) : ℝ) ^ (3 / 2 : ℝ) :=
  let ⟨_, _, _, _, balanced, traded, spread_nonneg, reach_nonneg, steady, small⟩ := readable_eleven
  norm_error_le_of_decay balanced traded outside_eleven spread_nonneg reach_nonneg (by positivity)
    small steady decay_pos (objective_clock _ decay).le candidate

/-- The witness of `lead_pos_of_norm_error_lt`: the clock has no errors. -/
example {candidate : ZMod 11} (wrong : candidate ≠ 0 + 0) :
    0 < lead clockRead clockRead clockWrite 0 0 candidate :=
  lead_pos_of_norm_error_lt (fun candidate => by
    rw [error, fitsLabels_clock, sub_self, norm_zero]
    norm_num) wrong

end Transformer.TwoBases.HiddenPairs
