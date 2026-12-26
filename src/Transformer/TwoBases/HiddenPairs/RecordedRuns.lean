module

public import Transformer.TwoBases.HiddenPairs.NearFewHidden
public import Transformer.TwoBases.HiddenPairs.Recorded

/-!
# The best layers for what the ten recorded runs see

Source: `experiments/capri_milli_mixed/README.md`, § *Pairs `(x, c)` held out whole*, the runs
`hidden-pairs/…-hide500/s0` … `s9` of `recipe --hide-pairs 500`. `Recorded` has the hidden pairs.

* `fitsLabels_of_recorded`, `lead_eq_of_recorded`: for these seeds the least layer of product units
  on the seen pairs answers every hidden pair, and a layer of largest margin leads by it there too.
* `lead_pos_of_recorded_of_decay`: so does a layer that is no worse than the clock for the loss of the
  seen pairs plus a decay of at most `1 / 700000` on the cost.

They speak of the layer of `SelfFound` with complex weights, which is given `a / b` and `c`, and of
its best solutions. They do not say that the recorded networks are such layers, nor that their training
ended at such a solution, and the decay is not the one of the runs.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.TwoBases.SelfFound

/-- A pair that the run hides is not among those that it sees. -/
lemma notMem_seen_of_isDrawn {seed : ℕ} {pair : ZMod 97 × ZMod 97} (drawn : IsDrawn seed pair) :
    pair ∉ (drawnPairs seed)ᶜ := by
  rw [notMem_compl]
  simpa only [drawnPairs, mem_filter, mem_univ, true_and] using drawn

variable {k : Type*} [Fintype k] {left right out : k → ZMod 97 → ℂ} {seed : ℕ}

/-- **The least layer for what a recorded run sees answers the 500 pairs that it does not see.** Let a
layer of product units with complex weights, given `x = a / b` and `c`, have the scores `1` at the
answer and `0` elsewhere on every pair `(x, c)` that the seed leaves, and let its cost be at most
`97 ^ (3 / 2)`, the least that is possible. Then its scores are right on the hidden pairs too.
It does not say that training finds such a layer. -/
theorem fitsLabels_of_recorded (recorded : seed < 10)
    (fits : FitsSeen (drawnPairs seed)ᶜ left right out)
    (least : cost left right out ≤ (97 : ℝ) ^ (3 / 2 : ℝ)) : FitsLabels left right out :=
  fitsLabels_of_evenlyHidden (evenlyHidden_of_recorded recorded) fits least

/-- **The same for the largest margin**: when the lead of the answer is at least `margin` on every pair
that a recorded seed leaves, and the cost is the least for this margin, the lead is exactly `margin` on
the 500 hidden pairs as well. -/
theorem lead_eq_of_recorded {margin : ℝ} (recorded : seed < 10)
    (leads : ∀ x y, (x, y) ∈ (drawnPairs seed)ᶜ → ∀ q, q ≠ x + y → margin ≤ lead left right out x y q)
    (largest : cost left right out ≤ margin * (√97 * 96)) (x y : ZMod 97) {q : ZMod 97}
    (wrong : q ≠ x + y) : lead left right out x y q = margin :=
  lead_eq_of_evenlyHidden (evenlyHidden_of_recorded recorded) leads largest x y wrong

/-- **The same with a small decay**: half the misfit on what a recorded seed leaves plus `decay` times the
cost is at most the value of the clock. Then every pair that the seed hides is answered right. -/
theorem lead_pos_of_recorded_of_decay (recorded : seed < 10) {pair : ZMod 97 × ZMod 97}
    (drawn : IsDrawn seed pair) {decay : ℝ} (decay_pos : 0 < decay)
    (decay_small : decay ≤ 1 / 700000)
    (objective : misfit (drawnPairs seed)ᶜ left right out / 2 + decay * cost left right out ≤
      decay * (97 : ℝ) ^ (3 / 2 : ℝ)) {candidate : ZMod 97} (wrong : candidate ≠ pair.1 + pair.2) :
    0 < lead left right out pair.1 pair.2 candidate :=
  lead_pos_of_evenlyHidden_of_decay (evenlyHidden_of_recorded recorded)
    (notMem_seen_of_isDrawn drawn) decay_pos decay_small objective wrong

/-! The witnesses: seed `3`, with the clock and with the clock of even scores. -/

example := exists_balanced_of_evenlyHidden (evenlyHidden_of_recorded (seed := 3) (by norm_num))

example := fitsLabels_of_recorded (seed := 3) (by norm_num)
  (fitsSeen_of_fitsLabels fitsLabels_clock _) (cost_clock.trans (by rw [ZMod.card]; norm_num)).le

example (x y q : ZMod 97) (wrong : q ≠ x + y) := lead_eq_of_recorded (seed := 3) (by norm_num)
  (fun x y _ _ wrong => (lead_evenClock x y wrong).ge)
  (by rw [cost_evenClock, root_mul_card, one_mul]) x y wrong

example {pair : ZMod 97 × ZMod 97} (drawn : IsDrawn 3 pair) {candidate : ZMod 97}
    (wrong : candidate ≠ pair.1 + pair.2) := lead_pos_of_recorded_of_decay (by norm_num) drawn
  (decay := 1 / 700000) (by norm_num) le_rfl
  ((objective_clock _ _).trans (by rw [ZMod.card]; norm_num)).le wrong

end Transformer.TwoBases.HiddenPairs
