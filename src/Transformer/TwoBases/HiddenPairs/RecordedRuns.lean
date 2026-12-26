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
  seen pairs plus a positive decay of at most `1 / 700000` on the cost. The loss is half the squared errors
  added up over the `8909` seen pairs and the `97` candidates. For a loss that is averaged over the
  pairs the same bound is a decay of at most `1.6 · 10 ^ (-10)`.

They speak of the layer of `SelfFound` with complex weights, which is given `a / b` and `c`, and of
its best solutions. They do not say that the recorded networks are such layers, nor that their training
ended at such a solution, and the decay is not the one of the runs.

For the squares of all weights in place of the cost, `DecayLeastSets` has the first theorem and
`DecayObjectiveSets` the third. The second, on the largest margin, has no counterpart there: which layer has
the largest margin at a given weight decay is not known.

**The hidden sets alone do not explain the runs.** At the rate `0.01` ten runs with these seeds, and so
with the same hidden pairs, were trained without any weight decay. They end with `0.4%` to `1.4%` of the
hidden pairs right, as by guessing, also the four that have `80.8%` to `99.9%` of their training half.
With the decay `0.01` all ten end with at least `99.92%`. So the hypothesis on the size does the work in
these theorems, and nothing says that a run without decay gets near it.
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

/-- **The same with a small positive decay**: half the misfit on what a recorded seed leaves plus `decay`
times the cost is at most the value of the clock. Then every pair that the seed hides is answered right. The
misfit is the sum over the `8909` seen pairs and all candidates, and no mean. -/
theorem lead_pos_of_recorded_of_decay (recorded : seed < 10) {pair : ZMod 97 × ZMod 97}
    (drawn : IsDrawn seed pair) {decay : ℝ} (decay_pos : 0 < decay)
    (decay_small : decay ≤ 1 / 700000)
    (objective : misfit (drawnPairs seed)ᶜ left right out / 2 + decay * cost left right out ≤
      decay * (97 : ℝ) ^ (3 / 2 : ℝ)) {candidate : ZMod 97} (wrong : candidate ≠ pair.1 + pair.2) :
    0 < lead left right out pair.1 pair.2 candidate :=
  lead_pos_of_evenlyHidden_of_decay (evenlyHidden_of_recorded recorded)
    (notMem_seen_of_isDrawn drawn) decay_pos decay_small objective wrong

/-! The witnesses: seed `3`, with the clock and with the clock of even scores. -/

lemma card_drawnPairs {seed : ℕ} (recorded : seed < 10) : #(drawnPairs seed) = 500 := by
  have count := (evenlyHidden_of_recorded recorded).count
  rwa [compl_compl] at count

/-- A recorded seed hides some pair. -/
lemma exists_isDrawn {seed : ℕ} (recorded : seed < 10) : ∃ pair, IsDrawn seed pair := by
  by_contra! none
  have count := card_drawnPairs recorded
  simp only [drawnPairs, none, filter_false, card_empty] at count
  exact absurd count (by norm_num)

example := exists_balanced_of_evenlyHidden (evenlyHidden_of_recorded (seed := 3) (by norm_num))

example := fitsLabels_of_recorded (seed := 3) (by norm_num)
  (fitsSeen_of_fitsLabels fitsLabels_clock _) (cost_clock.trans (by rw [ZMod.card]; norm_num)).le

example (x y q : ZMod 97) (wrong : q ≠ x + y) := lead_eq_of_recorded (seed := 3) (by norm_num)
  (fun x y _ _ wrong => (lead_evenClock x y wrong).ge)
  (by rw [cost_evenClock, root_mul_card, one_mul]) x y wrong

example : ∃ pair, IsDrawn 3 pair ∧ ∀ candidate, candidate ≠ pair.1 + pair.2 →
    0 < lead clockRead clockRead clockWrite pair.1 pair.2 candidate :=
  let ⟨pair, drawn⟩ := exists_isDrawn (seed := 3) (by norm_num)
  ⟨pair, drawn, fun _ => lead_pos_of_recorded_of_decay (by norm_num) drawn
    (decay := 1 / 700000) (by norm_num) le_rfl
    ((objective_clock _ _).trans (by rw [ZMod.card]; norm_num)).le⟩

end Transformer.TwoBases.HiddenPairs
