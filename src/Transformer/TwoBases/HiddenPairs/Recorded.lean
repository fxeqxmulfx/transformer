module

public import Mathlib.Tactic.IntervalCases
public import Transformer.TwoBases.HiddenPairs.MaskCounts
public import Transformer.TwoBases.HiddenPairs.RecordedDraw

/-!
# The hidden pairs of the ten recorded runs

Source: `experiments/capri_milli_mixed/README.md`, § *Pairs `(x, c)` held out whole*, the runs
`hidden-pairs/…-hide500/s0` … `s9` of `recipe --hide-pairs 500`.

* `evenlyHidden_of_recorded`: **the 500 pairs that each of the seeds `0` to `9` hides are evenly
  hidden** in the sense of `FiveHundred`. The kernel repeats the shuffle of `RecordedDraw` and counts.
* `fitsLabels_of_recorded`, `lead_eq_of_recorded`: so for these seeds the least layer of product units
  on the seen pairs answers every hidden pair, and a layer of largest margin leads by it there too.

They speak of the layer of `SelfFound` with complex weights, which is given `a / b` and `c`, and of
its least or best solution. They do not say that the recorded networks are such layers, nor that their
training ended at a least solution.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.Grokking.FlatSpectrum.TablePart.E6 (strict strict_eq)
open Transformer.TwoBases.SelfFound

/-- The check of a replay: it gives a mask, and the counts of the mask are even. -/
def checkMask : Option ℕ → Bool
  | none => false
  | some mask => strict mask fun mask => decide (EvenMask mask)

lemma exists_mask {replayed : Option ℕ} (checked : checkMask replayed = true) :
    ∃ mask, replayed = some mask ∧ EvenMask mask := by
  cases replayed with
  | none => exact absurd checked Bool.false_ne_true
  | some mask =>
    rw [checkMask, strict_eq, decide_eq_true_iff] at checked
    exact ⟨mask, rfl, checked⟩

/-- What the check of a seed says. -/
theorem evenlyHidden_of_checkMask {seed : ℕ} (checked : checkMask (drawnMask seed) = true) :
    EvenlyHidden (drawnPairs seed)ᶜ := by
  obtain ⟨mask, replayed, even⟩ := exists_mask checked
  refine evenlyHidden_of_mask (fun pair => ?_) even
  rw [notMem_compl, mem_drawnPairs_of_mask replayed]

/-! The kernel
 shuffles and counts, seed by seed. One theorem for all ten would hold the numbers of all
ten shuffles in memory. -/

set_option maxRecDepth 100000 in
private theorem check_zero : checkMask (drawnMask 0) = true := by decide +kernel

set_option maxRecDepth 100000 in
private theorem check_one : checkMask (drawnMask 1) = true := by decide +kernel

set_option maxRecDepth 100000 in
private theorem check_two : checkMask (drawnMask 2) = true := by decide +kernel

set_option maxRecDepth 100000 in
private theorem check_three : checkMask (drawnMask 3) = true := by decide +kernel

set_option maxRecDepth 100000 in
private theorem check_four : checkMask (drawnMask 4) = true := by decide +kernel

set_option maxRecDepth 100000 in
private theorem check_five : checkMask (drawnMask 5) = true := by decide +kernel

set_option maxRecDepth 100000 in
private theorem check_six : checkMask (drawnMask 6) = true := by decide +kernel

set_option maxRecDepth 100000 in
private theorem check_seven : checkMask (drawnMask 7) = true := by decide +kernel

set_option maxRecDepth 100000 in
private theorem check_eight : checkMask (drawnMask 8) = true := by decide +kernel

set_option maxRecDepth 100000 in
private theorem check_nine : checkMask (drawnMask 9) = true := by decide +kernel

/-- **The 500 pairs that a recorded run hides are evenly hidden.** -/
theorem evenlyHidden_of_recorded {seed : ℕ} (recorded : seed < 10) :
    EvenlyHidden (drawnPairs seed)ᶜ := by
  refine evenlyHidden_of_checkMask ?_
  interval_cases seed
  exacts [check_zero, check_one, check_two, check_three, check_four, check_five, check_six,
    check_seven, check_eight, check_nine]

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

/-! The witnesses: seed `3`, with the clock and with the clock of even scores. -/

example := exists_balanced_of_evenlyHidden (evenlyHidden_of_recorded (seed := 3) (by norm_num))

example := fitsLabels_of_recorded (seed := 3) (by norm_num)
  (fitsSeen_of_fitsLabels fitsLabels_clock _) (cost_clock.trans (by rw [ZMod.card]; norm_num)).le

example (x y q : ZMod 97) (wrong : q ≠ x + y) := lead_eq_of_recorded (seed := 3) (by norm_num)
  (fun x y _ _ wrong => (lead_evenClock x y wrong).ge)
  (by rw [cost_evenClock, root_mul_card, one_mul]) x y wrong

end Transformer.TwoBases.HiddenPairs
