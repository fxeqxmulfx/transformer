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

`RecordedRuns` draws the conclusions for the layers of `SelfFound`.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.Grokking.FlatSpectrum.TablePart.E6 (strict strict_eq)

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

/-! The kernel shuffles and counts, seed by seed. One theorem for all ten would hold the numbers of all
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

/-- The mask of the seed `3`: the witness of `mem_drawnPairs_of_mask` and `evenlyHidden_of_mask`. -/
example : ∃ mask, EvenMask mask ∧ EvenlyHidden (drawnPairs 3)ᶜ ∧ ∀ pair : ZMod 97 × ZMod 97,
    pair ∈ drawnPairs 3 ↔ mask.testBit (97 * pair.1.val + pair.2.val) = true :=
  let ⟨mask, replayed, even⟩ := exists_mask check_three
  ⟨mask, even, evenlyHidden_of_mask (fun pair => by
    rw [notMem_compl, mem_drawnPairs_of_mask replayed]) even, mem_drawnPairs_of_mask replayed⟩

end Transformer.TwoBases.HiddenPairs
