module

public import Transformer.TwoBases.HiddenPairs.RecordedRuns
public import Transformer.TwoBases.TablePrice.SunkAnswers

/-!
# The hidden pairs of the recorded splits are those that the seeds draw

Source: `experiments/capri_milli_mixed/src/data.rs`, `Divide::hiding`, and the ten recorded runs of
`experiments/capri_milli_convergence/task.md`. The repository has the hidden pairs twice. In
`Splits/` they are masks that `scripts/table_price_hidden_masks.rs` printed, and in
`HiddenPairs/RecordedDraw.lean` they are the first 500 pairs of the shuffle that the seed starts.

* `recordedSeen_eq`: the two are the same, for each of the ten seeds. So what one folder proves of a
  recorded split holds in the other.

The kernel repeats the shuffle and compares the 9,409 bits.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.HiddenPairs (drawnMask drawnPairs mem_drawnPairs_of_mask)

/-- The mask that the shuffle of a seed gives, one bit `97 x + c` for each pair, agrees with the
printed one, which has the answers of the hidden pairs of each `x`. -/
def drawAgrees (rows : ℕ) : Option ℕ → Bool
  | none => false
  | some mask => strictly (fun mask => allBelow (fun x => allBelow (fun c =>
      Nat.beq (Nat.mod (Nat.shiftRight mask (Nat.add (Nat.mul 97 x) c)) 2)
        (hiddenBit rows x c)) 97) 97) mask

/-- What the comparison says. -/
lemma mem_drawnPairs_of_agrees {seed rows : ℕ}
    (agrees : drawAgrees rows (drawnMask seed) = true) (pair : ZMod 97 × ZMod 97) :
    pair ∈ drawnPairs seed ↔ pair ∈ hiddenOf rows := by
  cases replayed : drawnMask seed with
  | none =>
    rw [replayed] at agrees
    exact absurd agrees Bool.false_ne_true
  | some mask =>
    rw [replayed, drawAgrees, strictly_eq] at agrees
    have same := Nat.eq_of_beq_eq_true (of_allBelow (of_allBelow agrees pair.1.val
      (ZMod.val_lt pair.1)) pair.2.val (ZMod.val_lt pair.2))
    rw [mem_drawnPairs_of_mask replayed, hiddenBit_eq, ← same]
    change _ ↔ (mask >>> (97 * pair.1.val + pair.2.val)) % 2 ≠ 0
    rw [HiddenPairs.shiftRight_mod_two]
    split_ifs with bit <;> simp [bit]

/-! The kernel shuffles, seed by seed. One theorem for all ten would hold the numbers of all ten
shuffles in memory. -/

set_option maxRecDepth 100000 in
private theorem draw_zero : drawAgrees (hiddenRows 0) (drawnMask 0) = true := by decide +kernel

set_option maxRecDepth 100000 in
private theorem draw_one : drawAgrees (hiddenRows 1) (drawnMask 1) = true := by decide +kernel

set_option maxRecDepth 100000 in
private theorem draw_two : drawAgrees (hiddenRows 2) (drawnMask 2) = true := by decide +kernel

set_option maxRecDepth 100000 in
private theorem draw_three : drawAgrees (hiddenRows 3) (drawnMask 3) = true := by decide +kernel

set_option maxRecDepth 100000 in
private theorem draw_four : drawAgrees (hiddenRows 4) (drawnMask 4) = true := by decide +kernel

set_option maxRecDepth 100000 in
private theorem draw_five : drawAgrees (hiddenRows 5) (drawnMask 5) = true := by decide +kernel

set_option maxRecDepth 100000 in
private theorem draw_six : drawAgrees (hiddenRows 6) (drawnMask 6) = true := by decide +kernel

set_option maxRecDepth 100000 in
private theorem draw_seven : drawAgrees (hiddenRows 7) (drawnMask 7) = true := by decide +kernel

set_option maxRecDepth 100000 in
private theorem draw_eight : drawAgrees (hiddenRows 8) (drawnMask 8) = true := by decide +kernel

set_option maxRecDepth 100000 in
private theorem draw_nine : drawAgrees (hiddenRows 9) (drawnMask 9) = true := by decide +kernel

/-- **What a recorded run sees is what its seed leaves**: the printed hidden pairs of each split are
the first 500 pairs of the shuffle that the seed starts. -/
theorem recordedSeen_eq (seed : Fin 10) : recordedSeen seed = (drawnPairs seed.val)ᶜ := by
  have same : ∀ {rows : ℕ}, drawAgrees rows (drawnMask seed.val) = true →
      (hiddenOf rows)ᶜ = (drawnPairs seed.val)ᶜ := fun agrees =>
    congrArg _ (Finset.ext fun pair => (mem_drawnPairs_of_agrees agrees pair).symm)
  rw [show recordedSeen seed = (hiddenOf (hiddenRows seed))ᶜ from rfl]
  refine same ?_
  fin_cases seed
  exacts [draw_zero, draw_one, draw_two, draw_three, draw_four, draw_five, draw_six, draw_seven,
    draw_eight, draw_nine]

/-- The witness: the split of seed 4. -/
example : #(drawnPairs 4) = 500 := by
  have h := (recorded_spread 4).1
  rwa [recordedSeen_eq, compl_compl] at h

end Transformer.TwoBases.TablePrice
