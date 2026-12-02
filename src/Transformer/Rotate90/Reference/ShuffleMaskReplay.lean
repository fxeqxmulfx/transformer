module

public import Transformer.Rotate90.Reference.ShuffleMask

/-!
# Pull a selection mask back through bounded shuffle windows

Source: the seed split in `Reference.FirstHit` and
`review/flat_spectrum.md`, *Minibatch AdamW on the same split*.
Splitting the source trace into windows bounds the recursion depth of
the checked computation. The final position mask is then carried
back through these windows instead of materializing an entire permutation.
-/

@[expose] public section

namespace Transformer.Rotate90.Reference

open Grokking.FlatSpectrum.TablePart.E6 (strict strict_eq)

/-- Force the integer at each swap so the bit tests share the computed mask. -/
def pullWindowMask {n : ℕ} (l : List (Fin n × Fin n)) (mask : ℕ) : ℕ :=
  l.foldr (fun s b => strict b (swapMaskBits s.1.val s.2.val)) mask

private theorem pullWindowMask_eq {n : ℕ} (l : List (Fin n × Fin n)) (mask : ℕ) :
    pullWindowMask l mask = pullShuffleMask l mask := by
  induction l with
  | nil => rfl
  | cons s l ih =>
    change strict (pullWindowMask l mask) (swapMaskBits s.1.val s.2.val) =
      swapMaskBits s.1.val s.2.val (pullShuffleMask l mask)
    rw [strict_eq, ih]

/-- Replay consecutive source windows and carry the selection bits backwards. -/
def replayShuffleMask {n : ℕ} : List ℕ → (size : ℕ) → size ≤ n → ℕ → ℕ → Option ℕ
  | [], _, _, _, mask => some mask
  | count :: rest, size, h, state, mask => do
    let head ← shuffleTraceWindow count size h state
    strict head.state fun next => do
      let bits ← replayShuffleMask (n := n) rest (size - count) ((Nat.sub_le _ _).trans h) next mask
      some (pullWindowMask head.swaps bits)

/-- Windowing preserves the pulled-back mask of the full source trace. -/
theorem replayShuffleMask_eq {n : ℕ} (windows : List ℕ) (size : ℕ) (h : size ≤ n)
    (hfit : windows.sum ≤ size - 1) (state mask : ℕ) :
    replayShuffleMask windows size h state mask =
      (shuffleTraceWindow windows.sum size h state).map (fun trace => pullShuffleMask trace.swaps mask) := by
  induction windows generalizing size state with
  | nil => rfl
  | cons count rest ih =>
    have hsum : (count :: rest).sum = count + rest.sum := rfl
    rw [hsum] at hfit ⊢
    rw [shuffleTraceWindow_append h (by omega : count ≤ size - 1)]
    simp only [replayShuffleMask]
    cases hh : shuffleTraceWindow count size h state with
    | none => rfl
    | some head =>
      change strict head.state (fun next =>
        (replayShuffleMask rest (size - count) ((Nat.sub_le _ _).trans h) next mask).bind
          (fun bits => some (pullWindowMask head.swaps bits))) = _
      rw [strict_eq, ih (size - count) (by omega) (by omega : rest.sum ≤ size - count - 1) head.state]
      simp only [Option.bind_some]
      cases ht : shuffleTraceWindow rest.sum (size - count) (by omega : size - count ≤ n)
          head.state with
      | none => rfl
      | some tail =>
        simp only [Option.map_some, Option.bind_some, pullWindowMask_eq, ShuffleTrace.append,
          pullShuffleMask, List.foldr_append]

example (state mask : ℕ) := replayShuffleMask_eq (n := 2) [1] 2 le_rfl (by decide) state mask

end Transformer.Rotate90.Reference
