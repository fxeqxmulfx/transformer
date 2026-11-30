module

public import Transformer.Grokking.FiniteRecovery.CapriMiniHistoryReplay

/-!
# Continue the exact capri-mini replay after a checked prefix

Each segment keeps the sampler and both optimizer buffers. It starts from
the clock of its input state and uses the same WSD update as the full prefix.
-/

@[expose] public section

namespace Transformer.Grokking.FiniteRecovery.CapriMini

open Transformer.Rotate90.CapriMini
open Transformer.Rotate90.CapriMini.Paired

variable {bits : ℕ}

/-- Run `count` more updates from the state after `completed` updates. -/
def replayHistorySegment (terms halvings completed : ℕ) (R : HistoryReplayState bits) :
    (count : ℕ) → Option (HistoryReplayState bits)
  | 0 => some R
  | count + 1 =>
    (replayHistorySegment terms halvings completed R count).bind
      (replayHistoryAdvance terms halvings (completed + count))

theorem replayHistorySegment_sound {terms halvings completed count : ℕ}
    {R S : HistoryReplayState bits} (hR : R.Encloses (stateAt seed11Wsd completed))
    (h : replayHistorySegment terms halvings completed R count = some S) :
    S.Encloses (stateAt seed11Wsd (completed + count)) := by
  induction count generalizing S with
  | zero =>
    cases h
    exact hR
  | succ count ih =>
    change (replayHistorySegment terms halvings completed R count).bind _ = some S at h
    cases hPrefix : replayHistorySegment terms halvings completed R count with
    | none => simp only [hPrefix, Option.bind_none] at h; cases h
    | some earlier =>
      rw [hPrefix, Option.bind_some] at h
      exact replayHistoryAdvance_sound (ih hPrefix) h

theorem replayHistoryPrefix_continue {W : WeightBox 6 8 bits} {terms halvings completed count : ℕ}
    {R : HistoryReplayState bits} (h : replayHistoryPrefix W terms halvings completed = some R) :
    replayHistoryPrefix W terms halvings (completed + count) =
      replayHistorySegment terms halvings completed R count := by
  induction count with
  | zero => exact h
  | succ count ih =>
    rw [Nat.add_succ]
    simp only [replayHistoryPrefix, replayHistorySegment, ih]

/-- A chain of checked segments reaching update 5,999 supplies the exact
terminal box. The remaining table check uses outward rounding. -/
theorem seed11_converges_of_history_endpoint {R : HistoryReplayState bits} {gap : ℤ}
    (hR : R.Encloses (stateAt seed11Wsd 5999)) (hGap : 0 < gap)
    (h : checkAll (terminalCheckBox R.base.weights) (.rational 1 4 (terminalCheckBits bits)) gap = true) :
    ConvergesToDivision seed11Wsd := by
  apply seed11_converges_of_terminal_check_box hGap h (run_eq_stateAt seed11Wsd 6000)
  rw [seed11_endpoint_weights_eq_previous]
  exact ReplayState.weights_sound hR.1

end Transformer.Grokking.FiniteRecovery.CapriMini
