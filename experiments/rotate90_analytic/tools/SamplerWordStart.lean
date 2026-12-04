import Transformer.Rotate90.Reference.FirstHit

open Transformer.Rotate90.Reference

/-! Check the words after the first 200 epochs using Lean's source sampler. -/

private def wordAfterOriginalEpochs (seed : UInt32) : Option Nat :=
  ((List.replicate 199 ()).foldl (fun state _ => state.bind shuffle) (firstEpoch seed)).map Shuffle.state

#eval (wordAfterOriginalEpochs 17, wordAfterOriginalEpochs 11)
