import Transformer.Grokking.FiniteRecovery.CapriMiniFirstStep
import CapriMiniReplayCheckpoint

/-!
# Evaluate the proof-backed capri-mini initialization and softmax

Run with LAKE_ARTIFACT_CACHE=false lake env lean --run scripts/CapriMiniIntervals.lean BITS.
Pass --first-batch to also evaluate the first 512 training rows of seed 11.
Pass --first-step to bound the gradient and all weights after one AdamW update.
Pass --replay UPDATES to carry the sampler and both moments through WSD.
Pass --replay-history UPDATES to also retain shared AdamW error terms.
An optional WORKERS argument runs the independent row chunks in parallel.
History replay accepts --resume FILE and --save FILE to continue from
an existing checkpoint and publish a new one at the requested update.
The replay retains the AdamW state on a finer grid between updates.
For update 6,000, the script checks the full division table using the
weights at update 5,999, since the final learning rate is zero. Its
terminal grid uses at most 40 fractional bits.
The reported widths are integers in units of 2 to the negative BITS.
-/

open Transformer.Rotate90 Transformer.Rotate90.CapriMini
open Transformer.Grokking.FiniteRecovery.CapriMini

private structure ReplayFiles where
  resume : Option System.FilePath := none
  save : Option System.FilePath := none

private def readReplayFiles : List String → ReplayFiles → IO ReplayFiles
  | [], files => pure files
  | "--resume" :: name :: rest, files =>
    if files.resume.isSome then throw (IO.userError "expected at most one --resume file")
    else readReplayFiles rest {files with resume := some ⟨name⟩}
  | "--save" :: name :: rest, files =>
    if files.save.isSome then throw (IO.userError "expected at most one --save file")
    else readReplayFiles rest {files with save := some ⟨name⟩}
  | _, _ => throw (IO.userError "expected --resume FILE or --save FILE")

private def coordinates : List (Paired.Coordinate 6 8) :=
  let channels : List (Paired.Channel 6) :=
    (List.finRange 6).flatMap fun i => (List.finRange 2).map fun j => (i, j)
  let embedding : List (Paired.Coordinate 6 8) := (List.finRange 97).flatMap fun q => channels.map fun i => .inl (q, i)
  let ffn : List (Paired.Coordinate 6 8) := (List.finRange 8).flatMap fun layer =>
    channels.flatMap fun i => channels.map fun j => .inr (layer, i, j)
  embedding ++ ffn

private def initialBox (bits : Nat) : IO (Array (DyadicBounds bits)) := do
  let constants := initialWeightConstants 6 bits
  let mut weights := Array.mkEmpty 2316
  for pair in [0:2316 / 2] do
    let some (cosine, sine) := initialWeightPairBoundsWithConstants constants (bits + 16) 11 (2 * pair)
      | throw (IO.userError s!"initial weight pair {pair} failed its range test")
    weights := (weights.push cosine).push sine
  return weights

private def maxWidth {bits : Nat} (bounds : Array (DyadicBounds bits)) : Nat :=
  bounds.foldl (fun largest b => max largest (b.hi - b.lo).toNat) 0

private def probabilityWidth {bits : Nat} (probabilities : Vector (DyadicBounds bits) 97) :
    IO Nat := do
  let total := DyadicBounds.sum probabilities.get
  unless total.lo ≤ DyadicBounds.scaleAt bits && DyadicBounds.scaleAt bits ≤ total.hi do
    throw (IO.userError "sum of softmax bounds does not contain one")
  return maxWidth probabilities.toArray

private def softmaxExample (bits : Nat) : IO Nat := do
  let logits := Vector.ofFn fun i : Fin 97 => DyadicBounds.rational (-(i.val : Int)) 4 bits
  let some probabilities := softmaxBounds logits (bits / 4 + 32) 5
    | throw (IO.userError "softmax row failed its exponential range test")
  probabilityWidth probabilities

private def firstBatchWidth {bits : Nat} (weights : Array (DyadicBounds bits)) : IO Nat := do
  let some batch := firstBatch fullTraining 11 11
    | throw (IO.userError "seed-11 sampler failed")
  unless batch.length == batchSize do
    throw (IO.userError s!"expected {batchSize} training rows, got {batch.length}")
  let gain := DyadicBounds.rational 1 4 bits
  let W : Paired.Coordinate 6 8 → DyadicBounds bits := fun i => weights[Paired.coordinateOffset i]!
  let mut largest := 0
  for slot in batch do
    let (a, b) := Reference.operands slot
    let some p := rowProbabilityBounds W gain a b (bits / 4 + 32) 5
      | throw (IO.userError s!"training row {slot.val} failed its range test")
    largest := max largest (← probabilityWidth p)
  return largest

private def firstStepWidths {bits : Nat} (weights : Array (DyadicBounds bits)) : IO (Nat × Nat) := do
  let W : Paired.WeightBox 6 8 bits := fun i => weights[Paired.coordinateOffset i]!
  let some step := Transformer.Grokking.FiniteRecovery.CapriMini.firstStepBox W (bits / 4 + 32) 5
    | throw (IO.userError "first minibatch gradient failed its range checks")
  let mut maxGradient := 0
  let mut maxParameter := 0
  for i in coordinates do
    let g := step.gradient i
    let some w := step.weights i
      | throw (IO.userError s!"first update failed at parameter {Paired.coordinateOffset i}")
    maxGradient := max maxGradient (g.hi - g.lo).toNat
    maxParameter := max maxParameter (w.hi - w.lo).toNat
  return (maxGradient, maxParameter)

private def replayTerms (bits : Nat) : Nat := Id.run do
  let cutoff := 2 ^ (bits + 4)
  let mut factorial := 1
  for n in [1:bits + 2] do
    factorial := factorial * n
    if cutoff ≤ factorial then return n
  return bits + 1

private def batchGradientParallel {bits : Nat} (W : Paired.WeightBox 6 8 bits) (gain : DyadicBounds bits)
    (terms workers : Nat) (batch : List (Fin 9312)) : IO (Option (Paired.WeightBox 6 8 bits)) := do
  if batch.isEmpty then return none
  let parts := min workers batch.length
  let size := (batch.length + parts - 1) / parts
  let chunks := Paired.splitGradientRows size (parts - 1) batch
  let tasks ← chunks.mapM fun chunk => IO.asTask do
    if ← IO.checkCanceled then return none
    return Paired.packedGradientSumBounds W gain terms 5 chunk
  let results ← tasks.mapM fun task => IO.ofExcept task.get
  let some subtotals := results.mapM id | return none
  return some fun i =>
    let index := Paired.coordinateIndex i
    let sum := subtotals.foldr (fun box acc => DyadicBounds.add (box.get index) acc) (DyadicBounds.exact 0 bits)
    sum.divNat batch.length

private def runReplay {bits : Nat} (initial : ReplayState bits) (initialHistory : Option (HistoryReplayState bits))
    (first updates workers : Nat) (save : Option System.FilePath) : IO Unit := do
  let last := min updates 5999
  unless first ≤ last do
    throw (IO.userError s!"checkpoint at update {first} is ahead of the requested replay")
  let terms := replayTerms (bits + Paired.gradientGuardBits)
  let start ← IO.monoMsNow
  let mut state := initial
  let mut history := initialHistory
  for completed in [first:last] do
    let some (sampler, batch) := scheduledBatch fullTraining completed state.table state.sampler
      | throw (IO.userError s!"sampler failed on update {completed + 1}")
    let gradientStart ← IO.monoMsNow
    let gain := DyadicBounds.rational 1 4 bits
    let gradient ← if workers == 1 then
      pure (Paired.fineBatchGradientBounds state.weights gain terms 5 batch)
    else do
      let padded := Paired.guardGradientWeights state.weights
      batchGradientParallel padded.atCoordinate (gain.padPrecision Paired.gradientGuardBits)
        terms workers batch
    let some G := gradient
      | throw (IO.userError s!"gradient range check failed on update {completed + 1}")
    let packed := Vector.ofFn fun i => G (Paired.coordinateAt i)
    let G := Paired.PackedGradient.atCoordinate packed
    let optimizerStart ← IO.monoMsNow
    let result : Option (ReplayState bits × Option (HistoryReplayState bits)) := match history with
      | none => (replayGradientStep completed state sampler G).map fun R => (R, none)
      | some H => (replayHistoryGradientStep completed H sampler G).map fun R =>
        (HistoryReplayState.base R, some R)
    let some (next, nextHistory) := result
      | throw (IO.userError s!"optimizer range check failed on update {completed + 1}")
    let optimizerEnd ← IO.monoMsNow
    state := next
    history := nextHistory
    let width := state.optimizer.toArray.foldl
      (fun width entry =>
        let parameter : DyadicBounds bits := entry.parameter.trimPrecision
        max width (parameter.hi - parameter.lo).toNat) 0
    let elapsed := (← IO.monoMsNow) - start
    IO.println s!"Update {completed + 1}: maximum weight width {width} × 2^(-{bits}), elapsed {elapsed} ms, gradient {optimizerStart - gradientStart} ms, optimizer {optimizerEnd - optimizerStart} ms"
    (← IO.getStdout).flush
  if let some path := save then
    let some R := history | throw (IO.userError "checkpoint requires history replay")
    CapriMiniReplayCheckpoint.save path last R
    IO.println s!"Saved update {last} to {path}."
  if updates == 6000 then
    IO.println "Update 6000 has rate zero. Checking the weights enclosed at update 5999."
    let W := terminalCheckBox state.weights
    let terminal := Vector.ofFn fun i => W (Paired.coordinateAt i)
    let gain := DyadicBounds.rational 1 4 (terminalCheckBits bits)
    for slot in List.finRange 9312 do
      unless checkRow (fun i => terminal.get (Paired.coordinateIndex i)) gain 1 slot do
        throw (IO.userError s!"row {slot.val} failed the terminal logit-gap enclosure")
    IO.println "All 9,312 terminal rows have a positive enclosed logit gap."

def main (args : List String) : IO Unit := do
  let (arg, mode, updates, workers, files) ← match args with
    | [arg] => pure (arg, "", 0, 1, ({} : ReplayFiles))
    | [arg, "--first-batch"] => pure (arg, "--first-batch", 0, 1, {})
    | [arg, "--first-step"] => pure (arg, "--first-step", 0, 1, {})
    | arg :: mode :: text :: rest =>
      unless mode == "--replay" || mode == "--replay-history" do
        throw (IO.userError "expected --replay or --replay-history before UPDATES")
      let some n := text.toNat? | throw (IO.userError "expected a natural number for UPDATES")
      unless n ≤ 6000 do
        throw (IO.userError "expected an update count from 0 to 6000")
      let (workers, flags) := match rest with
        | count :: tail => if let some workers := count.toNat? then (workers, tail) else (1, rest)
        | [] => (1, [])
      unless 0 < workers do
        throw (IO.userError "expected a positive worker count")
      let files ← readReplayFiles flags {}
      if mode != "--replay-history" && (files.save.isSome || files.resume.isSome) then
        throw (IO.userError "checkpoints require --replay-history")
      pure (arg, mode, n, workers, files)
    | _ => throw (IO.userError
        "expected BITS [--first-batch | --first-step | (--replay | --replay-history) UPDATES [WORKERS] [--resume FILE] [--save FILE]]")
  let some bits := arg.toNat? | throw (IO.userError "expected a natural number for BITS")
  unless 24 ≤ bits do
    throw (IO.userError "expected at least 24 fractional bits")
  if let some path := files.save then
    if ← path.pathExists then
      throw (IO.userError s!"checkpoint already exists at {path}")
    if let some parent := path.parent then IO.FS.createDirAll parent
  if let some path := files.resume then
    let (first, R) ← CapriMiniReplayCheckpoint.load bits path
    IO.println s!"Resuming at update {first} from {path}."
    runReplay R.base (some R) first updates workers files.save
    return
  let weights ← initialBox bits
  let softmax ← softmaxExample bits
  IO.println s!"2,316 seed-11 initial weights: maximum width {maxWidth weights} × 2^(-{bits})"
  IO.println s!"97-class softmax row: maximum width {softmax} × 2^(-{bits})"
  if mode == "--first-batch" then
    let width ← firstBatchWidth weights
    IO.println s!"{batchSize} first-batch softmax rows: maximum width {width} × 2^(-{bits})"
  if mode == "--first-step" then
    let (gradientWidth, weightWidth) ← firstStepWidths weights
    IO.println s!"2,316 first-batch gradients: maximum width {gradientWidth} × 2^(-{bits})"
    IO.println s!"2,316 weights after one AdamW update: maximum width {weightWidth} × 2^(-{bits})"
  if mode == "--replay" || mode == "--replay-history" then
    let W : Paired.WeightBox 6 8 bits := fun i => weights[Paired.coordinateOffset i]!
    let some initial := replayStart W | throw (IO.userError "seed-11 replay initialization failed")
    let history := if mode == "--replay-history" then some (replayHistoryStart initial) else none
    runReplay initial history 0 updates workers files.save
