import CapriMiniNumerical.Training

open CapriMiniNumerical

private def check : IO Unit := do
  let (train, heldout) := split 17
  unless train.size == 4656 && heldout.size == 4656 && divisionTable.size == 9312 do
    throw (IO.userError "incorrect division table or split size")
  unless divisionTable.all (fun r => r.denominator * r.target % vocabulary == r.numerator) do
    throw (IO.userError "incorrect modular quotient")
  -- Reference rows from data.rs at the same seed, including the next epoch.
  unless train[0]! == ⟨0, 18, 0⟩ && heldout[0]! == ⟨81, 65, 49⟩ do
    throw (IO.userError "split disagrees with the Rust reference")
  let mut sampler := Sampler.initial 17 train
  for i in [0:11] do
    let (next, batch) := sampler.batch
    sampler := next
    let expected := match i with
      | 0 => some (512, Row.mk 76 49 55)
      | 9 => some (48, Row.mk 57 32 23)
      | 10 => some (512, Row.mk 31 75 3)
      | _ => none
    if let some (size, row) := expected then
      unless batch.size == size && batch[0]! == row do
        throw (IO.userError s!"batch {i} disagrees with the Rust reference")
  let w := initialWeights 17
  unless w.size == 2316 && rate 6000 120 == peakRate && rate 6000 4800 == peakRate &&
      rate 6000 6000 == 0 do
    throw (IO.userError "incorrect parameter count or learning-rate boundary")
  let rows := #[⟨17, 17, 1⟩, ⟨1, 2, 49⟩]
  let (gradient, loss) := batchGradient w rows
  let h := 1e-5
  let coordinates := #[width, 2 * width + 1, 17 * width, 17 * width + 1,
    49 * width + 2, 96 * width + 3, matrixOffset 0, matrixOffset 3 + 54,
    matrixOffset 7 + 143]
  for i in coordinates do
    let score (p : FloatArray) : Float :=
      (rows.foldl (fun total row => total + rowLoss (logits p (forward p row).hidden) row.target)
        0) / rows.size.toFloat
    let central := (score (w.set! i (w[i]! + h)) - score (w.set! i (w[i]! - h))) / (2 * h)
    let derivative := gradient[i]! / rows.size.toFloat
    unless (central - derivative).abs ≤ 1e-6 do
      throw (IO.userError s!"gradient mismatch at {i}: {derivative} versus {central}")
  IO.println s!"checked the data, WSD boundaries and {coordinates.size} gradient coordinates (loss {loss})"

/-- Little-endian binary64 parameters in compact embedding-then-FFN order. -/
private def checkpoint (w : FloatArray) : ByteArray := Id.run do
  let mut bytes := ByteArray.emptyWithCapacity (8 * w.size)
  for i in [0:w.size] do
    let word := w[i]!.toBits
    for byte in [0:8] do
      bytes := bytes.push ((word >>> (8 * byte).toUInt64).toUInt8)
  return bytes

private def record (curve : IO.FS.Handle) (step : Nat) (learningRate : Float)
    (batchLoss : String) (started : Nat) (result : Evaluation) : IO Unit := do
  let elapsed := (← IO.monoMsNow) - started
  let line := s!"{step},{learningRate},{batchLoss},{result.correct},{result.loss},{result.minMargin},{elapsed}"
  curve.putStrLn line
  curve.flush
  IO.println s!"step {step}: held-out {result.correct}/{half}, loss {result.loss}, margin {result.minMargin}, {elapsed} ms"

private def train (directory : System.FilePath) (seed : UInt32) (budget every : Nat) : IO Unit := do
  if (← directory.pathExists) then
    throw (IO.userError s!"output path already exists: {directory}")
  IO.FS.createDirAll directory
  let curve ← IO.FS.Handle.mk (directory / "curve.csv") .write
  curve.putStrLn "step,lr,batch_loss,heldout_correct,heldout_loss,heldout_min_margin,elapsed_ms"
  let started ← IO.monoMsNow
  let (trainRows, heldout) := split seed
  let mut sampler := Sampler.initial seed trainRows
  let mut optimizer := AdamW.initial seed
  record curve 0 0 "" started (evaluate optimizer.weights heldout)
  for completed in [0:budget] do
    let step := completed + 1
    let (next, rows) := sampler.batch
    sampler := next
    let (gradient, loss) := batchGradient optimizer.weights rows
    if loss.isNaN || loss.isInf then
      throw (IO.userError s!"nonfinite loss at step {step}")
    let learningRate := rate budget step
    optimizer := optimizer.step gradient rows.size learningRate
    if step % every == 0 || step == budget then
      let result := evaluate optimizer.weights heldout
      if result.loss.isNaN || result.loss.isInf then
        throw (IO.userError s!"nonfinite evaluation at step {step}")
      record curve step learningRate (toString loss) started result
  let training := evaluate optimizer.weights trainRows
  let tested := evaluate optimizer.weights heldout
  let report := s!"seed={seed}\nwidth={width}\ndepth={depth}\nupdates={budget}\nscore_every={every}\n" ++
    s!"train_correct={training.correct}\nheldout_correct={tested.correct}\n" ++
    s!"train_min_margin={training.minMargin}\nheldout_min_margin={tested.minMargin}\n" ++
    s!"train_worst={repr training.worst}\nheldout_worst={repr tested.worst}\n"
  IO.FS.writeBinFile (directory / "terminal.f64") (checkpoint optimizer.weights)
  IO.FS.writeFile (directory / "terminal.txt") report
  IO.print report

private def parseNat (name s : String) : IO Nat :=
  match s.toNat? with
  | some n => pure n
  | none => throw (IO.userError s!"expected a natural number for {name}: {s}")

def main (args : List String) : IO Unit := do
  if args == ["--check"] then
    check
  else if args.length ≤ 4 then
    let seed ← parseNat "seed" (args[1]?.getD "11")
    let budget ← parseNat "updates" (args[2]?.getD "6000")
    let every ← parseNat "score interval" (args[3]?.getD "100")
    unless seed < 2^32 && 0 < budget && 0 < every do
      throw (IO.userError "expected a UInt32 seed, positive budget and positive scoring interval")
    let directory := args[0]?.getD s!"../runs/capri-mini-lean-w12x8-seed{seed}-cap{budget}"
    train directory seed.toUInt32 budget every
  else
    throw (IO.userError "usage: capri-train --check | [OUT [SEED [UPDATES [SCORE_EVERY]]]]")
