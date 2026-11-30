module

public import Transformer.Rotate90.CapriMini.ChunkedGradientBounds
public import Transformer.Rotate90.CapriMini.CoordinateGrid

/-!
# Stream W12 × 8 gradient intervals through a packed accumulator

Materialize the coordinate sum after each row so evaluating the next
row does not retain the preceding row's forward and adjoint frames.
Addition on the dyadic grid is exact, so the result is unchanged by
the order in which the row sums are accumulated.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

variable {bits : ℕ}

abbrev PackedGradient (bits : ℕ) := Vector (DyadicBounds bits) 2316

def PackedGradient.atCoordinate (G : PackedGradient bits) : WeightBox 6 8 bits :=
  fun i => G.get (coordinateIndex i)

def PackedGradient.addRow (acc : PackedGradient bits) (row : WeightBox 6 8 bits) :
    PackedGradient bits :=
  Vector.ofFn fun i => (acc.get i).add (row (coordinateAt i))

theorem PackedGradient.addRow_atCoordinate (acc : PackedGradient bits)
    (row : WeightBox 6 8 bits) (i : Coordinate 6 8) :
    (acc.addRow row).atCoordinate i = (acc.atCoordinate i).add (row i) := by
  rw [atCoordinate, addRow, Vector.get_ofFn, coordinateAt_index]
  rfl
def packedGradientSumFrom (evaluate : Fin 9312 → Option (WeightBox 6 8 bits)) :
    List (Fin 9312) → PackedGradient bits → Option (PackedGradient bits)
  | [], acc => some acc
  | slot :: rest, acc =>
    match evaluate slot with
    | none => none
    | some row => packedGradientSumFrom evaluate rest (acc.addRow row)

private def gradientSumFrom (evaluate : Fin 9312 → Option (WeightBox 6 8 bits)) :
    List (Fin 9312) → Option (WeightBox 6 8 bits)
  | [] => some (fun _ => .exact 0 bits)
  | slot :: rest => (evaluate slot).bind fun row =>
    (gradientSumFrom evaluate rest).map fun total i => (row i).add (total i)

private theorem gradientSumFrom_eval (W : WeightBox 6 8 bits) (gain : DyadicBounds bits)
    (terms halvings : ℕ) (batch : List (Fin 9312)) :
    gradientSumFrom (rowGradientBounds W gain terms halvings) batch =
      gradientSumBounds W gain terms halvings batch := by
  induction batch with
  | nil => rfl
  | cons slot rest ih => simp only [gradientSumFrom, gradientSumBounds, ih]

private theorem packedGradientSumFrom_eq (evaluate : Fin 9312 → Option (WeightBox 6 8 bits))
    (batch : List (Fin 9312)) (acc : PackedGradient bits) :
    (packedGradientSumFrom evaluate batch acc).map PackedGradient.atCoordinate =
      (gradientSumFrom evaluate batch).map (fun sum i => (acc.atCoordinate i).add (sum i)) := by
  induction batch generalizing acc with
  | nil =>
    simp only [packedGradientSumFrom, gradientSumFrom, Option.map_some, Option.some.injEq]
    funext i
    cases acc.atCoordinate i
    simp [DyadicBounds.add, DyadicBounds.exact]
  | cons slot batch ih =>
    simp only [packedGradientSumFrom, gradientSumFrom]
    cases evaluate slot with
    | none => rfl
    | some row =>
      rw [ih, Option.bind_some]
      cases gradientSumFrom evaluate batch with
      | none => simp only [Option.map_none]
      | some G =>
        simp only [Option.map_some, Option.some.injEq]
        funext i
        rw [PackedGradient.addRow_atCoordinate]
        simp only [DyadicBounds.add, Int.add_assoc]

/-- Evaluate a chunk using one live row and one packed running sum. -/
def packedGradientSumBounds (W : WeightBox 6 8 bits) (gain : DyadicBounds bits)
    (terms halvings : ℕ) (batch : List (Fin 9312)) : Option (PackedGradient bits) :=
  packedGradientSumFrom (rowGradientBounds W gain terms halvings) batch (Vector.replicate 2316 (.exact 0 bits))

theorem packedGradientSumBounds_eq (W : WeightBox 6 8 bits) (gain : DyadicBounds bits)
    (terms halvings : ℕ) (batch : List (Fin 9312)) :
    (packedGradientSumBounds W gain terms halvings batch).map PackedGradient.atCoordinate =
      gradientSumBounds W gain terms halvings batch := by
  rw [packedGradientSumBounds, packedGradientSumFrom_eq, gradientSumFrom_eval]
  cases h : gradientSumBounds W gain terms halvings batch with
  | none => rfl
  | some G =>
    simp only [Option.map_some, Option.some.injEq]
    funext i
    simp only [PackedGradient.atCoordinate, Vector.get_replicate]
    cases G i
    simp [DyadicBounds.add, DyadicBounds.exact]

def packedBatchGradientBounds (W : WeightBox 6 8 bits) (gain : DyadicBounds bits)
    (terms halvings : ℕ) (batch : List (Fin 9312)) : Option (WeightBox 6 8 bits) :=
  if batch.isEmpty then none else
    (packedGradientSumBounds W gain terms halvings batch).map
      fun G i => (G.atCoordinate i).divNat batch.length

theorem packedBatchGradientBounds_eq (W : WeightBox 6 8 bits) (gain : DyadicBounds bits)
    (terms halvings : ℕ) (batch : List (Fin 9312)) :
    packedBatchGradientBounds W gain terms halvings batch =
      batchGradientBounds W gain terms halvings batch := by
  rw [packedBatchGradientBounds, batchGradientBounds, ← packedGradientSumBounds_eq W gain terms halvings batch]
  cases packedGradientSumBounds W gain terms halvings batch <;> rfl

def gradientGuardBits : ℕ := 16

/-- Pack the original box on a finer grid without widening any coordinate. -/
def guardGradientWeights (W : WeightBox 6 8 bits) : PackedGradient (bits + gradientGuardBits) :=
  Vector.ofFn fun i => (W (coordinateAt i)).padPrecision gradientGuardBits

theorem guardGradientWeights_sound {W : WeightBox 6 8 bits} {w : Weights 6 8}
    (hW : W.Encloses w) : (guardGradientWeights W).atCoordinate.Encloses w := by
  intro i
  rw [guardGradientWeights, PackedGradient.atCoordinate, Vector.get_ofFn, coordinateAt_index]
  exact DyadicBounds.padPrecision_sound (hW i) gradientGuardBits

def fineBatchGradientBounds (W : WeightBox 6 8 bits) (gain : DyadicBounds bits)
    (terms halvings : ℕ) (batch : List (Fin 9312)) :
    Option (WeightBox 6 8 (bits + gradientGuardBits)) :=
  packedBatchGradientBounds (guardGradientWeights W).atCoordinate (gain.padPrecision gradientGuardBits)
    terms halvings batch

theorem fineBatchGradientBounds_sound {W : WeightBox 6 8 bits} {w : Weights 6 8}
    {gain : DyadicBounds bits} {terms halvings : ℕ} {batch : List (Fin 9312)}
    {G : WeightBox 6 8 (bits + gradientGuardBits)} (hW : W.Encloses w) (hg : gain.Holds (residualGain 8))
    (h : fineBatchGradientBounds W gain terms halvings batch = some G) :
    G.Encloses (batchGradient batch w) := by
  simp only [fineBatchGradientBounds, packedBatchGradientBounds_eq] at h
  exact batchGradientBounds_sound (guardGradientWeights_sound hW)
    (DyadicBounds.padPrecision_sound hg gradientGuardBits) h

/-- Round only after summing and averaging the rows on the guarded grid. -/
def guardedBatchGradientBounds (W : WeightBox 6 8 bits) (gain : DyadicBounds bits)
    (terms halvings : ℕ) (batch : List (Fin 9312)) : Option (WeightBox 6 8 bits) :=
  (fineBatchGradientBounds W gain terms halvings batch).map fun G i => (G i).trimPrecision

theorem guardedBatchGradientBounds_sound {W : WeightBox 6 8 bits} {w : Weights 6 8}
    {gain : DyadicBounds bits} {terms halvings : ℕ} {batch : List (Fin 9312)}
    {G : WeightBox 6 8 bits} (hW : W.Encloses w) (hg : gain.Holds (residualGain 8))
    (h : guardedBatchGradientBounds W gain terms halvings batch = some G) :
    G.Encloses (batchGradient batch w) := by
  cases hFine : fineBatchGradientBounds W gain terms halvings batch with
  | none => simp [guardedBatchGradientBounds, hFine] at h
  | some fine =>
    simp only [guardedBatchGradientBounds, hFine, Option.map_some, Option.some.injEq] at h
    subst G
    have hG := fineBatchGradientBounds_sound hW hg hFine
    exact fun i => DyadicBounds.trimPrecision_sound (hG i)

end Transformer.Rotate90.CapriMini.Paired
