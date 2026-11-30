module

public import Transformer.Rotate90.CapriMini.BlockAdjointCoefficientBounds
public import Transformer.Rotate90.CapriMini.BlockCotangentBounds

/-!
# Stage the dyadic capri-mini stack adjoint

The stack uses the same forward frames and signed transports for all
coordinates. The recurrence exposes the calculation for one reverse
block so a proof can replace earlier and later results with checked data.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

variable {pairs : ℕ+} {bits : ℕ} {I : Type*} [DecidableEq I]

structure BoundStackAdjoint (pairs : ℕ+) (bits : ℕ) (I : Type*) where
  input : BoundVector pairs bits
  matrices : I → BoundMatrix pairs bits
  last : NormFrame pairs bits
  output : BoundVector pairs bits
  coefficients : BlockCoefficientColumns pairs bits
  inverse : DyadicBounds bits
  reference : Option (BoundAdjointReference pairs bits)

def BoundStackAdjoint.prepend (later : BoundStackAdjoint pairs bits I) (gain : DyadicBounds bits)
    (A : BoundMatrix pairs bits) (D : BoundForwardDifference pairs bits) (F : BlockFrame pairs bits)
    (shift : Option (BoundForwardDifference pairs bits × BlockTransportBounds pairs bits))
    (t : I) (tailEmpty : Bool) : BoundStackAdjoint pairs bits I :=
  let reference := shift.bind fun s => later.reference.map (·.throughBlock s.2)
  let here := blockCotangentBounds gain A D F later.input reference
  let projection := blockInputProjectionBounds gain A F
  let localInput := projection.scaledApply F.inputNorm.inverse later.input
  let coefficients := if tailEmpty then projection else projection.mul later.coefficients
  let factor := F.inputNorm.inverse.mul later.inverse
  let composedInput := coefficients.scaledApply factor later.output
  ⟨(here.input.intersect localInput).intersect composedInput, (fun s i j =>
    (later.matrices s i j).add (if s = t then here.weights i j else .exact 0 bits)),
    later.last, later.output, coefficients, factor, here.reference⟩

def stackAdjointBoundsWithOutput {P : Type*} (gain : DyadicBounds bits) (A : I → BoundMatrix pairs bits)
    (finish : BoundForwardDifference pairs bits → NormFrame pairs bits →
      Option (BoundVector pairs bits × Option (BoundAdjointReference pairs bits) × P)) :
    List I → BoundForwardDifference pairs bits → Option (BoundStackAdjoint pairs bits I × P)
  | [], D => (refinedNormFrame D.input).bind fun F =>
    (finish D F).map fun (U, reference, output) =>
      (⟨U, fun _ _ _ => .exact 0 bits, F, U, .identity pairs bits, .exact 1 bits, reference⟩, output)
  | t :: ts, D =>
    (blockFrame (A t) D.input).bind fun F =>
      let shift := D.advanceWithTransport gain (A t) F
      let next := (shift.map Prod.fst).getD (BoundForwardDifference.start (blockFrameOutput gain F))
      (stackAdjointBoundsWithOutput gain A finish ts next).map fun (later, output) =>
        (later.prepend gain (A t) D F shift t ts.isEmpty, output)

theorem stackAdjointBoundsWithOutput_nil_of_stages {P : Type*} {gain : DyadicBounds bits}
    {A : I → BoundMatrix pairs bits}
    {finish : BoundForwardDifference pairs bits → NormFrame pairs bits →
      Option (BoundVector pairs bits × Option (BoundAdjointReference pairs bits) × P)}
    {D : BoundForwardDifference pairs bits} {F : NormFrame pairs bits}
    {U : BoundVector pairs bits} {reference : Option (BoundAdjointReference pairs bits)} {output : P}
    (hFrame : refinedNormFrame D.input = some F) (hFinish : finish D F = some (U, reference, output)) :
    stackAdjointBoundsWithOutput gain A finish [] D =
      some (⟨U, fun _ _ _ => .exact 0 bits, F, U, .identity pairs bits, .exact 1 bits, reference⟩, output) := by
  simp only [stackAdjointBoundsWithOutput, hFrame, Option.bind_some, hFinish, Option.map_some]

/-- Check the forward frame and signed transport of one layer, then use the
already verified adjoint of the suffix to calculate its reverse step. -/
theorem stackAdjointBoundsWithOutput_cons_of_stages {P : Type*} {gain : DyadicBounds bits}
    {A : I → BoundMatrix pairs bits}
    {finish : BoundForwardDifference pairs bits → NormFrame pairs bits →
      Option (BoundVector pairs bits × Option (BoundAdjointReference pairs bits) × P)}
    {t : I} {ts : List I} {D next : BoundForwardDifference pairs bits} {F : BlockFrame pairs bits}
    {shift : Option (BoundForwardDifference pairs bits × BlockTransportBounds pairs bits)}
    (hFrame : blockFrame (A t) D.input = some F)
    (hShift : D.advanceWithTransport gain (A t) F = shift)
    (hNext : (shift.map Prod.fst).getD (BoundForwardDifference.start (blockFrameOutput gain F)) = next) :
    stackAdjointBoundsWithOutput gain A finish (t :: ts) D =
      (stackAdjointBoundsWithOutput gain A finish ts next).map fun (later, p) =>
        (later.prepend gain (A t) D F shift t ts.isEmpty, p) := by
  simp only [stackAdjointBoundsWithOutput, hFrame, Option.bind_some, hShift, hNext]

def stackAdjointBounds (gain : DyadicBounds bits) (A : I → BoundMatrix pairs bits)
    (finish : NormFrame pairs bits → BoundVector pairs bits) (layers : List I) (X : BoundVector pairs bits) :
    Option (BoundStackAdjoint pairs bits I) :=
  (stackAdjointBoundsWithOutput gain A (fun _ F => some (finish F, none, ())) layers
    (BoundForwardDifference.start X)).map Prod.fst

end Transformer.Rotate90.CapriMini.Paired
