module

public import Transformer.Rotate90.CapriMini.BlockAdjointCoefficientBounds
public import Transformer.Rotate90.CapriMini.ForwardDifferenceBounds
public import Transformer.Rotate90.CapriMini.StackAdjoint

/-!
# Carry dyadic enclosures through the layer adjoints

The reverse recursion composes the signed input matrices while keeping
their common inverse RMS scale separate. Each update intersects the
composed estimate with enclosures evaluated locally at that block.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

open Landscape.Neural

variable {pairs : ℕ+} {bits : ℕ} {I : Type*} [DecidableEq I]

structure BoundStackAdjoint (pairs : ℕ+) (bits : ℕ) (I : Type*) where
  input : BoundVector pairs bits
  matrices : I → BoundMatrix pairs bits
  last : NormFrame pairs bits
  output : BoundVector pairs bits
  coefficients : BlockCoefficientColumns pairs bits
  inverse : DyadicBounds bits

def BoundStackAdjoint.Encloses (R : BoundStackAdjoint pairs bits I)
    (r : StackAdjoint (Channel pairs) I) (x : Channel pairs → ℝ) : Prop :=
  R.input.Encloses r.input ∧ (∀ t, (R.matrices t).Encloses (r.matrices t)) ∧ R.last.Encloses x

def stackAdjointBoundsWithOutput {P : Type*} (gain : DyadicBounds bits) (A : I → BoundMatrix pairs bits)
    (finish : BoundForwardDifference pairs bits → NormFrame pairs bits → Option (BoundVector pairs bits × P)) :
    List I → BoundForwardDifference pairs bits → Option (BoundStackAdjoint pairs bits I × P)
  | [], D => (refinedNormFrame D.input).bind fun F =>
    (finish D F).map fun (U, output) =>
      (⟨U, fun _ _ _ => .exact 0 bits, F, U, .identity pairs bits, .exact 1 bits⟩, output)
  | t :: ts, D =>
    (blockFrame (A t) D.input).bind fun F =>
      (stackAdjointBoundsWithOutput gain A finish ts (D.advanceOrReset gain (A t) F)).map fun (later, output) =>
        let here := blockFrameAdjoint gain (A t) F later.input
        let projection := blockInputProjectionBounds gain (A t) F
        let localInput := projection.scaledApply F.inputNorm.inverse later.input
        let coefficients := if ts.isEmpty then projection else projection.mul later.coefficients
        let factor := F.inputNorm.inverse.mul later.inverse
        let composedInput := coefficients.scaledApply factor later.output
        (⟨(here.input.intersect localInput).intersect composedInput, (fun s i j =>
          (later.matrices s i j).add (if s = t then
            (here.normalized.get i).mul (here.preactivation.get j) else .exact 0 bits)),
          later.last, later.output, coefficients, factor⟩, output)

def stackAdjointBounds (gain : DyadicBounds bits) (A : I → BoundMatrix pairs bits)
    (finish : NormFrame pairs bits → BoundVector pairs bits) (layers : List I) (X : BoundVector pairs bits) :
    Option (BoundStackAdjoint pairs bits I) :=
  (stackAdjointBoundsWithOutput gain A (fun _ F => some (finish F, ())) layers
    (BoundForwardDifference.start X)).map Prod.fst

private theorem stackAdjointBounds_transfer_sound {P : Type*} {gain : DyadicBounds bits} {α : ℝ}
    {A : I → BoundMatrix pairs bits} {M : I → Channel pairs → Channel pairs → ℝ}
    {finish : BoundForwardDifference pairs bits → NormFrame pairs bits → Option (BoundVector pairs bits × P)}
    {f : (Channel pairs → ℝ) → Channel pairs → ℝ}
    {valid : (Channel pairs → ℝ) → P → Prop}
    (hα : gain.Holds α) (hA : ∀ t, (A t).Encloses (M t))
    (hf : ∀ D F x {U p}, D.Encloses x → F.Encloses x → finish D F = some (U, p) →
      U.Encloses (f x) ∧ valid x p)
    (layers : List I)
    {D : BoundForwardDifference pairs bits} {x : Channel pairs → ℝ}
    {R : BoundStackAdjoint pairs bits I} {p : P}
    (hD : D.Encloses x) (h : stackAdjointBoundsWithOutput gain A finish layers D = some (R, p)) :
    let final := Scale.stack epsilon α (layers.map M) x
    let transfer := stackInputTransfer α M layers x
    R.Encloses (stackAdjoint α M f layers x) final ∧ R.output.Encloses (f final) ∧
      R.coefficients.Encloses transfer.2 ∧ R.inverse.Holds transfer.1 ∧ valid final p := by
  induction layers generalizing D x R p with
  | nil =>
    cases hn : refinedNormFrame D.input with
    | none => simp [stackAdjointBoundsWithOutput, hn] at h
    | some F =>
      cases hOut : finish D F with
      | none => simp [stackAdjointBoundsWithOutput, hn, hOut] at h
      | some Fin =>
        rcases Fin with ⟨U, p₀⟩
        simp only [stackAdjointBoundsWithOutput, hn, Option.bind_some, hOut, Option.map_some,
          Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, rfl⟩ := h
        have hz := refinedNormFrame_sound hD.1 hn
        obtain ⟨hu, hv⟩ := hf D F x hD hz hOut
        exact ⟨⟨hu, fun _ _ _ => by
          simpa only [stackAdjoint, Int.cast_zero] using DyadicBounds.exact_sound 0 bits, hz⟩,
          hu, BlockCoefficientColumns.identity_sound pairs bits, by
            simpa only [stackInputTransfer, Int.cast_one] using DyadicBounds.exact_sound 1 bits, hv⟩
  | cons t ts ih =>
    cases hF : blockFrame (A t) D.input with
    | none => simp [stackAdjointBoundsWithOutput, hF] at h
    | some F =>
      cases hR : stackAdjointBoundsWithOutput gain A finish ts (D.advanceOrReset gain (A t) F) with
      | none => simp [stackAdjointBoundsWithOutput, hF, hR] at h
      | some result =>
        rcases result with ⟨later, p₀⟩
        simp only [stackAdjointBoundsWithOutput, hF, Option.bind_some, hR, Option.map_some,
          Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, rfl⟩ := h
        have hF' := blockFrame_sound (hA t) hD.1 hF
        obtain ⟨hLater, hOutput, hCoefficients, hInverse, hv⟩ :=
          ih (BoundForwardDifference.advanceOrReset_sound hD hα (hA t) hF') hR
        have hHere := blockFrameAdjoint_sound hα (hA t) hF' hLater.1
        have hProjection := blockInputProjectionBounds_sound hα (hA t) hF'
        let P := blockInputProjectionBounds gain (A t) F
        let next := Scale.block epsilon α (M t) x
        let T := stackInputTransfer α M ts next
        have hProduct : (if ts.isEmpty then P else P.mul later.coefficients).Encloses
            (blockInputProjection α (M t) x * T.2) := by
          cases ts with
          | nil => simpa only [List.isEmpty_nil, ite_true, T, stackInputTransfer, mul_one] using hProjection
          | cons s ss => simpa only [List.isEmpty_cons, Bool.false_eq_true, ite_false] using
              BlockCoefficientColumns.mul_sound hProjection hCoefficients
        have hFactor := DyadicBounds.mul_sound hF'.1.2 hInverse
        have hLocal := BlockCoefficientColumns.scaledApply_sound hProjection hF'.1.2 hLater.1
        have hWhole := BlockCoefficientColumns.scaledApply_sound hProduct hFactor hOutput
        have hTight := BoundVector.intersect_sound hHere.1 (fun i => by
          rw [blockAdjoint_input_mulVec]
          exact hLocal i)
        have hComposed : ((if ts.isEmpty then P else P.mul later.coefficients).scaledApply
            (F.inputNorm.inverse.mul later.inverse) later.output).Encloses
            (stackAdjoint α M f (t :: ts) x).input := fun i => by
          rw [stackAdjoint_input_mulVec]
          exact hWhole i
        have hInput := BoundVector.intersect_sound hTight hComposed
        refine ⟨⟨hInput, fun s i j => ?_, hLater.2.2⟩, hOutput, hProduct, hFactor, hv⟩
        apply DyadicBounds.add_sound (hLater.2.1 s i j)
        by_cases he : s = t
        · simpa only [he, ite_true] using DyadicBounds.mul_sound (hHere.2.1 i) (hHere.2.2 j)
        · simpa only [he, ite_false, Int.cast_zero] using DyadicBounds.exact_sound 0 bits

theorem stackAdjointBoundsWithOutput_sound {P : Type*} {gain : DyadicBounds bits} {α : ℝ}
    {A : I → BoundMatrix pairs bits} {M : I → Channel pairs → Channel pairs → ℝ}
    {finish : BoundForwardDifference pairs bits → NormFrame pairs bits → Option (BoundVector pairs bits × P)}
    {f : (Channel pairs → ℝ) → Channel pairs → ℝ}
    {valid : (Channel pairs → ℝ) → P → Prop}
    (hα : gain.Holds α) (hA : ∀ t, (A t).Encloses (M t))
    (hf : ∀ D F x {U p}, D.Encloses x → F.Encloses x → finish D F = some (U, p) →
      U.Encloses (f x) ∧ valid x p)
    (layers : List I)
    {X : BoundVector pairs bits} {x : Channel pairs → ℝ}
    {R : BoundStackAdjoint pairs bits I} {p : P}
    (hX : X.Encloses x)
    (h : stackAdjointBoundsWithOutput gain A finish layers (BoundForwardDifference.start X) = some (R, p)) :
    let final := Scale.stack epsilon α (layers.map M) x
    R.Encloses (stackAdjoint α M f layers x) final ∧ valid final p :=
  let hR := stackAdjointBounds_transfer_sound hα hA hf layers (BoundForwardDifference.start_sound hX) h
  ⟨hR.1, hR.2.2.2.2⟩

theorem stackAdjointBounds_sound {gain : DyadicBounds bits} {α : ℝ}
    {A : I → BoundMatrix pairs bits} {M : I → Channel pairs → Channel pairs → ℝ}
    {finish : NormFrame pairs bits → BoundVector pairs bits}
    {f : (Channel pairs → ℝ) → Channel pairs → ℝ}
    (hα : gain.Holds α) (hA : ∀ t, (A t).Encloses (M t))
    (hf : ∀ F x, F.Encloses x → (finish F).Encloses (f x)) (layers : List I)
    {X : BoundVector pairs bits} {x : Channel pairs → ℝ}
    {R : BoundStackAdjoint pairs bits I}
    (hX : X.Encloses x) (h : stackAdjointBounds gain A finish layers X = some R) :
    R.Encloses (stackAdjoint α M f layers x) (Scale.stack epsilon α (layers.map M) x) := by
  let done := stackAdjointBoundsWithOutput gain A (fun _ F => some (finish F, ())) layers
    (BoundForwardDifference.start X)
  change done.map Prod.fst = some R at h
  cases hd : done with
  | none => simp [hd] at h
  | some output =>
    rcases output with ⟨S, p⟩
    simp only [hd, Option.map_some, Option.some.injEq] at h
    subst R
    refine (stackAdjointBoundsWithOutput_sound (valid := fun _ _ => True) hα hA ?_ layers hX hd).1
    intro D F x U p hD hF hp
    have hU := congrArg Prod.fst (Option.some.inj hp)
    change finish F = U at hU
    rw [← hU]
    exact ⟨hf F x hF, trivial⟩

end Transformer.Rotate90.CapriMini.Paired
