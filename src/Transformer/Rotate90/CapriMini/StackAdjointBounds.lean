module

public import Transformer.Rotate90.CapriMini.BlockAdjointCoefficientBounds
public import Transformer.Rotate90.CapriMini.BlockCotangentBounds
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
  reference : Option (BoundAdjointReference pairs bits)

def BoundStackAdjoint.Encloses (R : BoundStackAdjoint pairs bits I)
    (r : StackAdjoint (Channel pairs) I) (x : Channel pairs → ℝ) : Prop :=
  R.input.Encloses r.input ∧ (∀ t, (R.matrices t).Encloses (r.matrices t)) ∧ R.last.Encloses x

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
        let reference := shift.bind fun s => later.reference.map (·.throughBlock s.2)
        let here := blockCotangentBounds gain (A t) D F later.input reference
        let projection := blockInputProjectionBounds gain (A t) F
        let localInput := projection.scaledApply F.inputNorm.inverse later.input
        let coefficients := if ts.isEmpty then projection else projection.mul later.coefficients
        let factor := F.inputNorm.inverse.mul later.inverse
        let composedInput := coefficients.scaledApply factor later.output
        (⟨(here.input.intersect localInput).intersect composedInput, (fun s i j =>
          (later.matrices s i j).add (if s = t then
            here.weights i j else .exact 0 bits)), later.last, later.output, coefficients, factor, here.reference⟩, output)

def stackAdjointBounds (gain : DyadicBounds bits) (A : I → BoundMatrix pairs bits)
    (finish : NormFrame pairs bits → BoundVector pairs bits) (layers : List I) (X : BoundVector pairs bits) :
    Option (BoundStackAdjoint pairs bits I) :=
  (stackAdjointBoundsWithOutput gain A (fun _ F => some (finish F, none, ())) layers
    (BoundForwardDifference.start X)).map Prod.fst

private theorem stackAdjointBounds_transfer_sound {P : Type*} {gain : DyadicBounds bits} {α : ℝ}
    {A : I → BoundMatrix pairs bits} {M : I → Channel pairs → Channel pairs → ℝ}
    {finish : BoundForwardDifference pairs bits → NormFrame pairs bits →
      Option (BoundVector pairs bits × Option (BoundAdjointReference pairs bits) × P)}
    {f f₀ : (Channel pairs → ℝ) → Channel pairs → ℝ}
    {valid : (Channel pairs → ℝ) → P → Prop}
    (hα : gain.Holds α) (hA : ∀ t, (A t).Encloses (M t))
    (hf : ∀ D F x c {U V p}, D.EnclosesAt x c → F.Encloses x → finish D F = some (U, V, p) →
      U.Encloses (f x) ∧ (∀ U₀, V = some U₀ → U₀.Encloses (x - c) (f x) (f₀ c)) ∧ valid x p)
    (layers : List I)
    {D : BoundForwardDifference pairs bits} {x c : Channel pairs → ℝ}
    {R : BoundStackAdjoint pairs bits I} {p : P}
    (hD : D.EnclosesAt x c) (h : stackAdjointBoundsWithOutput gain A finish layers D = some (R, p)) :
    let final := Scale.stack epsilon α (layers.map M) x
    let transfer := stackInputTransfer α M layers x
    R.Encloses (stackAdjoint α M f layers x) final ∧ R.output.Encloses (f final) ∧
      R.coefficients.Encloses transfer.2 ∧ R.inverse.Holds transfer.1 ∧ valid final p ∧
      ∀ U₀, R.reference = some U₀ → U₀.Encloses (x - c) (stackAdjoint α M f layers x).input
        (stackAdjoint α (fun t => midpointMatrix (A t)) f₀ layers c).input := by
  induction layers generalizing D x c R p with
  | nil =>
    cases hn : refinedNormFrame D.input with
    | none => simp [stackAdjointBoundsWithOutput, hn] at h
    | some F =>
      cases hOut : finish D F with
      | none => simp [stackAdjointBoundsWithOutput, hn, hOut] at h
      | some Fin =>
        rcases Fin with ⟨U, V, p₀⟩
        simp only [stackAdjointBoundsWithOutput, hn, Option.bind_some, hOut, Option.map_some,
          Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, rfl⟩ := h
        have hz := refinedNormFrame_sound hD.1 hn
        obtain ⟨hu, href, hv⟩ := hf D F x c hD hz hOut
        exact ⟨⟨hu, fun _ _ _ => by
          simpa only [stackAdjoint, Int.cast_zero] using DyadicBounds.exact_sound 0 bits, hz⟩,
          hu, BlockCoefficientColumns.identity_sound pairs bits, by
            simpa only [stackInputTransfer, Int.cast_one] using DyadicBounds.exact_sound 1 bits, hv, href⟩
  | cons t ts ih =>
    cases hF : blockFrame (A t) D.input with
    | none => simp [stackAdjointBoundsWithOutput, hF] at h
    | some F =>
      let shift := D.advanceWithTransport gain (A t) F
      let N := (shift.map Prod.fst).getD (BoundForwardDifference.start (blockFrameOutput gain F))
      cases hR : stackAdjointBoundsWithOutput gain A finish ts N with
      | none =>
        dsimp only [N, shift] at hR
        simp [stackAdjointBoundsWithOutput, hF, hR] at h
      | some result =>
        rcases result with ⟨later, p₀⟩
        have hTail := hR
        dsimp only [N, shift] at hR
        simp only [stackAdjointBoundsWithOutput, hF, Option.bind_some, hR, Option.map_some,
          Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, rfl⟩ := h
        have hF' := blockFrame_sound (hA t) hD.1 hF
        let next := Scale.block epsilon α (M t) x
        let nextC := Scale.block epsilon α (midpointMatrix (A t)) c
        let resetC := midpointActivation (blockFrameOutput gain F)
        let reference := if shift.isSome then nextC else resetC
        have hN : N.EnclosesAt next reference := by
          cases hs : shift with
          | none => simpa only [N, reference, hs, Option.map_none, Option.getD_none, Option.isSome_none,
                Bool.false_eq_true, ↓reduceIte]
              using BoundForwardDifference.start_paired_sound (blockFrameOutput_sound hα hF')
          | some S => simpa only [N, reference, hs, Option.map_some, Option.getD_some, Option.isSome_some, ↓reduceIte]
              using (BoundForwardDifference.advanceWithTransport_sound hD hα (hA t) hF' hs).1
        obtain ⟨hLater, hOutput, hCoefficients, hInverse, hv, hReference⟩ := ih hN hTail
        have hRef (V : BoundAdjointReference pairs bits)
            (hV : (shift.bind fun s => later.reference.map (·.throughBlock s.2)) = some V) :
            V.Encloses (x - c) (stackAdjoint α M f ts next).input
              (stackAdjoint α (fun s => midpointMatrix (A s)) f₀ ts nextC).input := by
          cases hs : shift with
          | none => simp [hs] at hV
          | some result =>
            obtain ⟨S, E⟩ := result
            cases hl : later.reference with
            | none => simp [hs, hl] at hV
            | some L =>
              simp only [hs, hl, Option.bind_some, Option.map_some, Option.some.injEq] at hV
              subst V
              have hSuffix := hReference L hl
              simp only [reference, hs, Option.isSome_some, ↓reduceIte] at hSuffix
              exact BoundAdjointReference.throughBlock_sound
                (BoundForwardDifference.advanceWithTransport_sound hD hα (hA t) hF' hs).2 hSuffix
        have hHere := blockCotangentBounds_sound hα (hA t) hD hF' hLater.1 hRef
        have hProjection := blockInputProjectionBounds_sound hα (hA t) hF'
        let P := blockInputProjectionBounds gain (A t) F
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
        refine ⟨⟨hInput, fun s i j => ?_, hLater.2.2⟩, hOutput, hProduct, hFactor, hv, hHere.2.2⟩
        apply DyadicBounds.add_sound (hLater.2.1 s i j)
        by_cases he : s = t
        · simpa only [he, ite_true] using hHere.2.1 i j
        · simpa only [he, ite_false, Int.cast_zero] using DyadicBounds.exact_sound 0 bits

theorem stackAdjointBoundsWithOutput_sound {P : Type*} {gain : DyadicBounds bits} {α : ℝ}
    {A : I → BoundMatrix pairs bits} {M : I → Channel pairs → Channel pairs → ℝ}
    {finish : BoundForwardDifference pairs bits → NormFrame pairs bits →
      Option (BoundVector pairs bits × Option (BoundAdjointReference pairs bits) × P)}
    {f f₀ : (Channel pairs → ℝ) → Channel pairs → ℝ}
    {valid : (Channel pairs → ℝ) → P → Prop}
    (hα : gain.Holds α) (hA : ∀ t, (A t).Encloses (M t))
    (hf : ∀ D F x c {U V p}, D.EnclosesAt x c → F.Encloses x → finish D F = some (U, V, p) →
      U.Encloses (f x) ∧ (∀ U₀, V = some U₀ → U₀.Encloses (x - c) (f x) (f₀ c)) ∧ valid x p)
    (layers : List I)
    {X : BoundVector pairs bits} {x : Channel pairs → ℝ}
    {R : BoundStackAdjoint pairs bits I} {p : P}
    (hX : X.Encloses x)
    (h : stackAdjointBoundsWithOutput gain A finish layers (BoundForwardDifference.start X) = some (R, p)) :
    let final := Scale.stack epsilon α (layers.map M) x
    R.Encloses (stackAdjoint α M f layers x) final ∧ valid final p :=
  let hR := stackAdjointBounds_transfer_sound hα hA hf layers (BoundForwardDifference.start_paired_sound hX) h
  ⟨hR.1, hR.2.2.2.2.1⟩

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
  let done := stackAdjointBoundsWithOutput gain A (fun _ F => some (finish F, none, ())) layers
    (BoundForwardDifference.start X)
  change done.map Prod.fst = some R at h
  cases hd : done with
  | none => simp [hd] at h
  | some output =>
    rcases output with ⟨S, p⟩
    simp only [hd, Option.map_some, Option.some.injEq] at h
    subst R
    refine (stackAdjointBoundsWithOutput_sound (f₀ := f) (valid := fun _ _ => True) hα hA ?_ layers hX hd).1
    intro D F x c U V p hD hF hp
    change some (finish F, none, ()) = some (U, V, p) at hp
    obtain ⟨hU, hV⟩ := Prod.mk.inj (Option.some.inj hp)
    have hV' : none = V := congrArg Prod.fst hV
    subst U
    subst V
    exact ⟨hf F x hF, by simp, trivial⟩

set_option maxRecDepth 4096 in
example :
    let X : BoundVector 1 40 := .ofFn fun _ => .exact 1 40
    let A : Fin 2 → BoundMatrix 1 40 := fun _ _ _ => .exact 1 40
    let effect : BoundActivationEffect 1 40 := ⟨.identity 1 40, .ofFn fun _ => .exact 0 40, .exact 1 40⟩
    let finish := fun (D : BoundForwardDifference 1 40) (_ : NormFrame 1 40) =>
      some (D.input, some (⟨D.center, some effect⟩ : BoundAdjointReference 1 40), ())
    let result := stackAdjointBoundsWithOutput (.exact 1) A finish [0, 1] (BoundForwardDifference.start X)
    (result.bind fun r => r.1.reference.bind BoundAdjointReference.effect).isSome = true := by
  decide +kernel

end Transformer.Rotate90.CapriMini.Paired
