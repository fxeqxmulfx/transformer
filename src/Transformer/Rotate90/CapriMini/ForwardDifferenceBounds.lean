module

public import Transformer.Rotate90.CapriMini.ForwardDifferenceTerms
public import Transformer.Rotate90.CapriMini.ForwardSecantBounds

/-!
# Keep the contributions to a capri-mini forward perturbation separate

The state encloses a reference activation and the contributions from the
tied input and every layer's weight difference. Each subsequent block
left-multiplies each contribution's matrix before applying it to its source.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

open Landscape.Neural Matrix

variable {pairs : ℕ+} {bits : ℕ}

structure BoundForwardDifference (pairs : ℕ+) (bits : ℕ) where
  input : BoundVector pairs bits
  center : BoundVector pairs bits
  terms : List (BoundDifferenceTerm pairs bits)

def BoundForwardDifference.Encloses (D : BoundForwardDifference pairs bits)
    (x : Channel pairs → ℝ) : Prop :=
  D.input.Encloses x ∧ ∃ c ts, D.center.Encloses c ∧
    List.Forall₂ BoundDifferenceTerm.Encloses D.terms ts ∧ x - c = differenceSum ts

/-- Keep a specified real reference available across layer boundaries. -/
def BoundForwardDifference.EnclosesAt (D : BoundForwardDifference pairs bits)
    (x c : Channel pairs → ℝ) : Prop :=
  D.input.Encloses x ∧ ∃ ts, D.center.Encloses c ∧
    List.Forall₂ BoundDifferenceTerm.Encloses D.terms ts ∧ x - c = differenceSum ts

theorem BoundForwardDifference.EnclosesAt.forget {D : BoundForwardDifference pairs bits}
    {x c : Channel pairs → ℝ} (h : D.EnclosesAt x c) : D.Encloses x :=
  ⟨h.1, c, h.2⟩

def BoundForwardDifference.start (X : BoundVector pairs bits) : BoundForwardDifference pairs bits :=
  let center := midpointVector X
  let source := BoundVector.ofFn fun i => (X.get i).add (center.get i).neg
  ⟨X, center, [(BlockCoefficientColumns.identity pairs bits, source)]⟩

noncomputable def midpointActivation (X : BoundVector pairs bits) (j : Channel pairs) : ℝ :=
  ((((X.get j).lo + (X.get j).hi) / 2 : ℤ) : ℝ) / (DyadicBounds.scaleAt bits : ℝ)

theorem BoundForwardDifference.start_paired_sound {X : BoundVector pairs bits}
    {x : Channel pairs → ℝ}
    (hX : X.Encloses x) : (start X).EnclosesAt x (midpointActivation X) := by
  let c := midpointActivation X
  have hCenter : (midpointVector X).Encloses c := fun j => by
    simp only [c, midpointVector, BoundVector.get_ofFn]
    exact DyadicBounds.point_sound _
  refine ⟨hX, [(1, x - c)], hCenter,
    .cons ⟨BlockCoefficientColumns.identity_sound pairs bits, ?_⟩ .nil, ?_⟩
  · intro i
    simp only [BoundVector.get_ofFn, Pi.sub_apply, sub_eq_add_neg]
    exact DyadicBounds.add_sound (hX i) (DyadicBounds.neg_sound (hCenter i))
  · simp [differenceSum, c]

theorem BoundForwardDifference.start_sound {X : BoundVector pairs bits} {x : Channel pairs → ℝ}
    (hX : X.Encloses x) : (start X).Encloses x :=
  (start_paired_sound hX).forget

def BoundForwardDifference.fromTerms (direct center : BoundVector pairs bits)
    (terms : List (BoundDifferenceTerm pairs bits)) : BoundForwardDifference pairs bits :=
  let delta := differenceSumBounds terms
  let corrected := BoundVector.ofFn fun i => (center.get i).add (delta.get i)
  ⟨direct.intersect corrected, center, terms⟩

def BoundForwardDifference.advanceWithTransport (D : BoundForwardDifference pairs bits)
    (gain : DyadicBounds bits) (A : BoundMatrix pairs bits) (F : BlockFrame pairs bits) :
    Option (BoundForwardDifference pairs bits × BlockTransportBounds pairs bits) := do
  let A₀ := midpointMatrixBounds A
  let F₀ ← blockFrame A₀ D.center
  let E ← blockSecantBounds gain A A₀ D.input D.center F F₀
  let terms := (E.forcingMap, E.forcing) :: D.terms.map fun t => (E.transport.mulForDifference t.1, t.2)
  return (fromTerms (blockFrameOutput gain F) (blockFrameOutput gain F₀) terms, E)

/-- Check the reference frame, signed secant, transported terms and next
activation separately. -/
theorem BoundForwardDifference.advanceWithTransport_of_stages {D N : BoundForwardDifference pairs bits}
    {gain : DyadicBounds bits} {A : BoundMatrix pairs bits} {F F₀ : BlockFrame pairs bits}
    {E : BlockTransportBounds pairs bits} {terms : List (BoundDifferenceTerm pairs bits)}
    (hFrame : blockFrame (midpointMatrixBounds A) D.center = some F₀)
    (hSecant : blockSecantBounds gain A (midpointMatrixBounds A) D.input D.center F F₀ = some E)
    (hTerms : D.terms.map (fun t => (E.transport.mulForDifference t.1, t.2)) = terms)
    (hNext : fromTerms (blockFrameOutput gain F) (blockFrameOutput gain F₀)
      ((E.forcingMap, E.forcing) :: terms) = N) :
    D.advanceWithTransport gain A F = some (N, E) := by
  change (blockFrame (midpointMatrixBounds A) D.center).bind _ = _
  rw [hFrame, Option.bind_some]
  change (blockSecantBounds gain A (midpointMatrixBounds A) D.input D.center F F₀).bind _ = _
  rw [hSecant, Option.bind_some]
  change some (fromTerms (blockFrameOutput gain F) (blockFrameOutput gain F₀)
    ((E.forcingMap, E.forcing) :: D.terms.map (fun t => (E.transport.mulForDifference t.1, t.2))), E) = _
  rw [hTerms, hNext]

def BoundForwardDifference.advance (D : BoundForwardDifference pairs bits)
    (gain : DyadicBounds bits) (A : BoundMatrix pairs bits) (F : BlockFrame pairs bits) :
    Option (BoundForwardDifference pairs bits) :=
  (D.advanceWithTransport gain A F).map Prod.fst

theorem BoundForwardDifference.advanceWithTransport_sound {D N : BoundForwardDifference pairs bits}
    {gain : DyadicBounds bits} {g : ℝ} {A : BoundMatrix pairs bits}
    {M : Matrix (Channel pairs) (Channel pairs) ℝ}
    {F : BlockFrame pairs bits} {x c : Channel pairs → ℝ} {R : BlockTransportBounds pairs bits}
    (hD : D.EnclosesAt x c) (hg : gain.Holds g) (hA : A.Encloses M) (hF : F.Encloses M x)
    (h : D.advanceWithTransport gain A F = some (N, R)) :
    let y := Scale.block epsilon g M x
    let y₀ := Scale.block epsilon g (midpointMatrix A) c
    N.EnclosesAt y y₀ ∧ R.EnclosesDifference (x - c) (y - y₀)
      ((M - midpointMatrix A)ᵀ.mulVec (rmsNorm epsilon c)) := by
  let A₀ := midpointMatrixBounds A
  let M₀ := midpointMatrix A
  have hA₀ : A₀.Encloses M₀ := midpointMatrixBounds_sound A
  obtain ⟨hX, ts, hc, ht, heq⟩ := hD
  unfold advanceWithTransport at h
  change (blockFrame A₀ D.center).bind _ = some (N, R) at h
  cases hF₀ : blockFrame A₀ D.center with
  | none => simp [hF₀] at h
  | some F₀ =>
    rw [hF₀] at h
    change (blockSecantBounds gain A A₀ D.input D.center F F₀).bind _ = some (N, R) at h
    cases hE : blockSecantBounds gain A A₀ D.input D.center F F₀ with
    | none => simp [hE] at h
    | some E =>
      simp [hE] at h
      obtain ⟨rfl, rfl⟩ := h
      have hRef := blockFrame_sound hA₀ hc hF₀
      let f := (M - M₀)ᵀ.mulVec (rmsNorm epsilon c)
      have hTransport : E.EnclosesDifference (x - c)
          (Scale.block epsilon g M x - Scale.block epsilon g M₀ c) f :=
        blockSecantBounds_sound hg hA hA₀ hX hc hF hRef hE
      refine ⟨?_, hTransport⟩
      obtain ⟨T, B, hT, hB, hf, hDelta⟩ := hTransport
      let shifted : List (DifferenceTerm pairs) := (B, f) :: ts.map fun t => (T * t.1, t.2)
      let terms : List (BoundDifferenceTerm pairs bits) :=
        (E.forcingMap, E.forcing) :: D.terms.map fun t => (E.transport.mulForDifference t.1, t.2)
      have hTerms : List.Forall₂ BoundDifferenceTerm.Encloses terms shifted :=
        .cons ⟨hB, hf⟩ (transportTerms_sound hT ht)
      have hCenter := blockFrameOutput_sound hg hRef
      have hDiff := differenceSumBounds_sound hTerms
      have hEq : Scale.block epsilon g M x - Scale.block epsilon g M₀ c = differenceSum shifted := by
        change _ = B.mulVec f + differenceSum (ts.map fun t => (T * t.1, t.2))
        rw [hDelta, differenceSum_transport, heq, add_comm]
      refine ⟨BoundVector.intersect_sound (blockFrameOutput_sound hg hF) ?_,
        shifted, hCenter, hTerms, hEq⟩
      intro i
      rw [BoundVector.get_ofFn]
      have hi := congrFun hEq i
      rw [Pi.sub_apply, sub_eq_iff_eq_add] at hi
      rw [hi, add_comm]
      exact DyadicBounds.add_sound (hCenter i) (hDiff i)

theorem BoundForwardDifference.advance_paired_sound {D N : BoundForwardDifference pairs bits}
    {gain : DyadicBounds bits} {g : ℝ} {A : BoundMatrix pairs bits} {M : Channel pairs → Channel pairs → ℝ}
    {F : BlockFrame pairs bits} {x c : Channel pairs → ℝ}
    (hD : D.EnclosesAt x c) (hg : gain.Holds g) (hA : A.Encloses M) (hF : F.Encloses M x)
    (h : D.advance gain A F = some N) :
    N.EnclosesAt (Scale.block epsilon g M x) (Scale.block epsilon g (midpointMatrix A) c) := by
  cases hStep : D.advanceWithTransport gain A F with
  | none => simp [advance, hStep] at h
  | some result =>
    obtain ⟨S, E⟩ := result
    simp only [advance, hStep, Option.map_some, Option.some.injEq] at h
    subst N
    exact (advanceWithTransport_sound hD hg hA hF hStep).1

theorem BoundForwardDifference.advance_sound {D N : BoundForwardDifference pairs bits}
    {gain : DyadicBounds bits} {g : ℝ} {A : BoundMatrix pairs bits} {M : Channel pairs → Channel pairs → ℝ}
    {F : BlockFrame pairs bits} {x : Channel pairs → ℝ}
    (hD : D.Encloses x) (hg : gain.Holds g) (hA : A.Encloses M) (hF : F.Encloses M x)
    (h : D.advance gain A F = some N) : N.Encloses (Scale.block epsilon g M x) := by
  obtain ⟨hX, c, hRef⟩ := hD
  exact (advance_paired_sound (show D.EnclosesAt x c from ⟨hX, hRef⟩) hg hA hF h).forget

/-- If the secant's denominator checks fail, start a new difference
representation from the directly enclosed activation. -/
def BoundForwardDifference.advanceOrReset (D : BoundForwardDifference pairs bits)
    (gain : DyadicBounds bits) (A : BoundMatrix pairs bits) (F : BlockFrame pairs bits) :
    BoundForwardDifference pairs bits :=
  (D.advance gain A F).getD (start (blockFrameOutput gain F))

theorem BoundForwardDifference.advanceOrReset_sound {D : BoundForwardDifference pairs bits}
    {gain : DyadicBounds bits} {g : ℝ} {A : BoundMatrix pairs bits} {M : Channel pairs → Channel pairs → ℝ}
    {F : BlockFrame pairs bits} {x : Channel pairs → ℝ}
    (hD : D.Encloses x) (hg : gain.Holds g) (hA : A.Encloses M) (hF : F.Encloses M x) :
    (D.advanceOrReset gain A F).Encloses (Scale.block epsilon g M x) := by
  cases h : D.advance gain A F with
  | none => simpa only [advanceOrReset, h, Option.getD_none] using start_sound (blockFrameOutput_sound hg hF)
  | some R => simpa only [advanceOrReset, h, Option.getD_some] using advance_sound hD hg hA hF h

set_option maxRecDepth 4096 in
example :
    let X : BoundVector 1 40 := BoundVector.ofFn fun _ => .exact 1 40
    let A : BoundMatrix 1 40 := fun _ _ => .exact 1 40
    let gain := DyadicBounds.exact 1 40
    let M : Matrix (Channel 1) (Channel 1) ℝ := fun _ _ => 1
    let y := Scale.block epsilon 1 M (fun _ => 1)
    let c := midpointActivation X
    let y₀ := Scale.block epsilon 1 (midpointMatrix A) c
    ∃ F S R, blockFrame A X = some F ∧ (BoundForwardDifference.start X).advanceWithTransport gain A F = some (S, R) ∧
      S.EnclosesAt y y₀ ∧ R.EnclosesDifference ((fun _ => 1) - c) (y - y₀)
        ((M - midpointMatrix A)ᵀ.mulVec (rmsNorm epsilon c)) := by
  let X : BoundVector 1 40 := BoundVector.ofFn fun _ => .exact 1 40
  let A : BoundMatrix 1 40 := fun _ _ => .exact 1 40
  let gain := DyadicBounds.exact 1 40
  let run := (blockFrame A X).bind fun F => (BoundForwardDifference.start X).advanceWithTransport gain A F
  have hSome : run.isSome = true := by decide +kernel
  cases hF : blockFrame A X with
  | none => simp [run, hF] at hSome
  | some F =>
    cases hS : (BoundForwardDifference.start X).advanceWithTransport gain A F with
    | none => simp [run, hF, hS] at hSome
    | some result =>
      obtain ⟨S, R⟩ := result
      have hOne : (DyadicBounds.exact 1 40).Holds (1 : ℝ) := by
        simpa only [Int.cast_one] using DyadicBounds.exact_sound 1 40
      have hX : X.Encloses (fun _ => 1) := fun i => by simpa only [X, BoundVector.get_ofFn] using hOne
      have hA : A.Encloses (fun _ _ => 1) := fun _ _ => hOne
      exact ⟨F, S, R, hF, hS,
        BoundForwardDifference.advanceWithTransport_sound (BoundForwardDifference.start_paired_sound hX)
          hOne hA (blockFrame_sound hA hX hF) hS⟩

end Transformer.Rotate90.CapriMini.Paired
