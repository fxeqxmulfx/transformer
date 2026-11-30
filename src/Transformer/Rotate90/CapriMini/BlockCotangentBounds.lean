module

public import Transformer.Rotate90.CapriMini.BlockAdjointSecantBounds

/-! # Intersect direct block cotangents with signed difference bounds -/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

open Landscape.Neural Matrix

variable {pairs : ℕ+} {bits : ℕ}

structure BoundBlockCotangents (pairs : ℕ+) (bits : ℕ) where
  input : BoundVector pairs bits
  weights : BoundMatrix pairs bits
  reference : Option (BoundAdjointReference pairs bits)

def refineBlockCotangents (gain : DyadicBounds bits) (A : BoundMatrix pairs bits)
    (D : BoundForwardDifference pairs bits) (F : BlockFrame pairs bits) (U : BoundVector pairs bits)
    (reference : BoundBlockAdjointReference pairs bits) :
    Option (BoundVector pairs bits × Option (BoundActivationEffect pairs bits × BoundMatrix pairs bits)) := do
  let A₀ := midpointMatrixBounds A
  let F₀ ← blockFrame A₀ D.center
  let R₀ := blockFrameAdjoint gain A₀ F₀ reference.value
  let correction := if sameDeterminedReluGate F.preNorm.value F₀.preNorm.value then
      let incoming := reference.effect.getD (BoundBlockIncoming.ofDifference U reference.value)
      (blockAdjointSecantFrames gain A A₀ D F F₀ reference.value R₀).map
        (applyBlockAdjointSecants A A₀ D F F₀ incoming R₀)
    else none
  return (R₀.input, correction)

private theorem refineBlockCotangents_sound {gain : DyadicBounds bits} {A : BoundMatrix pairs bits}
    {D : BoundForwardDifference pairs bits} {F : BlockFrame pairs bits} {U V₀ : BoundVector pairs bits}
    {reference : BoundBlockAdjointReference pairs bits}
    {Q : Option (BoundActivationEffect pairs bits × BoundMatrix pairs bits)}
    {g : ℝ} {a : Matrix (Channel pairs) (Channel pairs) ℝ} {x c u u₀ : Channel pairs → ℝ}
    (hg : gain.Holds g) (hA : A.Encloses a) (hD : D.EnclosesAt x c)
    (hF : F.Encloses a x) (hU : U.Encloses u)
    (hRef : reference.Encloses (x - c) ((a - midpointMatrix A)ᵀ.mulVec (rmsNorm epsilon c)) u u₀)
    (h : refineBlockCotangents gain A D F U reference = some (V₀, Q)) :
    let ref := blockAdjoint g (midpointMatrix A) c u₀
    let actual := blockAdjoint g a x u
    V₀.Encloses ref.input ∧ ∀ E W, Q = some (E, W) →
      E.Encloses (x - c) (actual.input - ref.input) ∧
        W.Encloses (fun i j => actual.normalized i * actual.preactivation j) := by
  cases hFrame : blockFrame (midpointMatrixBounds A) D.center with
  | none => simp [refineBlockCotangents, hFrame] at h
  | some F₀ =>
    simp only [refineBlockCotangents, hFrame] at h
    obtain ⟨rfl, rfl⟩ := h
    have hA₀ := midpointMatrixBounds_sound A
    have hF₀ := blockFrame_sound hA₀ hD.2.choose_spec.1 hFrame
    have hR₀ := blockFrameAdjoint_sound hg hA₀ hF₀ hRef.1
    refine ⟨hR₀.1, ?_⟩
    intro S W hCorr
    split at hCorr
    · rename_i hGate
      let R₀ := blockFrameAdjoint gain (midpointMatrixBounds A) F₀ reference.value
      let incoming := reference.effect.getD (BoundBlockIncoming.ofDifference U reference.value)
      have hIncoming : incoming.Encloses (x - c) ((a - midpointMatrix A)ᵀ.mulVec (rmsNorm epsilon c))
          (u - u₀) := by
        cases hEffect : reference.effect with
        | none => simpa only [incoming, hEffect, Option.getD_none] using
            BoundBlockIncoming.ofDifference_sound hU hRef.1
        | some E => simpa only [incoming, hEffect, Option.getD_some] using hRef.2 E hEffect
      change (blockAdjointSecantFrames gain A (midpointMatrixBounds A) D F F₀ reference.value R₀).map
        (applyBlockAdjointSecants A (midpointMatrixBounds A) D F F₀ incoming R₀) = some (S, W) at hCorr
      cases hCoeff : blockAdjointSecantFrames gain A (midpointMatrixBounds A) D F F₀ reference.value R₀ with
      | none => simp [hCoeff] at hCorr
      | some E =>
        rw [hCoeff, Option.map_some, Option.some.injEq] at hCorr
        have hE := blockAdjointSecantFrames_sound hg hA hA₀ hD.1 hD.2.choose_spec.1 hF hF₀ hRef.1 hR₀ hCoeff
        have hBound := applyBlockAdjointSecants_sound hA hA₀ hD hF hF₀ hIncoming hR₀ hE hGate
        rwa [hCorr] at hBound
    · cases hCorr

/-- Refine a block when the suffix supplied a cotangent at the same reference.
Preserve the reference cotangent when the common ReLU test is inconclusive. -/
def blockCotangentBounds (gain : DyadicBounds bits) (A : BoundMatrix pairs bits)
    (D : BoundForwardDifference pairs bits) (F : BlockFrame pairs bits) (U : BoundVector pairs bits)
    (reference : Option (BoundBlockAdjointReference pairs bits)) : BoundBlockCotangents pairs bits :=
  let direct := blockFrameAdjoint gain A F U
  let W : BoundMatrix pairs bits := fun i j => (direct.normalized.get i).mul (direct.preactivation.get j)
  match reference.bind (refineBlockCotangents gain A D F U) with
  | none => ⟨direct.input, W, none⟩
  | some (V₀, none) => ⟨direct.input, W, some ⟨V₀, none⟩⟩
  | some (V₀, some (E, B)) =>
      ⟨direct.input.intersect (E.withReference D V₀),
        (fun i j => dyadicIntersection (W i j) (B i j)), some ⟨V₀, some E⟩⟩

theorem blockCotangentBounds_sound {gain : DyadicBounds bits} {A : BoundMatrix pairs bits}
    {D : BoundForwardDifference pairs bits} {F : BlockFrame pairs bits} {U : BoundVector pairs bits}
    {reference : Option (BoundBlockAdjointReference pairs bits)} {g : ℝ}
    {a : Matrix (Channel pairs) (Channel pairs) ℝ} {x c u u₀ : Channel pairs → ℝ}
    (hg : gain.Holds g) (hA : A.Encloses a) (hD : D.EnclosesAt x c)
    (hF : F.Encloses a x) (hU : U.Encloses u)
    (hRef : ∀ U₀, reference = some U₀ →
      U₀.Encloses (x - c) ((a - midpointMatrix A)ᵀ.mulVec (rmsNorm epsilon c)) u u₀) :
    let R := blockCotangentBounds gain A D F U reference
    let actual := blockAdjoint g a x u
    R.input.Encloses actual.input ∧ R.weights.Encloses (fun i j => actual.normalized i * actual.preactivation j) ∧
      ∀ V₀, R.reference = some V₀ →
        V₀.Encloses (x - c) actual.input (blockAdjoint g (midpointMatrix A) c u₀).input := by
  have hActual := blockFrameAdjoint_sound hg hA hF hU
  have hWeights := fun i j => DyadicBounds.mul_sound (hActual.2.1 i) (hActual.2.2 j)
  cases hr : reference with
  | none =>
    refine ⟨hActual.1, hWeights, ?_⟩
    simp [blockCotangentBounds]
  | some U₀ =>
    cases hQ : refineBlockCotangents gain A D F U U₀ with
    | none =>
      refine ⟨?_, ?_, ?_⟩ <;> simp only [blockCotangentBounds, Option.bind_some, hQ]
      · exact hActual.1
      · exact hWeights
      · simp
    | some result =>
      rcases result with ⟨V₀, Q⟩
      have hLocal := refineBlockCotangents_sound hg hA hD hF hU (hRef U₀ hr) hQ
      cases Q with
      | none =>
        refine ⟨?_, ?_, ?_⟩ <;> simp only [blockCotangentBounds, Option.bind_some, hQ]
        · exact hActual.1
        · exact hWeights
        · intro V hV
          cases hV
          exact ⟨hLocal.1, by simp⟩
      | some bounds =>
        obtain ⟨E, W⟩ := bounds
        have hTight := hLocal.2 E W rfl
        refine ⟨?_, ?_, ?_⟩ <;> simp only [blockCotangentBounds, Option.bind_some, hQ]
        · exact BoundVector.intersect_sound hActual.1
            (BoundActivationEffect.withReference_sound hD hTight.1 hLocal.1)
        · exact fun i j => dyadicIntersection_sound (hWeights i j) (hTight.2 i j)
        · intro T hT
          cases hT
          refine ⟨hLocal.1, ?_⟩
          intro S hS
          cases hS
          exact hTight.1

set_option maxRecDepth 4096 in
example :
    let X : BoundVector 1 40 := BoundVector.ofFn fun _ => .exact 1 40
    let A : BoundMatrix 1 40 := fun _ _ => .exact 1 40
    let gain := DyadicBounds.exact 1 40
    let D := BoundForwardDifference.start X
    ∃ F, blockFrame A X = some F ∧
      ((refineBlockCotangents gain A D F X ⟨X, none⟩).bind Prod.snd).isSome = true ∧
      let R := blockCotangentBounds gain A D F X (some ⟨X, none⟩)
      let actual := blockAdjoint (pairs := 1) 1 (fun _ _ => 1) (fun _ => 1) (fun _ => 1)
      R.weights.Encloses (fun i j => actual.normalized i * actual.preactivation j) := by
  let X : BoundVector 1 40 := BoundVector.ofFn fun _ => .exact 1 40
  let A : BoundMatrix 1 40 := fun _ _ => .exact 1 40
  let M : Matrix (Channel 1) (Channel 1) ℝ := fun _ _ => 1
  let gain := DyadicBounds.exact 1 40
  let D := BoundForwardDifference.start X
  let computed := (blockFrame A X).bind fun F => (refineBlockCotangents gain A D F X ⟨X, none⟩).bind Prod.snd
  have hComputed : computed.isSome = true := by decide +kernel
  cases hF : blockFrame A X with
  | none => simp [computed, hF] at hComputed
  | some F =>
    have hOne : gain.Holds 1 := by simpa only [gain, Int.cast_one] using DyadicBounds.exact_sound 1 40
    have hX : X.Encloses (fun _ => 1) := fun i => by simpa only [X, BoundVector.get_ofFn] using hOne
    have hA : A.Encloses (fun _ _ => 1) := fun _ _ => hOne
    have hRef (V : BoundBlockAdjointReference 1 40) (hV : some ⟨X, none⟩ = some V) :
        V.Encloses ((fun _ => 1) - midpointActivation X)
          ((M - midpointMatrix A)ᵀ.mulVec (rmsNorm epsilon (midpointActivation X)))
          (fun _ => 1) (fun _ => 1) := by
      cases hV
      exact ⟨hX, by simp⟩
    have hBound := blockCotangentBounds_sound hOne hA (BoundForwardDifference.start_paired_sound hX)
      (blockFrame_sound hA hX hF) hX hRef
    exact ⟨F, hF, by simpa only [computed, hF, Option.bind_some] using hComputed, hBound.2.1⟩

end Transformer.Rotate90.CapriMini.Paired
