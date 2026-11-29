module

public import Transformer.Rotate90.CapriMini.RMSAdjointBounds

/-!
# Cached residual block and its interval adjoint

A forward block records exactly the two RMSNorm values and inverse
RMS factors used by the mask-92 adjoint. The same cache is used to
form the residual output and the two factors of the matrix gradient.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

open Landscape.Neural

variable {pairs : ℕ+} {bits : ℕ}

def BoundVector.Encloses (X : BoundVector pairs bits) (x : Channel pairs → ℝ) : Prop :=
  ∀ i, (X.get i).Holds (x i)

def BoundMatrix.Encloses (A : BoundMatrix pairs bits) (M : Channel pairs → Channel pairs → ℝ) :
    Prop := ∀ i j, (A i j).Holds (M i j)

structure BlockFrame (pairs : ℕ+) (bits : ℕ) where
  inputNorm : NormFrame pairs bits
  preNorm : NormFrame pairs bits

def BlockFrame.Encloses (F : BlockFrame pairs bits) (A : Channel pairs → Channel pairs → ℝ)
    (x : Channel pairs → ℝ) : Prop :=
  F.inputNorm.Encloses x ∧ F.preNorm.Encloses (dense A (rmsNorm epsilon x))

def blockFrame (A : BoundMatrix pairs bits) (X : BoundVector pairs bits) :
    Option (BlockFrame pairs bits) := do
  let n ← normFrame X
  let pre := BoundVector.ofFn fun j => .sum fun i => (n.value.get i).mul (A i j)
  let z ← normFrame pre
  return ⟨n, z⟩

theorem blockFrame_sound {A : BoundMatrix pairs bits} {X : BoundVector pairs bits}
    {F : BlockFrame pairs bits} {M : Channel pairs → Channel pairs → ℝ} {x : Channel pairs → ℝ}
    (hA : A.Encloses M) (hX : X.Encloses x) (h : blockFrame A X = some F) :
    F.Encloses M x := by
  unfold blockFrame at h
  cases hn : normFrame X with
  | none => simp [hn] at h
  | some n =>
    let pre := BoundVector.ofFn fun j => DyadicBounds.sum fun i => (n.value.get i).mul (A i j)
    cases hz : normFrame pre with
    | none => simp [hn, hz, pre] at h
    | some z =>
      have hn' := normFrame_sound hX hn
      have hp : pre.Encloses (dense M (rmsNorm epsilon x)) := fun j => by
        rw [show pre.get j = .sum (fun i => (n.value.get i).mul (A i j)) from BoundVector.get_ofFn _ _]
        exact DyadicBounds.sum_sound (fun i => DyadicBounds.mul_sound (hn'.1 i) (hA i j))
      simp [hn, hz, pre] at h
      subst F
      exact ⟨hn', normFrame_sound hp hz⟩

def blockFrameOutput (gain : DyadicBounds bits) (F : BlockFrame pairs bits) :
    BoundVector pairs bits :=
  BoundVector.ofFn fun i => (F.inputNorm.value.get i).add (gain.mul (F.preNorm.value.get i).relu)

theorem blockFrameOutput_sound {gain : DyadicBounds bits} {F : BlockFrame pairs bits}
    {A : Channel pairs → Channel pairs → ℝ} {α : ℝ} {x : Channel pairs → ℝ}
    (hα : gain.Holds α) (hF : F.Encloses A x) :
    (blockFrameOutput gain F).Encloses (Scale.block epsilon α A x) := fun i => by
  rw [blockFrameOutput, BoundVector.get_ofFn]
  exact DyadicBounds.add_sound (hF.1.1 i)
    (DyadicBounds.mul_sound hα (DyadicBounds.relu_sound (hF.2.1 i)))

structure BoundBlockAdjoint (pairs : ℕ+) (bits : ℕ) where
  input : BoundVector pairs bits
  normalized : BoundVector pairs bits
  preactivation : BoundVector pairs bits

def BoundBlockAdjoint.Encloses (B : BoundBlockAdjoint pairs bits)
    (r : BlockAdjoint (Channel pairs)) : Prop :=
  B.input.Encloses r.input ∧ B.normalized.Encloses r.normalized ∧
    B.preactivation.Encloses r.preactivation

def blockFrameAdjoint (gain : DyadicBounds bits) (A : BoundMatrix pairs bits)
    (F : BlockFrame pairs bits) (U : BoundVector pairs bits) : BoundBlockAdjoint pairs bits :=
  let masked := BoundVector.ofFn fun j =>
    reluAdjointBounds (F.preNorm.value.get j) (gain.mul (U.get j))
  let dz := normFrameAdjoint F.preNorm masked
  let dn := BoundVector.ofFn fun i =>
    (U.get i).add (.sum fun j => (A i j).mul (dz.get j))
  ⟨normFrameAdjoint F.inputNorm dn, F.inputNorm.value, dz⟩

theorem blockFrameAdjoint_sound {gain : DyadicBounds bits} {F : BlockFrame pairs bits}
    {A : BoundMatrix pairs bits} {U : BoundVector pairs bits}
    {M : Channel pairs → Channel pairs → ℝ} {x u : Channel pairs → ℝ} {α : ℝ}
    (hα : gain.Holds α) (hA : A.Encloses M) (hF : F.Encloses M x) (hU : U.Encloses u) :
    (blockFrameAdjoint gain A F U).Encloses (blockAdjoint α M x u) := by
  let n := rmsNorm epsilon x
  let pre := dense M n
  let masked := fun j => reluTangent (rmsNorm epsilon pre j) (α * u j)
  let G := BoundVector.ofFn fun j => reluAdjointBounds (F.preNorm.value.get j) (gain.mul (U.get j))
  have hG : G.Encloses masked := fun j => by
    rw [show G.get j = _ from BoundVector.get_ofFn _ _]
    exact reluAdjointBounds_sound (hF.2.1 j) (DyadicBounds.mul_sound hα (hU j))
  let dz := rmsTangent pre masked
  let Z := normFrameAdjoint F.preNorm G
  have hZ : Z.Encloses dz := normFrameAdjoint_sound hF.2 hG
  let D := BoundVector.ofFn fun i => (U.get i).add (.sum fun j => (A i j).mul (Z.get j))
  have hD : D.Encloses (fun i => u i + denseAdjoint M dz i) := fun i => by
    rw [show D.get i = _ from BoundVector.get_ofFn _ _]
    exact DyadicBounds.add_sound (hU i)
      (DyadicBounds.sum_sound fun j => DyadicBounds.mul_sound (hA i j) (hZ j))
  exact ⟨normFrameAdjoint_sound hF.1 hD, hF.1.1, hZ⟩

end Transformer.Rotate90.CapriMini.Paired
