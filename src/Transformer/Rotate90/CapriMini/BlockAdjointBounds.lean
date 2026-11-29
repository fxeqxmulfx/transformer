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
