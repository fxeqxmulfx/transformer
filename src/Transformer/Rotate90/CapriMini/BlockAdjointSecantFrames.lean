module

public import Transformer.Rotate90.CapriMini.BlockAdjointBounds
public import Transformer.Rotate90.CapriMini.BlockAdjointSecant
public import Transformer.Rotate90.CapriMini.ForwardDifferenceBounds
public import Transformer.Rotate90.CapriMini.RMSAdjointSecantBounds

/-! # Dyadic matrices for the signed residual-block adjoint -/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

open Landscape.Neural Matrix

variable {pairs : ℕ+} {bits : ℕ}

def sameDeterminedReluGate (Y Y₀ : BoundVector pairs bits) : Bool :=
  decide (∀ j, (0 < (Y.get j).lo ∧ 0 < (Y₀.get j).lo) ∨
    ((Y.get j).hi ≤ 0 ∧ (Y₀.get j).hi ≤ 0))

theorem sameDeterminedReluGate_sound {Y Y₀ : BoundVector pairs bits} {y y₀ : Channel pairs → ℝ}
    (hY : Y.Encloses y) (hY₀ : Y₀.Encloses y₀) (h : sameDeterminedReluGate Y Y₀ = true)
    (j : Channel pairs) : (0 < y j) ↔ (0 < y₀ j) := by
  have hs := DyadicBounds.scaleAt_pos bits
  have positive {U : DyadicBounds bits} {u : ℝ} (hU : U.Holds u) (hl : 0 < U.lo) : 0 < u :=
    pos_of_mul_pos_right ((show (0 : ℝ) < U.lo by exact_mod_cast hl).trans_le hU.1) hs.le
  have nonpositive {U : DyadicBounds bits} {u : ℝ} (hU : U.Holds u) (hu : U.hi ≤ 0) : ¬ 0 < u :=
    fun hp => (not_lt_of_ge (hU.2.trans (by exact_mod_cast hu))) (mul_pos hs hp)
  rcases (of_decide_eq_true h) j with ⟨hy, hy₀⟩ | ⟨hy, hy₀⟩
  · simp only [positive (hY j) hy, positive (hY₀ j) hy₀]
  · simp only [nonpositive (hY j) hy, nonpositive (hY₀ j) hy₀]

def maskedColumns (P : BlockCoefficientColumns pairs bits) (gain : DyadicBounds bits)
    (Y : BoundVector pairs bits) : BlockCoefficientColumns pairs bits :=
  .ofFn fun i j => (P.get i j).mul (reluAdjointBounds (Y.get j) gain)

private theorem maskedColumns_sound {P : BlockCoefficientColumns pairs bits} {gain : DyadicBounds bits}
    {Y : BoundVector pairs bits} {p : Matrix (Channel pairs) (Channel pairs) ℝ} {g : ℝ}
    {y : Channel pairs → ℝ} (hP : P.Encloses p) (hg : gain.Holds g) (hY : Y.Encloses y) :
    (maskedColumns P gain Y).Encloses (p * reluGateMatrix g y) := by
  intro i j
  simp only [maskedColumns, BlockCoefficientColumns.get_ofFn, reluGateMatrix, Matrix.mul_diagonal]
  exact DyadicBounds.mul_sound (hP i j) (reluAdjointBounds_sound (hY j) hg)

def inputDenseCotangentBounds (A : BoundMatrix pairs bits) (U V : BoundVector pairs bits) :
    BoundVector pairs bits :=
  .ofFn fun i => (U.get i).add (DyadicBounds.dotBounds (A i) V.get)

private theorem inputDenseCotangentBounds_sound {A : BoundMatrix pairs bits} {U V : BoundVector pairs bits}
    {a : Matrix (Channel pairs) (Channel pairs) ℝ} {u v : Channel pairs → ℝ}
    (hA : A.Encloses a) (hU : U.Encloses u) (hV : V.Encloses v) :
    (inputDenseCotangentBounds A U V).Encloses (u + a.mulVec v) := by
  intro i
  simp only [inputDenseCotangentBounds, BoundVector.get_ofFn, Pi.add_apply, Matrix.mulVec, dotProduct]
  exact DyadicBounds.add_sound (hU i) (DyadicBounds.dotBounds_sound (hA i) hV)

/-- Shared coefficients for propagating the input and the weight cotangents. -/
structure BlockAdjointSecantFrames (pairs : ℕ+) (bits : ℕ) where
  norm : BlockCoefficientColumns pairs bits
  preUpstream : BlockCoefficientColumns pairs bits
  preState : BlockCoefficientColumns pairs bits
  preWeight : BlockCoefficientColumns pairs bits
  inputProjection : BlockCoefficientColumns pairs bits
  inputState : BlockCoefficientColumns pairs bits

def BlockAdjointSecantFrames.Encloses (R : BlockAdjointSecantFrames pairs bits)
    (g : ℝ) (a a₀ : Matrix (Channel pairs) (Channel pairs) ℝ) (x c u₀ : Channel pairs → ℝ) : Prop :=
  let pre := dense a (rmsNorm epsilon x)
  let pre₀ := dense a₀ (rmsNorm epsilon c)
  let ref := blockAdjoint g a₀ c u₀
  let B := reluGateMatrix g (rmsNorm epsilon pre₀)
  let Q := rmsAdjointStateMap pre pre₀ (B.mulVec u₀)
  let S := rmsSecant epsilon x c
  R.norm.Encloses S ∧ R.preUpstream.Encloses (rmsAdjointProjection pre * B) ∧
    R.preState.Encloses (Q * aᵀ * S) ∧ R.preWeight.Encloses Q ∧
    R.inputProjection.Encloses (rmsAdjointProjection x) ∧
    R.inputState.Encloses (rmsAdjointStateMap x c (u₀ + a₀.mulVec ref.preactivation))

def blockAdjointSecantFrames (gain : DyadicBounds bits) (A A₀ : BoundMatrix pairs bits)
    (D : BoundForwardDifference pairs bits) (F F₀ : BlockFrame pairs bits)
    (U₀ : BoundVector pairs bits) (R₀ : BoundBlockAdjoint pairs bits) :
    Option (BlockAdjointSecantFrames pairs bits) := do
  let root ← rmsRootSlopeBounds D.input D.center F.inputNorm F₀.inputNorm
  let preRoot ← rmsRootSlopeBounds (denseBounds A F.inputNorm.value) (denseBounds A₀ F₀.inputNorm.value)
    F.preNorm F₀.preNorm
  let S := rmsSecantMatrixBounds root F.inputNorm F₀.inputNorm
  let preS := rmsSecantMatrixBounds preRoot F.preNorm F₀.preNorm
  let mask := BoundVector.ofFn fun j => reluAdjointBounds (F₀.preNorm.value.get j) (gain.mul (U₀.get j))
  let Q := subtractOuterBounds ((rmsAdjointActivationBounds F.preNorm F₀.preNorm mask).mul preS)
    R₀.preactivation preRoot
  let Z := maskedColumns (rmsAdjointProjectionBounds F.preNorm) gain F₀.preNorm.value
  let V₀ := inputDenseCotangentBounds A₀ U₀ R₀.preactivation
  let R := subtractOuterBounds ((rmsAdjointActivationBounds F.inputNorm F₀.inputNorm V₀).mul S) R₀.input root
  return ⟨S, Z, (Q.mul (.ofFn fun i j => A j i)).mul S, Q, rmsAdjointProjectionBounds F.inputNorm, R⟩

theorem blockAdjointSecantFrames_sound {gain : DyadicBounds bits} {A A₀ : BoundMatrix pairs bits}
    {D : BoundForwardDifference pairs bits} {F F₀ : BlockFrame pairs bits}
    {U₀ : BoundVector pairs bits} {R₀ : BoundBlockAdjoint pairs bits} {E : BlockAdjointSecantFrames pairs bits}
    {g : ℝ} {a a₀ : Matrix (Channel pairs) (Channel pairs) ℝ} {x c u₀ : Channel pairs → ℝ}
    (hg : gain.Holds g) (hA : A.Encloses a) (hA₀ : A₀.Encloses a₀) (hX : D.input.Encloses x)
    (hc : D.center.Encloses c) (hF : F.Encloses a x) (hF₀ : F₀.Encloses a₀ c) (hU₀ : U₀.Encloses u₀)
    (hR₀ : R₀.Encloses (blockAdjoint g a₀ c u₀)) (h : blockAdjointSecantFrames gain A A₀ D F F₀ U₀ R₀ = some E) :
    E.Encloses g a a₀ x c u₀ := by
  cases hr : rmsRootSlopeBounds D.input D.center F.inputNorm F₀.inputNorm with
  | none => simp [blockAdjointSecantFrames, hr] at h
  | some root =>
    cases hp : rmsRootSlopeBounds (denseBounds A F.inputNorm.value) (denseBounds A₀ F₀.inputNorm.value)
        F.preNorm F₀.preNorm with
    | none => simp [blockAdjointSecantFrames, hr, hp] at h
    | some preRoot =>
      simp [blockAdjointSecantFrames, hr, hp] at h
      subst E
      let pre₀ := dense a₀ (rmsNorm epsilon c)
      let B := reluGateMatrix g (rmsNorm epsilon pre₀)
      let mask := BoundVector.ofFn fun j => reluAdjointBounds (F₀.preNorm.value.get j) (gain.mul (U₀.get j))
      have hMask : mask.Encloses (B.mulVec u₀) := by
        intro j
        simp only [mask, B, BoundVector.get_ofFn, reluGateMatrix_apply]
        exact reluAdjointBounds_sound (hF₀.2.1 j) (DyadicBounds.mul_sound hg (hU₀ j))
      have hPre₀ : R₀.preactivation.Encloses (rmsTangent pre₀ (B.mulVec u₀)) := by
        have heq : B.mulVec u₀ = fun j => reluTangent (rmsNorm epsilon pre₀ j) (g * u₀ j) := by
          funext j
          exact reluGateMatrix_apply g (rmsNorm epsilon pre₀) u₀ j
        rw [heq]
        exact hR₀.2.2
      have hRoot := rmsRootSlopeBounds_sound hX hc hF.1 hF₀.1 hr
      have hPreRoot := rmsRootSlopeBounds_sound (denseBounds_sound hA hF.1.1)
        (denseBounds_sound hA₀ hF₀.1.1) hF.2 hF₀.2 hp
      have hS := rmsSecantMatrixBounds_sound hRoot hF.1 hF₀.1
      have hPreS := rmsSecantMatrixBounds_sound hPreRoot hF.2 hF₀.2
      have hQ := subtractOuterBounds_sound
        (BlockCoefficientColumns.mul_sound (rmsAdjointActivationBounds_sound hF.2 hF₀.2 hMask) hPreS)
        hPre₀ hPreRoot
      have hAt : (BlockCoefficientColumns.ofFn fun i j => A j i).Encloses aᵀ := fun i j => by
        simpa only [BlockCoefficientColumns.get_ofFn, Matrix.transpose_apply] using hA j i
      have hV₀ := inputDenseCotangentBounds_sound hA₀ hU₀ hR₀.2.2
      have hVeq : (blockAdjoint g a₀ c u₀).input =
          rmsTangent c (u₀ + a₀.mulVec (blockAdjoint g a₀ c u₀).preactivation) := rfl
      have hR := subtractOuterBounds_sound
        (BlockCoefficientColumns.mul_sound (rmsAdjointActivationBounds_sound hF.1 hF₀.1 hV₀) hS)
        (hVeq ▸ hR₀.1) hRoot
      exact ⟨hS, maskedColumns_sound (rmsAdjointProjectionBounds_sound hF.2) hg hF₀.2.1,
        BlockCoefficientColumns.mul_sound (BlockCoefficientColumns.mul_sound hQ hAt) hS,
        hQ, rmsAdjointProjectionBounds_sound hF.1, hR⟩

end Transformer.Rotate90.CapriMini.Paired
