module

public import Transformer.Rotate90.CapriMini.AdjointDifferenceTerms
public import Transformer.Rotate90.CapriMini.BlockAdjointSecantFrames

/-!
# Apply signed residual-block adjoints to a forward difference

Both occurrences of a weight offset share one coefficient in the input
cotangent. Both occurrences of each forward source share one coefficient
in the block's weight cotangent.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

open Landscape.Neural Matrix

variable {pairs : ℕ+} {bits : ℕ}

def scaleColumns (s : DyadicBounds bits) (P : BlockCoefficientColumns pairs bits) :
    BlockCoefficientColumns pairs bits := .ofFn fun i j => s.mul (P.get i j)

private theorem scaleColumns_sound {s : DyadicBounds bits} {P : BlockCoefficientColumns pairs bits}
    {r : ℝ} {p : Matrix (Channel pairs) (Channel pairs) ℝ} (hs : s.Holds r) (hP : P.Encloses p) :
    (scaleColumns s P).Encloses (r • p) := fun i j => by
  simp only [scaleColumns, BlockCoefficientColumns.get_ofFn, Matrix.smul_apply, smul_eq_mul]
  exact DyadicBounds.mul_sound hs (hP i j)

def inputWeightOffsetBounds (P Q : BlockCoefficientColumns pairs bits)
    (N V : BoundVector pairs bits) (delta : BoundMatrix pairs bits) : BoundVector pairs bits :=
  .ofFn fun i => DyadicBounds.sum fun j => DyadicBounds.dotBounds
    (fun k => ((Q.get i k).mul (N.get j)).add ((P.get i j).mul (V.get k))) (delta j)

private theorem inputWeightOffsetBounds_sound {P Q : BlockCoefficientColumns pairs bits}
    {N V : BoundVector pairs bits} {delta : BoundMatrix pairs bits}
    {p q m : Matrix (Channel pairs) (Channel pairs) ℝ} {n v : Channel pairs → ℝ}
    (hP : P.Encloses p) (hQ : Q.Encloses q) (hN : N.Encloses n) (hV : V.Encloses v)
    (hDelta : delta.Encloses m) (i : Channel pairs) : ((inputWeightOffsetBounds P Q N V delta).get i).Holds
      (∑ j, ∑ k, (q i k * n j + p i j * v k) * m j k) := by
  rw [inputWeightOffsetBounds, BoundVector.get_ofFn]
  exact DyadicBounds.sum_sound fun j => DyadicBounds.dotBounds_sound (fun k =>
    DyadicBounds.add_sound (DyadicBounds.mul_sound (hQ i k) (hN j))
      (DyadicBounds.mul_sound (hP i j) (hV k))) (hDelta j)

def applyBlockAdjointSecants (A A₀ : BoundMatrix pairs bits)
    (D : BoundForwardDifference pairs bits) (F F₀ : BlockFrame pairs bits)
    (U U₀ : BoundVector pairs bits) (R₀ : BoundBlockAdjoint pairs bits) (E : BlockAdjointSecantFrames pairs bits) :
    BoundVector pairs bits × BoundMatrix pairs bits :=
  let Δ : BoundMatrix pairs bits := fun i j => (A i j).add (A₀ i j).neg
  let dU := BoundVector.ofFn fun j => (U.get j).add (U₀.get j).neg
  let P := E.inputProjection
  let C := scaleColumns F.preNorm.inverse (P.mul (.ofFn A))
  let xMap := E.inputState.add (C.mul E.preState)
  let uMap := P.add (C.mul E.preUpstream)
  let xEffect := differenceSumBounds (D.terms.map fun (M, source) => (xMap.mul M, source))
  let uEffect := uMap.applyBounds dU
  let wEffect := inputWeightOffsetBounds P (C.mul E.preWeight) F₀.inputNorm.value R₀.preactivation Δ
  let input := BoundVector.ofFn fun i => (R₀.input.get i).add
    (F.inputNorm.inverse.mul (((uEffect.get i).add (xEffect.get i)).add (wEffect.get i)))
  let nScaled := BoundVector.ofFn fun i => (F.inputNorm.value.get i).mul F.preNorm.inverse
  let qOffset := (BlockCoefficientColumns.ofFn fun i j => Δ j i).applyBounds F₀.inputNorm.value
  let preOffset := E.preWeight.applyBounds qOffset
  let preUp := E.preUpstream.applyBounds dU
  let viaForward := combinedDifferenceBounds E.preState E.norm nScaled R₀.preactivation D.terms
  let weights : BoundMatrix pairs bits := fun i j =>
    (((F₀.inputNorm.value.get i).mul (R₀.preactivation.get j)).add
      ((nScaled.get i).mul ((preUp.get j).add (preOffset.get j)))).add (viaForward.get i j)
  (input, weights)

theorem applyBlockAdjointSecants_sound {gain : ℝ} {A A₀ : BoundMatrix pairs bits}
    {D : BoundForwardDifference pairs bits} {F F₀ : BlockFrame pairs bits}
    {U U₀ : BoundVector pairs bits} {R₀ : BoundBlockAdjoint pairs bits} {E : BlockAdjointSecantFrames pairs bits}
    {a a₀ : Matrix (Channel pairs) (Channel pairs) ℝ} {x c u u₀ : Channel pairs → ℝ}
    (hA : A.Encloses a) (hA₀ : A₀.Encloses a₀) (hD : D.EnclosesAt x c)
    (hF : F.Encloses a x) (hF₀ : F₀.Encloses a₀ c) (hU : U.Encloses u) (hU₀ : U₀.Encloses u₀)
    (hR₀ : R₀.Encloses (blockAdjoint gain a₀ c u₀)) (hE : E.Encloses gain a a₀ x c u₀)
    (hg : sameDeterminedReluGate F.preNorm.value F₀.preNorm.value = true) :
    let R := applyBlockAdjointSecants A A₀ D F F₀ U U₀ R₀ E
    let actual := blockAdjoint gain a x u
    R.1.Encloses actual.input ∧ R.2.Encloses (fun i j => actual.normalized i * actual.preactivation j) := by
  obtain ⟨_, ts, _, hTerms, hDiff⟩ := hD
  obtain ⟨hNorm, hZ, hX, hQ, hP, hS⟩ := hE
  let pre := dense a (rmsNorm epsilon x)
  let pre₀ := dense a₀ (rmsNorm epsilon c)
  let B := reluGateMatrix gain (rmsNorm epsilon pre₀)
  let Q := rmsAdjointStateMap pre pre₀ (B.mulVec u₀)
  let S := rmsSecant epsilon x c
  let r := (Real.sqrt (epsilon + meanSquare pre))⁻¹
  let P := rmsAdjointProjection x
  let ref := blockAdjoint gain a₀ c u₀
  let actual := blockAdjoint gain a x u
  let C := r • (P * a)
  let Δ : BoundMatrix pairs bits := fun i j => (A i j).add (A₀ i j).neg
  have hGate (j : Channel pairs) : (0 < rmsNorm epsilon pre j) ↔ (0 < rmsNorm epsilon pre₀ j) :=
    sameDeterminedReluGate_sound hF.2.1 hF₀.2.1 hg j
  have hΔ : Δ.Encloses (a - a₀) := fun i j => DyadicBounds.add_sound (hA i j) (DyadicBounds.neg_sound (hA₀ i j))
  have hAU : (BlockCoefficientColumns.ofFn A).Encloses a := fun i j => by simpa only [BlockCoefficientColumns.get_ofFn] using hA i j
  have hDU : (BoundVector.ofFn fun j => (U.get j).add (U₀.get j).neg).Encloses (u - u₀) := fun j => by
    simp only [BoundVector.get_ofFn, Pi.sub_apply, sub_eq_add_neg]
    exact DyadicBounds.add_sound (hU j) (DyadicBounds.neg_sound (hU₀ j))
  have hC := scaleColumns_sound hF.2.2 (BlockCoefficientColumns.mul_sound hP hAU)
  have hInX := BlockCoefficientColumns.add_sound hS (BlockCoefficientColumns.mul_sound hC hX)
  have hInU := BlockCoefficientColumns.add_sound hP (BlockCoefficientColumns.mul_sound hC hZ)
  have hx := differenceSumBounds_sound (transportTerms_sound hInX hTerms)
  rw [differenceSum_transport, ← hDiff] at hx
  let n₀ := rmsNorm epsilon c
  have hu := BlockCoefficientColumns.applyBounds_sound hInU hDU
  have hw := inputWeightOffsetBounds_sound hP (BlockCoefficientColumns.mul_sound hC hQ) hF₀.1.1 hR₀.2.2 hΔ
  have hIn (i : Channel pairs) : ((applyBlockAdjointSecants A A₀ D F F₀ U U₀ R₀ E).1.get i).Holds (actual.input i) := by
    rw [show actual.input i = (actual.input i - ref.input i) + ref.input i by ring]
    rw [blockAdjoint_input_compose gain a a₀ x c u u₀ hGate i]
    simp only [applyBlockAdjointSecants, BoundVector.get_ofFn, div_eq_mul_inv]
    rw [add_comm _ (ref.input i), mul_comm _ (Real.sqrt (epsilon + meanSquare x))⁻¹]
    exact DyadicBounds.add_sound (hR₀.1 i) (DyadicBounds.mul_sound hF.1.2
      (DyadicBounds.add_sound (DyadicBounds.add_sound (hu i) (hx i)) (hw i)))
  refine ⟨hIn, ?_⟩
  have hDT : (BlockCoefficientColumns.ofFn fun i j => Δ j i).Encloses ((a - a₀)ᵀ) := fun i j => by
    simpa only [BlockCoefficientColumns.get_ofFn, Matrix.transpose_apply] using hΔ j i
  have hOffset := BlockCoefficientColumns.applyBounds_sound hQ (BlockCoefficientColumns.applyBounds_sound hDT hF₀.1.1)
  have hUp := BlockCoefficientColumns.applyBounds_sound hZ hDU
  have hScale : (BoundVector.ofFn fun i => (F.inputNorm.value.get i).mul F.preNorm.inverse).Encloses
      (fun i => rmsNorm epsilon x i * r) := fun i => by
    rw [BoundVector.get_ofFn]
    exact DyadicBounds.mul_sound (hF.1.1 i) hF.2.2
  intro i j
  have hForward := combinedDifferenceBounds_sound hX hNorm hScale hR₀.2.2 hTerms i j
  rw [← hDiff] at hForward
  have hWeight := DyadicBounds.add_sound (DyadicBounds.add_sound
    (DyadicBounds.mul_sound (hF₀.1.1 i) (hR₀.2.2 j))
    (DyadicBounds.mul_sound (hScale i) (DyadicBounds.add_sound (hUp j) (hOffset j)))) hForward
  change ((applyBlockAdjointSecants A A₀ D F F₀ U U₀ R₀ E).2 i j).Holds
    (actual.normalized i * actual.preactivation j)
  convert hWeight using 1 <;> try rfl
  have hn := congrFun (rmsSecant_mulVec (eps := epsilon) (by norm_num [epsilon]) x c) i
  have hp := congrFun (blockAdjoint_pre_difference gain a a₀ x c u u₀ hGate) j
  simp only [Pi.sub_apply, Pi.smul_apply, Pi.add_apply, smul_eq_mul] at hn hp
  change rmsNorm epsilon x i * actual.preactivation j = _
  rw [← hn]
  linear_combination (rmsNorm epsilon x i) * hp

end Transformer.Rotate90.CapriMini.Paired
