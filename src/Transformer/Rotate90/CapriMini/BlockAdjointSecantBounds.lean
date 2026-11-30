module

public import Transformer.Rotate90.CapriMini.AdjointDifferenceTerms
public import Transformer.Rotate90.CapriMini.BlockAdjointSecantFrames
public import Transformer.Rotate90.CapriMini.ActivationEffectBounds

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

def addWeightMap (L U : BlockCoefficientColumns pairs bits)
    (incoming : BoundBlockIncoming pairs bits) : BlockCoefficientColumns pairs bits :=
  incoming.weightMap.elim L fun K => L.add (scaleColumns incoming.activation.scale (U.mulForDifference K))

private theorem addWeightMap_sound {L U : BlockCoefficientColumns pairs bits}
    {incoming : BoundBlockIncoming pairs bits} {l u k : Matrix (Channel pairs) (Channel pairs) ℝ} {t : ℝ}
    (hL : L.Encloses l) (hU : U.Encloses u) (ht : incoming.activation.scale.Holds t)
    (hK : incoming.weightMap.elim (k = 0) (·.Encloses k)) :
    (addWeightMap L U incoming).Encloses (l + t • (u * k)) := by
  cases h : incoming.weightMap with
  | none =>
    simp only [h, Option.elim_none] at hK
    simpa only [addWeightMap, h, Option.elim_none, hK, mul_zero, smul_zero, add_zero] using hL
  | some K =>
    simp only [h, Option.elim_some] at hK
    simpa only [addWeightMap, h, Option.elim_some] using BlockCoefficientColumns.add_sound hL
      (scaleColumns_sound ht (BlockCoefficientColumns.mulForDifference_sound hU hK))

private theorem combineIncoming {C : Type*} [Fintype C]
    {dx df du r f : C → ℝ} {J K U X L : Matrix C C ℝ} {t : ℝ}
    (hu : du = t • (J.mulVec dx + (r + K.mulVec df))) :
    U.mulVec du + X.mulVec dx + (L.mulVec df + f) =
      (X + t • (U * J)).mulVec dx +
        (t • U.mulVec r + ((L + t • (U * K)).mulVec df + f)) := by
  simp only [hu, Matrix.mulVec_smul, Matrix.mulVec_add, Matrix.mulVec_mulVec, Matrix.add_mulVec,
    Matrix.smul_mulVec, smul_add]
  abel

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
    (incoming : BoundBlockIncoming pairs bits) (R₀ : BoundBlockAdjoint pairs bits)
    (E : BlockAdjointSecantFrames pairs bits) : BoundActivationEffect pairs bits × BoundMatrix pairs bits :=
  let Δ : BoundMatrix pairs bits := fun i j => (A i j).add (A₀ i j).neg
  let P := E.inputProjection
  let C := scaleColumns F.preNorm.inverse (P.mul (.ofFn A))
  let xMap := E.inputState.add (C.mul E.preState)
  let uMap := P.add (C.mul E.preUpstream)
  let upstream := incoming.activation
  let inputMap := xMap.add (scaleColumns upstream.scale (uMap.mul upstream.linear))
  let uEffect := uMap.scaledApply upstream.scale upstream.remainder
  let inputWeightMap := addWeightMap (C.mul E.preWeight) uMap incoming
  let wEffect := inputWeightOffsetBounds P inputWeightMap F₀.inputNorm.value R₀.preactivation Δ
  let inputRemainder := BoundVector.ofFn fun i => (uEffect.get i).add (wEffect.get i)
  let nScaled := BoundVector.ofFn fun i => (F.inputNorm.value.get i).mul F.preNorm.inverse
  let qOffset := (BlockCoefficientColumns.ofFn fun i j => Δ j i).applyBounds F₀.inputNorm.value
  let preOffset := (addWeightMap E.preWeight E.preUpstream incoming).applyForDifference qOffset
  let preMap := E.preState.add (scaleColumns upstream.scale (E.preUpstream.mul upstream.linear))
  let preUp := E.preUpstream.scaledApply upstream.scale upstream.remainder
  let viaForward := combinedDifferenceBounds preMap E.norm nScaled R₀.preactivation D.terms
  let weights : BoundMatrix pairs bits := fun i j =>
    (((F₀.inputNorm.value.get i).mul (R₀.preactivation.get j)).add
      ((nScaled.get i).mul ((preUp.get j).add (preOffset.get j)))).add (viaForward.get i j)
  (⟨inputMap, inputRemainder, F.inputNorm.inverse⟩, weights)

theorem applyBlockAdjointSecants_sound {gain : ℝ} {A A₀ : BoundMatrix pairs bits}
    {D : BoundForwardDifference pairs bits} {F F₀ : BlockFrame pairs bits}
    {incoming : BoundBlockIncoming pairs bits} {R₀ : BoundBlockAdjoint pairs bits}
    {E : BlockAdjointSecantFrames pairs bits}
    {a a₀ : Matrix (Channel pairs) (Channel pairs) ℝ} {x c u u₀ : Channel pairs → ℝ}
    (hA : A.Encloses a) (hA₀ : A₀.Encloses a₀) (hD : D.EnclosesAt x c)
    (hF : F.Encloses a x) (hF₀ : F₀.Encloses a₀ c)
    (hU : incoming.Encloses (x - c) ((a - a₀)ᵀ.mulVec (rmsNorm epsilon c)) (u - u₀))
    (hR₀ : R₀.Encloses (blockAdjoint gain a₀ c u₀)) (hE : E.Encloses gain a a₀ x c u₀)
    (hg : sameDeterminedReluGate F.preNorm.value F₀.preNorm.value = true) :
    let R := applyBlockAdjointSecants A A₀ D F F₀ incoming R₀ E
    let actual := blockAdjoint gain a x u
    R.1.Encloses (x - c) (actual.input - (blockAdjoint gain a₀ c u₀).input) ∧
      R.2.Encloses (fun i j => actual.normalized i * actual.preactivation j) := by
  obtain ⟨_, ts, _, hTerms, hDiff⟩ := hD
  obtain ⟨hNorm, hZ, hX, hQ, hP, hS⟩ := hE
  obtain ⟨J, K, rem, t, hJ, hK, hRem, ht, hDifference⟩ := hU
  let pre := dense a (rmsNorm epsilon x)
  let pre₀ := dense a₀ (rmsNorm epsilon c)
  let B := reluGateMatrix gain (rmsNorm epsilon pre₀)
  let Q := rmsAdjointStateMap pre pre₀ (B.mulVec u₀)
  let S := rmsSecant epsilon x c
  let r := (Real.sqrt (epsilon + meanSquare pre))⁻¹
  let P := rmsAdjointProjection x
  let Z := rmsAdjointProjection pre * B
  let ref := blockAdjoint gain a₀ c u₀
  let actual := blockAdjoint gain a x u
  let C := r • (P * a)
  let preState := Q * aᵀ * S
  let inputState := rmsAdjointStateMap x c (u₀ + a₀.mulVec ref.preactivation) + C * preState
  let inputUpstream := P + C * Z
  let inputWeightMap := C * Q + t • (inputUpstream * K)
  let inputOffset := fun i => ∑ j, ∑ k,
    (inputWeightMap i k * rmsNorm epsilon c j + P i j * ref.preactivation k) * (a - a₀) j k
  let Δ : BoundMatrix pairs bits := fun i j => (A i j).add (A₀ i j).neg
  have hGate (j : Channel pairs) : (0 < rmsNorm epsilon pre j) ↔ (0 < rmsNorm epsilon pre₀ j) :=
    sameDeterminedReluGate_sound hF.2.1 hF₀.2.1 hg j
  have hΔ : Δ.Encloses (a - a₀) := fun i j => DyadicBounds.add_sound (hA i j) (DyadicBounds.neg_sound (hA₀ i j))
  have hAU : (BlockCoefficientColumns.ofFn A).Encloses a := fun i j => by simpa only [BlockCoefficientColumns.get_ofFn] using hA i j
  have hC := scaleColumns_sound hF.2.2 (BlockCoefficientColumns.mul_sound hP hAU)
  have hInX := BlockCoefficientColumns.add_sound hS (BlockCoefficientColumns.mul_sound hC hX)
  have hInU := BlockCoefficientColumns.add_sound hP (BlockCoefficientColumns.mul_sound hC hZ)
  have hInputMap := BlockCoefficientColumns.add_sound hInX
    (scaleColumns_sound ht (BlockCoefficientColumns.mul_sound hInU hJ))
  have hu := BlockCoefficientColumns.scaledApply_sound hInU ht hRem
  have hw := inputWeightOffsetBounds_sound hP
    (addWeightMap_sound (BlockCoefficientColumns.mul_sound hC hQ) hInU ht hK) hF₀.1.1 hR₀.2.2 hΔ
  refine ⟨⟨inputState + t • (inputUpstream * J), t • inputUpstream.mulVec rem + inputOffset,
    _, hInputMap, ?_, hF.1.2, ?_⟩, ?_⟩
  · intro i
    simpa only [applyBlockAdjointSecants, BoundVector.get_ofFn, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
      using DyadicBounds.add_sound (hu i) (hw i)
  · have hMix := combineIncoming (U := inputUpstream) (X := inputState) (L := C * Q)
      (f := P.mulVec ((a - a₀).mulVec ref.preactivation)) hDifference
    funext i
    have hi := congrFun hMix i
    simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul] at hi
    rw [sharedMatrixOffset, sharedMatrixOffset] at hi
    simp only [Pi.sub_apply, Pi.smul_apply, Pi.add_apply, smul_eq_mul]
    rw [blockAdjoint_input_compose gain a a₀ x c u u₀ hGate i, div_eq_inv_mul]
    exact congrArg ((Real.sqrt (epsilon + meanSquare x))⁻¹ * ·) hi
  have hDT : (BlockCoefficientColumns.ofFn fun i j => Δ j i).Encloses ((a - a₀)ᵀ) := fun i j => by
    simpa only [BlockCoefficientColumns.get_ofFn, Matrix.transpose_apply] using hΔ j i
  have hOffset := BlockCoefficientColumns.applyForDifference_sound (addWeightMap_sound hQ hZ ht hK)
    (BlockCoefficientColumns.applyBounds_sound hDT hF₀.1.1)
  have hUp := BlockCoefficientColumns.scaledApply_sound hZ ht hRem
  have hPreMap := BlockCoefficientColumns.add_sound hX
    (scaleColumns_sound ht (BlockCoefficientColumns.mul_sound hZ hJ))
  have hScale : (BoundVector.ofFn fun i => (F.inputNorm.value.get i).mul F.preNorm.inverse).Encloses
      (fun i => rmsNorm epsilon x i * r) := fun i => by
    rw [BoundVector.get_ofFn]
    exact DyadicBounds.mul_sound (hF.1.1 i) hF.2.2
  intro i j
  have hForward := combinedDifferenceBounds_sound hPreMap hNorm hScale hR₀.2.2 hTerms i j
  rw [← hDiff] at hForward
  have hWeight := DyadicBounds.add_sound (DyadicBounds.add_sound
    (DyadicBounds.mul_sound (hF₀.1.1 i) (hR₀.2.2 j))
    (DyadicBounds.mul_sound (hScale i) (DyadicBounds.add_sound (hUp j) (hOffset j)))) hForward
  change ((applyBlockAdjointSecants A A₀ D F F₀ incoming R₀ E).2 i j).Holds
    (actual.normalized i * actual.preactivation j)
  convert hWeight using 1 <;> try rfl
  have hn := congrFun (rmsSecant_mulVec (eps := epsilon) (by norm_num [epsilon]) x c) i
  have hp := congrFun (blockAdjoint_pre_difference gain a a₀ x c u u₀ hGate) j
  have hMix := congrFun
    (combineIncoming (U := Z) (X := preState) (L := Q) (f := 0) hDifference) j
  simp only [Pi.sub_apply, Pi.smul_apply, Pi.add_apply, smul_eq_mul] at hn hp
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, add_zero] at hMix
  rw [hMix] at hp
  change rmsNorm epsilon x i * actual.preactivation j = _
  rw [← hn]
  linear_combination (rmsNorm epsilon x i) * hp

end Transformer.Rotate90.CapriMini.Paired
