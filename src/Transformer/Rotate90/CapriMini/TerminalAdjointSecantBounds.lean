module

public import Transformer.Rotate90.CapriMini.ActivationEffectBounds
public import Transformer.Rotate90.CapriMini.ReadoutSecantBounds
public import Transformer.Rotate90.CapriMini.RMSAdjointSecantBounds

/-! # Compose the tied readout and terminal RMSNorm finite differences

The terminal cotangent uses a signed map of the forward activation
difference. The direct table terms combine both uses of each embedding
coordinate before multiplying by its offset.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

open Landscape.Neural Matrix

variable {pairs depth : ℕ+} {bits : ℕ}

def terminalAdjointEffectBounds (W : Coordinate pairs depth → DyadicBounds bits)
    (D : BoundForwardDifference pairs bits) (F F₀ : NormFrame pairs bits)
    (P₀ K : Vector (DyadicBounds bits) 97) (target : Token) :
    Option (BoundActivationEffect pairs bits × BoundVector pairs bits) :=
  (rmsRootSlopeBounds D.input D.center F F₀).map fun G =>
    let S := rmsSecantMatrixBounds G F F₀
    let U₀ := centeredReadoutAdjointBounds (midpointWeightBox W) P₀ target
    let V₀ := normFrameAdjoint F₀ U₀
    let B := readoutSecantColumns W P₀ K
    let P := rmsAdjointProjectionBounds F
    let C := readoutSecantChannelMatrix W B
    let effect := (rmsAdjointActivationBounds F F₀ U₀).mul S
    let T := ((P.mul C).mul S).add (subtractOuterBounds effect V₀ G)
    let offsets := Vector.ofFn fun q => BoundVector.ofFn fun i =>
      (embeddingBounds W q i).add (embeddingBounds (midpointWeightBox W) q i).neg
    let residual := lossCotangentBounds P₀ target
    let remaining := BoundReadoutWeightOffset.ofFullGrid P B F₀.value offsets residual
    (⟨T, .readout remaining, F.inverse, []⟩, V₀)

/-- Assemble the terminal effect from independently checked readout and
RMS computations so the reverse certificate can reuse their values. -/
theorem terminalAdjointEffectBounds_of_stages {W : Coordinate pairs depth → DyadicBounds bits}
    {D : BoundForwardDifference pairs bits} {F F₀ : NormFrame pairs bits}
    {P₀ K : Vector (DyadicBounds bits) 97} {target : Token}
    {G U₀ V₀ : BoundVector pairs bits} {B : Vector (BoundVector pairs bits) 97}
    {C linear : BlockCoefficientColumns pairs bits}
    {offsets : Vector (BoundVector pairs bits) 97} {remaining : BoundReadoutWeightOffset pairs bits}
    (hG : rmsRootSlopeBounds D.input D.center F F₀ = some G)
    (hU : centeredReadoutAdjointBounds (midpointWeightBox W) P₀ target = U₀)
    (hV : normFrameAdjoint F₀ U₀ = V₀)
    (hB : readoutSecantColumns W P₀ K = B) (hC : readoutSecantChannelMatrix W B = C)
    (hLinear : let S := rmsSecantMatrixBounds G F F₀
      (((rmsAdjointProjectionBounds F).mul C).mul S).add
        (subtractOuterBounds ((rmsAdjointActivationBounds F F₀ U₀).mul S) V₀ G) = linear)
    (hOffsets : (Vector.ofFn fun q => BoundVector.ofFn fun i =>
      (embeddingBounds W q i).add (embeddingBounds (midpointWeightBox W) q i).neg) = offsets)
    (hRemaining : BoundReadoutWeightOffset.ofFullGrid (rmsAdjointProjectionBounds F) B F₀.value offsets
      (lossCotangentBounds P₀ target) = remaining) :
    terminalAdjointEffectBounds W D F F₀ P₀ K target =
      some (⟨linear, .readout remaining, F.inverse, []⟩, V₀) := by
  dsimp only at hLinear
  simp only [terminalAdjointEffectBounds, hG, Option.map_some, hU, hV, hB, hC,
    hLinear, hOffsets, hRemaining]

set_option maxHeartbeats 600000 in
theorem terminalAdjointEffectBounds_sound {W : Coordinate pairs depth → DyadicBounds bits}
    {w : Weights pairs depth} {D : BoundForwardDifference pairs bits} {F F₀ : NormFrame pairs bits}
    {P₀ K : Vector (DyadicBounds bits) 97} {target : Token} {S : BoundActivationEffect pairs bits}
    {V₀ : BoundVector pairs bits} {x c : Channel pairs → ℝ} {p p₀ omega : Token → ℝ}
    (hW : ∀ k, (W k).Holds (w k)) (hX : D.input.Encloses x) (hc : D.center.Encloses c)
    (hF : F.Encloses x) (hF₀ : F₀.Encloses c) (hP₀ : ∀ q, (P₀.get q).Holds (p₀ q))
    (hSum : ∑ q, p₀ q = 1) (hK : ∀ q, (K.get q).Holds (omega q))
    (hp : let z := tiedReadout (embedding w) (rmsNorm epsilon x)
          let z₀ := tiedReadout (embedding (midpointWeights W)) (rmsNorm epsilon c)
          ∀ q, p q - p₀ q = omega q * (z q - z₀ q) - p₀ q * ∑ j, omega j * (z j - z₀ j))
    (h : terminalAdjointEffectBounds W D F F₀ P₀ K target = some (S, V₀)) :
    let V := rmsTangent x (readoutAdjoint (embedding w) (lossCotangent p target))
    let v₀ := rmsTangent c (readoutAdjoint (embedding (midpointWeights W)) (lossCotangent p₀ target))
    S.Encloses (x - c) (V - v₀) ∧ V₀.Encloses v₀ := by
  cases hG : rmsRootSlopeBounds D.input D.center F F₀ with
  | none => simp [terminalAdjointEffectBounds, hG] at h
  | some G =>
    simp only [terminalAdjointEffectBounds, hG, Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    let E := embedding w
    let E₀ := embedding (midpointWeights W)
    let d₀ := lossCotangent p₀ target
    let u₀ := readoutAdjoint E₀ d₀
    let u := readoutAdjoint E (lossCotangent p target)
    let b := readoutSecantColumn E p₀ omega
    let A : Matrix (Channel pairs) (Channel pairs) ℝ := fun i j => ∑ q, b q i * E q j
    let f := fun q i => d₀ q * (E q i - E₀ q i) +
      b q i * ∑ j, rmsNorm epsilon c j * (E q j - E₀ q j)
    have hReadout : u - u₀ = A.mulVec (rmsNorm epsilon x - rmsNorm epsilon c) + ∑ q, f q := by
      funext i
      simpa only [E, E₀, d₀, u₀, u, b, A, f, Pi.add_apply, Pi.sub_apply, readoutAdjoint,
        lossCotangent, denseAdjoint, Matrix.mulVec, dotProduct, Finset.sum_apply] using
        softmax_readout_difference E E₀ (rmsNorm epsilon x) (rmsNorm epsilon c) p p₀ omega
          (fun q : Token => if q = target then 1 else 0) hp i
    have hSlope := rmsRootSlopeBounds_sound hX hc hF hF₀ hG
    have hS := rmsSecantMatrixBounds_sound hSlope hF hF₀
    have hU := centeredReadoutAdjointBounds_sound (midpointWeightBox_sound W) hP₀ target hSum
    have hBase := normFrameAdjoint_sound hF₀ hU
    have hB := readoutSecantColumns_sound hW hP₀ hK
    have hC := readoutSecantChannelMatrix_sound hW hB
    have hProj := rmsAdjointProjectionBounds_sound hF
    have hState := subtractOuterBounds_sound
      (BlockCoefficientColumns.mul_sound (rmsAdjointActivationBounds_sound hF hF₀ hU) hS) hBase hSlope
    have hT := BlockCoefficientColumns.add_sound
        (BlockCoefficientColumns.mul_sound (BlockCoefficientColumns.mul_sound hProj hC) hS) hState
    let offsets := Vector.ofFn fun q => BoundVector.ofFn fun i =>
      (embeddingBounds W q i).add (embeddingBounds (midpointWeightBox W) q i).neg
    have hOffsets (q : Token) : (offsets.get q).Encloses (E q - E₀ q) := fun i => by
      simp only [offsets, Vector.get_ofFn, BoundVector.get_ofFn, Pi.sub_apply, sub_eq_add_neg, E, E₀]
      exact DyadicBounds.add_sound (hW (.inl (q,i))) (DyadicBounds.neg_sound (midpointWeightBox_sound W (.inl (q,i))))
    let remaining : ReadoutWeightOffset pairs :=
      ⟨rmsAdjointProjection x, b, rmsNorm epsilon c, fun q => E q - E₀ q, d₀⟩
    have hTable : (BoundReadoutWeightOffset.ofFullGrid _ _ _ offsets _).Encloses remaining :=
      BoundReadoutWeightOffset.ofFullGrid_sound hProj hB hF₀.1 hOffsets
        (lossCotangentBounds_sound hP₀ target)
    let T := rmsAdjointProjection x * A * rmsSecant epsilon x c + rmsAdjointStateMap x c u₀
    let scale := (Real.sqrt (epsilon + meanSquare x))⁻¹
    refine ⟨⟨T, remaining.value, scale, [], hT, ⟨remaining, hTable, rfl⟩, hF.2, .nil, ?_⟩, hBase⟩
    funext i
    simp only [blockWeightOffsetSum, List.map_nil, List.sum_nil, add_zero, Pi.sub_apply,
      Pi.smul_apply, Pi.add_apply, smul_eq_mul]
    change rmsTangent x u i - rmsTangent c u₀ i = scale * (T.mulVec (x - c) i + remaining.value i)
    rw [rmsTangent_transport_compose x c u u₀ A f hReadout i]
    simp only [T, scale, ReadoutWeightOffset.value, remaining, Matrix.mulVec_sum, Finset.sum_apply,
      div_eq_mul_inv, f, Pi.sub_apply]
    ring

def terminalAdjointSecantBounds (W : Coordinate pairs depth → DyadicBounds bits)
    (D : BoundForwardDifference pairs bits) (F F₀ : NormFrame pairs bits)
    (P₀ K : Vector (DyadicBounds bits) 97) (target : Token) :
    Option (BoundVector pairs bits × BoundAdjointReference pairs bits) :=
  (terminalAdjointEffectBounds W D F F₀ P₀ K target).map fun (S, V₀) =>
    (S.withReference D V₀, ⟨V₀, some S⟩)

theorem terminalAdjointSecantBounds_sound {W : Coordinate pairs depth → DyadicBounds bits}
    {w : Weights pairs depth} {D : BoundForwardDifference pairs bits} {F F₀ : NormFrame pairs bits}
    {P₀ K : Vector (DyadicBounds bits) 97} {target : Token} {V : BoundVector pairs bits}
    {R₀ : BoundAdjointReference pairs bits}
    {x c : Channel pairs → ℝ} {p p₀ omega : Token → ℝ}
    (hW : ∀ k, (W k).Holds (w k)) (hD : D.EnclosesAt x c)
    (hF : F.Encloses x) (hF₀ : F₀.Encloses c) (hP₀ : ∀ q, (P₀.get q).Holds (p₀ q))
    (hSum : ∑ q, p₀ q = 1) (hK : ∀ q, (K.get q).Holds (omega q))
    (hp : let z := tiedReadout (embedding w) (rmsNorm epsilon x)
          let z₀ := tiedReadout (embedding (midpointWeights W)) (rmsNorm epsilon c)
          ∀ q, p q - p₀ q = omega q * (z q - z₀ q) - p₀ q * ∑ j, omega j * (z j - z₀ j))
    (h : terminalAdjointSecantBounds W D F F₀ P₀ K target = some (V, R₀)) :
    let v := rmsTangent x (readoutAdjoint (embedding w) (lossCotangent p target))
    let v₀ := rmsTangent c (readoutAdjoint (embedding (midpointWeights W)) (lossCotangent p₀ target))
    V.Encloses v ∧ R₀.Encloses (x - c) v v₀ := by
  cases hEffect : terminalAdjointEffectBounds W D F F₀ P₀ K target with
  | none => simp [terminalAdjointSecantBounds, hEffect] at h
  | some answer =>
    obtain ⟨S, V₀⟩ := answer
    simp only [terminalAdjointSecantBounds, hEffect, Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    have hS := terminalAdjointEffectBounds_sound hW hD.1 hD.2.choose_spec.1 hF hF₀ hP₀ hSum hK hp hEffect
    refine ⟨BoundActivationEffect.withReference_sound hD hS.1 hS.2, hS.2, ?_⟩
    intro E hE
    cases hE
    exact hS.1

end Transformer.Rotate90.CapriMini.Paired
