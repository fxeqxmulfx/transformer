module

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

def projectedTableEffectBounds (P : BlockCoefficientColumns pairs bits)
    (B H V : BoundVector pairs bits) (D : DyadicBounds bits) : BoundVector pairs bits :=
  let projected := P.applyBounds B
  BoundVector.ofFn fun i => DyadicBounds.dotBounds (fun j =>
    (D.mul (P.get i j)).add ((projected.get i).mul (H.get j))) V.get

theorem projectedTableEffectBounds_sound {P : BlockCoefficientColumns pairs bits} {B H V : BoundVector pairs bits}
    {D : DyadicBounds bits} {p : Matrix (Channel pairs) (Channel pairs) ℝ}
    {b h v : Channel pairs → ℝ} {d : ℝ}
    (hP : P.Encloses p) (hB : B.Encloses b) (hH : H.Encloses h) (hV : V.Encloses v) (hD : D.Holds d) :
    (projectedTableEffectBounds P B H V D).Encloses
      (p.mulVec fun j => d * v j + b j * ∑ k, h k * v k) := by
  rw [← projectedReadoutTableMatrix_mulVec]
  intro i
  rw [projectedTableEffectBounds, BoundVector.get_ofFn]
  exact DyadicBounds.dotBounds_sound (fun j =>
    DyadicBounds.add_sound (DyadicBounds.mul_sound hD (hP i j))
      (DyadicBounds.mul_sound (BlockCoefficientColumns.applyBounds_sound hP hB i) (hH j))) hV

def terminalAdjointSecantBounds (W : Coordinate pairs depth → DyadicBounds bits)
    (D : BoundForwardDifference pairs bits) (F F₀ : NormFrame pairs bits)
    (P₀ K : Vector (DyadicBounds bits) 97) (target : Token) :
    Option (BoundVector pairs bits × BoundVector pairs bits) :=
  (rmsRootSlopeBounds D.input D.center F F₀).map fun G =>
    let S := rmsSecantMatrixBounds G F F₀
    let U₀ := centeredReadoutAdjointBounds (midpointWeightBox W) P₀ target
    let V₀ := normFrameAdjoint F₀ U₀
    let B := readoutSecantColumns W P₀ K
    let P := rmsAdjointProjectionBounds F
    let C := readoutSecantChannelMatrix W B
    let effect := (rmsAdjointActivationBounds F F₀ U₀).mul S
    let T := ((P.mul C).mul S).add (subtractOuterBounds effect V₀ G)
    let activation := differenceSumBounds (D.terms.map fun t => (T.mul t.1, t.2))
    let offsets := Vector.ofFn fun q => BoundVector.ofFn fun i =>
      (embeddingBounds W q i).add (embeddingBounds (midpointWeightBox W) q i).neg
    let residual := lossCotangentBounds P₀ target
    let table := Vector.ofFn fun q =>
      projectedTableEffectBounds P (B.get q) F₀.value (offsets.get q) (residual.get q)
    (BoundVector.ofFn fun i => (V₀.get i).add
      (F.inverse.mul ((activation.get i).add (DyadicBounds.sum fun q : Token => (table.get q).get i))), V₀)

theorem terminalAdjointSecantBounds_sound {W : Coordinate pairs depth → DyadicBounds bits}
    {w : Weights pairs depth} {D : BoundForwardDifference pairs bits} {F F₀ : NormFrame pairs bits}
    {P₀ K : Vector (DyadicBounds bits) 97} {target : Token} {V V₀ : BoundVector pairs bits}
    {x c : Channel pairs → ℝ} {ts : List (DifferenceTerm pairs)} {p p₀ omega : Token → ℝ}
    (hW : ∀ k, (W k).Holds (w k)) (hX : D.input.Encloses x) (hc : D.center.Encloses c)
    (hTerms : List.Forall₂ BoundDifferenceTerm.Encloses D.terms ts) (hDifference : x - c = differenceSum ts)
    (hF : F.Encloses x) (hF₀ : F₀.Encloses c) (hP₀ : ∀ q, (P₀.get q).Holds (p₀ q))
    (hSum : ∑ q, p₀ q = 1) (hK : ∀ q, (K.get q).Holds (omega q))
    (hp : let z := tiedReadout (embedding w) (rmsNorm epsilon x)
          let z₀ := tiedReadout (embedding (midpointWeights W)) (rmsNorm epsilon c)
          ∀ q, p q - p₀ q = omega q * (z q - z₀ q) - p₀ q * ∑ j, omega j * (z j - z₀ j))
    (h : terminalAdjointSecantBounds W D F F₀ P₀ K target = some (V, V₀)) :
    V.Encloses (rmsTangent x (readoutAdjoint (embedding w) (lossCotangent p target))) ∧
      V₀.Encloses (rmsTangent c (readoutAdjoint (embedding (midpointWeights W)) (lossCotangent p₀ target))) := by
  cases hG : rmsRootSlopeBounds D.input D.center F F₀ with
  | none => simp [terminalAdjointSecantBounds, hG] at h
  | some G =>
    simp only [terminalAdjointSecantBounds, hG, Option.map_some, Option.some.injEq, Prod.mk.injEq] at h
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
    have hActivation := differenceSumBounds_sound (transportTerms_sound hT hTerms)
    rw [differenceSum_transport, ← hDifference] at hActivation
    let offsets := Vector.ofFn fun q => BoundVector.ofFn fun i =>
      (embeddingBounds W q i).add (embeddingBounds (midpointWeightBox W) q i).neg
    have hOffsets (q : Token) : (offsets.get q).Encloses (E q - E₀ q) := fun i => by
      simp only [offsets, Vector.get_ofFn, BoundVector.get_ofFn, Pi.sub_apply, sub_eq_add_neg, E, E₀]
      exact DyadicBounds.add_sound (hW (.inl (q,i))) (DyadicBounds.neg_sound (midpointWeightBox_sound W (.inl (q,i))))
    let P := rmsAdjointProjectionBounds F
    let B := readoutSecantColumns W P₀ K
    let residual := lossCotangentBounds P₀ target
    let table := Vector.ofFn fun q =>
      projectedTableEffectBounds P (B.get q) F₀.value (offsets.get q) (residual.get q)
    have hTable (q : Token) :
        (projectedTableEffectBounds P (B.get q) F₀.value (offsets.get q) (residual.get q)).Encloses
          ((rmsAdjointProjection x).mulVec (f q)) :=
      projectedTableEffectBounds_sound hProj (hB q) hF₀.1 (hOffsets q)
        (lossCotangentBounds_sound hP₀ target q)
    refine ⟨fun i => ?_, hBase⟩
    have hSum : (DyadicBounds.sum fun q : Token => (table.get q).get i).Holds
        (∑ q, (rmsAdjointProjection x).mulVec (f q) i) := by
      apply DyadicBounds.sum_sound
      intro q
      simpa only [table, Vector.get_ofFn] using hTable q i
    rw [BoundVector.get_ofFn, rmsTangent_transport_compose x c u u₀ A f hReadout i]
    rw [div_eq_mul_inv, mul_comm _ (Real.sqrt (epsilon + meanSquare x))⁻¹]
    exact DyadicBounds.add_sound (hBase i) (DyadicBounds.mul_sound hF.2
      (DyadicBounds.add_sound (hActivation i) hSum))

end Transformer.Rotate90.CapriMini.Paired
