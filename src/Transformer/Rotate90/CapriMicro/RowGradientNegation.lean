module

public import Transformer.Rotate90.CapriMicro.WeightNegation

/-!
# The native row gradient is odd under simultaneous negation

Source: `review/flat_spectrum.md`, *A positive rate in the opposite adaptive
direction*. The reflected logits have the same softmax cotangent. The
tied readout reverses that cotangent, and the exact reverse pass carries
the sign through the embedding and both matrices of every block.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.CapriNorm.WithEpsilon

open Landscape.Neural Scale
open CapriMini (residualGain)
open CapriMini.Paired (inputAdjoint readoutAdjoint)

section Block

open CapriMini.Paired (denseAdjoint)
open Memory (rms_neg)

theorem rmsTangent_neg_both {I : Type*} [Fintype I] (eps : ℝ) (x u : I → ℝ) :
    rmsTangent eps (-x) (-u) = -rmsTangent eps x u := by
  have hmean : meanSquare (-x) = meanSquare x := by
    simp only [meanSquare, Pi.neg_apply, neg_sq]
  unfold rmsTangent
  rw [show rmsNorm eps (-x) = -rmsNorm eps x from rms_neg eps x, hmean]
  funext i
  simp only [Pi.neg_apply, neg_mul, mul_neg, neg_neg, ← neg_div]
  congr 1
  ring

variable {C H : Type*} [Fintype H]

private theorem denseAdjoint_neg_both (A : C → H → ℝ) (v : H → ℝ) :
    denseAdjoint (fun i j => -1 * A i j) (-v) = denseAdjoint A v := by
  funext i
  simp [denseAdjoint]

theorem denseAdjoint_neg_matrix (A : C → H → ℝ) (v : H → ℝ) :
    denseAdjoint (fun i j => -A i j) v = -denseAdjoint A v := by
  funext i
  simp only [denseAdjoint, Pi.neg_apply, neg_mul, Finset.sum_neg_distrib]

variable [Fintype C]

omit [Fintype H] in
private theorem rectified_neg (w : ProjectedLayer C H) (x : C → ℝ) :
    rectified (scaleLayer (-1) (-1) w) (-x) = rectified w x := by
  unfold rectified
  rw [dense_up_neg]

private theorem downInput_neg (eps : ℝ) (w : ProjectedLayer C H) (x : C → ℝ) :
    downInput eps (scaleLayer (-1) (-1) w) (-x) = downInput eps w x := by
  simp only [downInput, rectified_neg]

private theorem downCotangent_neg (eps gain : ℝ) (w : ProjectedLayer C H) (x u : C → ℝ) :
    downCotangent eps gain (scaleLayer (-1) (-1) w) (-x) (-u) =
      -downCotangent eps gain w x u := by
  rw [downCotangent, downCotangent, downInput_neg]
  change rmsTangent eps (dense (fun j i => -1 * w.down j i) (downInput eps w x))
    (fun i => gain * -u i) = _
  rw [dense_const_mul]
  simp only [neg_one_mul, mul_neg]
  exact rmsTangent_neg_both eps _ _

private theorem upCotangent_neg (eps gain : ℝ) (w : ProjectedLayer C H) (x u : C → ℝ) :
    upCotangent eps gain (scaleLayer (-1) (-1) w) (-x) (-u) =
      upCotangent eps gain w x u := by
  simp only [upCotangent, dense_up_neg, rectified_neg, downCotangent_neg]
  have ha : denseAdjoint (scaleLayer (-1) (-1) w).down (-downCotangent eps gain w x u) =
    denseAdjoint w.down (downCotangent eps gain w x u) := denseAdjoint_neg_both _ _
  rw [ha]

/-- The implemented block reverse pass is equivariant under simultaneous
negation of its primal data and its output cotangent. -/
theorem blockPullback_neg (eps gain : ℝ) (w : ProjectedLayer C H) (x u : C → ℝ) :
    let original := blockPullback eps gain w x u
    blockPullback eps gain (scaleLayer (-1) (-1) w) (-x) (-u) =
      ⟨-original.input, fun i j => -original.up i j, fun j i => -original.down j i⟩ := by
  have ha : denseAdjoint (scaleLayer (-1) (-1) w).up (upCotangent eps gain w x u) =
      -denseAdjoint w.up (upCotangent eps gain w x u) := by
    change denseAdjoint (fun i j => -1 * w.up i j) (upCotangent eps gain w x u) = _
    simp only [neg_one_mul, denseAdjoint_neg_matrix]
  simp only [blockPullback, upCotangent_neg, downCotangent_neg, downInput_neg, ha,
    Pi.neg_apply, neg_mul, mul_neg]
  congr 1
  funext i
  rw [Pi.neg_apply, neg_add]

example (w : ProjectedLayer (Fin 2) (Fin 3)) (x u : Fin 2 → ℝ) :=
  blockPullback_neg (1 / 100000) (1 / 2) w x u

end Block

private theorem stackInputPullback_neg {C H : Type*} [Fintype C] [Fintype H]
    (eps gain : ℝ) (u : C → ℝ) (blocks : List (ProjectedLayer C H)) (x : C → ℝ) :
    stackInputPullback eps gain (-u) (blocks.map (scaleLayer (-1) (-1))) (-x) =
      -stackInputPullback eps gain u blocks x := by
  induction blocks generalizing x with
  | nil => rfl
  | cons w rest ih =>
    simp only [List.map_cons, stackInputPullback, projectedBlock_neg, ih, blockPullback_neg]

variable {pairs ffnWidth depth : ℕ+}

private theorem readoutAdjoint_neg_rows (E : Token → Channel pairs → ℝ) (d : Token → ℝ) :
    readoutAdjoint (-E) d = -readoutAdjoint E d :=
  denseAdjoint_neg_matrix (fun i q => E q i) d

private theorem inputAdjoint_neg (a b q : Token) (u : Channel pairs → ℝ) :
    inputAdjoint a b q (-u) = -inputAdjoint a b q u := by
  funext i
  simp only [inputAdjoint, rotate90_neg, Pi.neg_apply]
  split_ifs <;> ring

private theorem layerPullback_neg (eps : ℝ) (w : Weights pairs ffnWidth depth)
    (a b : Token) (d : Token → ℝ) (j : Fin (depth : ℕ)) :
    let original := layerPullback eps w a b d j
    layerPullback eps (-w) a b d j =
      ⟨-original.input, fun i k => -original.up i k, fun k i => -original.down k i⟩ := by
  simp only [layerPullback, layerInput_neg, layer_neg, projectedBlock_neg, layers_neg,
    ← List.map_drop, rows_neg, readoutAdjoint_neg_rows, stackInputPullback_neg, blockPullback_neg]

private theorem embeddingPullback_neg (eps : ℝ) (w : Weights pairs ffnWidth depth)
    (a b : Token) (d : Token → ℝ) (q : Token) :
    embeddingPullback eps (-w) a b d q = -embeddingPullback eps w a b d q := by
  let out := projectedLastState eps (residualGain depth) firstTwelveSites
    (layers w) (CapriMini.Projected.embedding w) a b
  let back := stackInputPullback eps (residualGain depth) (readoutAdjoint (rows eps w) d)
    (layers w) (tiedInput (rows eps w) a b)
  dsimp only [embeddingPullback]
  rw [projectedHidden_neg]
  simp only [rows_neg, tiedInput_neg, readoutAdjoint_neg_rows,
    layers_neg, stackInputPullback_neg, inputAdjoint_neg]
  change rmsTangent eps (-CapriMini.Projected.embedding w q)
    (fun i => d q * -out i + -(inputAdjoint a b q back i)) =
    -rmsTangent eps (CapriMini.Projected.embedding w q) (fun i => d q * out i + inputAdjoint a b q back i)
  have he : (fun i => d q * -out i + -(inputAdjoint a b q back i)) =
      -(fun i => d q * out i + inputAdjoint a b q back i) := by
    funext i
    simp only [Pi.neg_apply, neg_add, mul_neg]
  rw [he, rmsTangent_neg_both]

/-- The actual reverse pass negates each packed weight cotangent. This
uses the native ReLU pullback even when preactivations vanish. -/
theorem rowGradient_neg (eps : ℝ) (w : Weights pairs ffnWidth depth) (a b target : Token) :
    rowGradient eps (-w) a b target = -rowGradient eps w a b target := by
  unfold rowGradient
  rw [capriLogits_neg]
  funext i
  rcases i with ⟨q, i⟩ | ⟨j, ⟨i, k⟩ | ⟨k, i⟩⟩
  · simp only [rowPullbackAt, embeddingPullback_neg, Pi.neg_apply]
  · simp only [rowPullbackAt, layerPullback_neg, Pi.neg_apply]
  · simp only [rowPullbackAt, layerPullback_neg, Pi.neg_apply]

/-- In adjusted RMS units, the exact packed gradient is divided by the
same nonzero scale as the weights, with its sign retained. -/
theorem rowGradient_nonzeroScale {c : ℝ} (hc : c ≠ 0) (eps : ℝ)
    (w : Weights pairs ffnWidth depth) (a b target : Token) :
    rowGradient eps (fun i => c * w i) a b target =
      fun i => rowGradient (eps / c ^ 2) w a b target i / c := by
  rcases lt_or_gt_of_ne hc with hneg | hpos
  · have he : (fun i => c * w i) = -(fun i => (-c) * w i) := by
      funext i
      simp only [Pi.neg_apply, neg_mul, neg_neg]
    rw [he, rowGradient_neg, rowGradient_uniformScale (neg_pos.mpr hneg), neg_sq]
    funext i
    simp only [Pi.neg_apply, div_neg, neg_neg]
  · exact rowGradient_uniformScale hpos eps w a b target

example (w : Weights 8 16 4) :
    rowGradient CapriMini.epsilon (-w) 0 1 0 = -rowGradient CapriMini.epsilon w 0 1 0 :=
  rowGradient_neg CapriMini.epsilon w 0 1 0

end Transformer.Rotate90.CapriMicro.CapriNorm.WithEpsilon
