module

public import Transformer.Rotate90.CapriMicro.WeightScaleTraining

/-!
# Exact positive-epsilon scaling for Capri Micro

Source: “Can we drop the √2 from Capri-Norm’s embeddings?”
(`experiments/rotate90_analytic/blog/src/embedding-scale.ts`).
Scaling the table, Up and Down together divides the effective RMS epsilon
at each site by the square of the common factor. This is the forward
comparison needed for the fan-in representation of the seed-17 run.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Landscape.Neural Scale
open CapriMini.Projected (embedding)

/-- The mask-675 block compares the scaled matrices at epsilon `eps`
with the original matrices at epsilon `eps / c²`. -/
theorem projectedBlock_uniformScale {C H : Type*} [Fintype C] [Fintype H]
    {c : ℝ} (hc : 0 < c) (eps gain : ℝ) (w : ProjectedLayer C H) (x : C → ℝ) :
    projectedBlock eps gain firstTwelveSites (scaleLayer c c w) x =
      projectedBlock (eps / c ^ 2) gain firstTwelveSites w x := by
  rw [projectedBlock_firstTwelve_eq, projectedBlock_firstTwelve_eq]
  simp only [scaleLayer, dense_const_mul, relu_const_mul hc.le, rmsNorm_mul hc]

example (w : ProjectedLayer (Fin 2) (Fin 3)) (x : Fin 2 → ℝ) :=
  projectedBlock_uniformScale two_pos (1 / 100000) 1 w x

/-- The same scaling identity holds through any segment of the ordered stack. -/
theorem foldl_uniformScale {C H : Type*} [Fintype C] [Fintype H]
    {c : ℝ} (hc : 0 < c) (eps gain : ℝ) (layers : List (ProjectedLayer C H)) (x : C → ℝ) :
    (layers.map (scaleLayer c c)).foldl (fun v w => projectedBlock eps gain firstTwelveSites w v) x =
      layers.foldl (fun v w => projectedBlock (eps / c ^ 2) gain firstTwelveSites w v) x := by
  rw [List.foldl_map]
  simp only [projectedBlock_uniformScale hc]

example (w : ProjectedLayer (Fin 2) (Fin 3)) (x : Fin 2 → ℝ) :=
  foldl_uniformScale two_pos (1 / 100000) 1 [w, w] x

variable {pairs ffnWidth depth : ℕ+}

/-- All packed layers of a uniformly scaled Capri Micro checkpoint are
the corresponding scaled Up and Down matrices. -/
theorem layers_uniformScale (c : ℝ) (w : Weights pairs ffnWidth depth) :
    CapriNorm.layers (fun j => c * w j) = (CapriNorm.layers w).map (scaleLayer c c) := by
  simpa only [blockScale_same] using layers_blockScale c c c w

private theorem normalizedEmbedding_uniformScale {c : ℝ} (hc : 0 < c) (eps : ℝ)
    (w : Weights pairs ffnWidth depth) (q : Token) :
    normAt eps firstTwelveSites.embeddingRows (embedding (fun j => c * w j) q) =
      normAt (eps / c ^ 2) firstTwelveSites.embeddingRows (embedding w q) := by
  change rmsNorm eps (fun i => c * embedding w q i) =
    rmsNorm (eps / c ^ 2) (embedding w q)
  exact rmsNorm_mul hc eps _

/-- With the corrected RMS epsilon the two residual stacks reach the same
hidden state on each pair of operands. -/
theorem projectedHidden_uniformScale {c : ℝ} (hc : 0 < c) (eps : ℝ)
    (w : Weights pairs ffnWidth depth) (a b : Token) :
    projectedLastState eps (CapriMini.residualGain depth) firstTwelveSites
        (CapriNorm.layers (fun j => c * w j)) (embedding (fun j => c * w j)) a b =
      projectedLastState (eps / c ^ 2) (CapriMini.residualGain depth) firstTwelveSites
        (CapriNorm.layers w) (embedding w) a b := by
  unfold projectedLastState
  rw [layers_uniformScale, foldl_uniformScale hc]
  simp only [normalizedEmbedding_uniformScale hc,
    show firstTwelveSites.operandSum = false from rfl, normAt_false]

example (w : Weights 8 16 4) := projectedHidden_uniformScale two_pos (1 / 100000) w 0 1

/-- The exact-real logits agree under uniform scaling with an adjusted
RMS epsilon, including positive epsilon. -/
theorem capriLogits_uniformScale {c : ℝ} (hc : 0 < c) (eps : ℝ)
    (w : Weights pairs ffnWidth depth) :
    capriLogits eps (fun j => c * w j) = capriLogits (eps / c ^ 2) w := by
  funext a b
  unfold capriLogits projectedLogits
  simp only [normalizedEmbedding_uniformScale hc, projectedHidden_uniformScale hc,
    show firstTwelveSites.logits = false from rfl,
    show firstTwelveSites.finalState = false from rfl, normAt_false]

/-- A positive RMS epsilon on fixed weights is equivalent to the native
forward pass at the corresponding positive uniform weight scale. -/
theorem capriLogits_eq_native_scale {eps : ℝ} (heps : 0 < eps) (w : Weights pairs ffnWidth depth) :
    capriLogits eps w = CapriNorm.logits (fun i => Real.sqrt (CapriMini.epsilon / eps) * w i) := by
  have hn : 0 < CapriMini.epsilon := by norm_num [CapriMini.epsilon]
  rw [← capriLogits_epsilon, capriLogits_uniformScale (Real.sqrt_pos.2 (div_pos hn heps)),
    Real.sq_sqrt (div_nonneg hn.le heps.le)]
  congr 1
  field_simp [hn.ne', heps.ne']

example (w : Weights 8 16 4) :
    capriLogits (1 / 100000) (fun j => 2 * w j) = capriLogits (1 / 400000) w := by
  rw [capriLogits_uniformScale two_pos]
  norm_num

/-- Capri-Initialization on the same seed, with half the RMS epsilon,
reproduces the He checkpoint's unaugmented input and output scores. -/
theorem initialLogits_eq_fanIn (seed : UInt32) :
    CapriNorm.logits (initialWeights pairs ffnWidth depth seed) =
      capriLogits (CapriMini.epsilon / 2) (fanInWeights pairs ffnWidth depth seed) := by
  rw [← capriLogits_epsilon, initialWeights_eq_sqrtTwo_fanIn,
    capriLogits_uniformScale (by positivity), Real.sq_sqrt (by norm_num)]

example : CapriNorm.logits (initialWeights 8 16 4 17) =
    capriLogits (CapriMini.epsilon / 2) (fanInWeights 8 16 4 17) :=
  initialLogits_eq_fanIn 17

end Transformer.Rotate90.CapriMicro
