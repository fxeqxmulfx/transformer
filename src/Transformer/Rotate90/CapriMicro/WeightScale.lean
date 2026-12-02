module

public import Transformer.Rotate90.CapriMicro.EmbeddingScaleTraining

/-!
# Capri-norm ignores the scale of every weight matrix

Source: “Can we drop the √2 from Capri-norm’s embeddings?” in
`experiments/rotate90_analytic/blog/src/embedding-scale.ts`.

Capri-norm applies RMSNorm after ReLU and after Down. ReLU is positively homogeneous, so with
epsilon zero a factor `u > 0` on Up passes through ReLU and the norm after ReLU removes it; the
norm after Down removes a factor `d > 0` on Down (`projectedBlock_scaleLayer`). With the
normalized table rows, the epsilon-zero logits ignore independent positive factors on the
table, on every Up matrix and on every Down matrix (`capriLogits_zero_blockScale`).
`WeightScaleTraining` turns this into AdamW with shared settings.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Landscape.Neural Scale Grokking.AdamW
open CapriMini.Projected (embedding)

/-- A common factor on a dense matrix comes out of its product. -/
theorem dense_const_mul {A B : Type*} [Fintype A] (c : ℝ) (M : A → B → ℝ) (v : A → ℝ) :
    dense (fun i j => c * M i j) v = fun j => c * dense M v j := by
  funext j
  simp only [dense, Finset.mul_sum]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- ReLU commutes with a nonnegative factor. -/
theorem relu_const_mul {B : Type*} {c : ℝ} (hc : 0 ≤ c) (y : B → ℝ) :
    (fun j => max 0 (c * y j)) = fun j => c * max 0 (y j) := by
  funext j
  rw [mul_max_of_nonneg _ _ hc, mul_zero]

theorem normAt_true {I : Type*} [Fintype I] (eps : ℝ) (x : I → ℝ) :
    normAt eps true x = rmsNorm eps x :=
  rfl

section Block

variable {C H : Type*} [Fintype C] [Fintype H]

/-- Multiply every entry of Up by `u` and every entry of Down by `d`. -/
def scaleLayer (u d : ℝ) (w : ProjectedLayer C H) : ProjectedLayer C H :=
  ⟨fun i j => u * w.up i j, fun j i => d * w.down j i⟩

variable {u d : ℝ} (hu : 0 < u) (hd : 0 < d) (gain : ℝ) {sites : ProjectedSites}
  (hbefore : sites.beforeRelu = false) (hafter : sites.afterRelu = true)
  (hdown : sites.downOutput = true)
include hu hd hbefore hafter hdown

/-- With epsilon zero, RMSNorm after ReLU and after Down remove positive factors on Up and
Down from the scaled write. -/
theorem projectedScaledWrite_scaleLayer (w : ProjectedLayer C H) (x : C → ℝ) :
    projectedScaledWrite 0 gain sites (scaleLayer u d w) x =
      projectedScaledWrite 0 gain sites w x := by
  unfold projectedScaledWrite projectedDown scaleLayer
  simp only [hbefore, hafter, hdown, normAt_false, normAt_true, dense_const_mul,
    relu_const_mul hu.le, rmsNorm_mul hu, rmsNorm_mul hd, zero_div]

theorem projectedBlock_scaleLayer (w : ProjectedLayer C H) (x : C → ℝ) :
    projectedBlock 0 gain sites (scaleLayer u d w) x = projectedBlock 0 gain sites w x := by
  simp only [projectedBlock, projectedWrite,
    projectedScaledWrite_scaleLayer hu hd gain hbefore hafter hdown]

theorem foldl_scaleLayer (layers : List (ProjectedLayer C H)) (x : C → ℝ) :
    (layers.map (scaleLayer u d)).foldl (fun x w => projectedBlock 0 gain sites w x) x =
      layers.foldl (fun x w => projectedBlock 0 gain sites w x) x := by
  rw [List.foldl_map]
  simp only [projectedBlock_scaleLayer hu hd gain hbefore hafter hdown]

/-- With epsilon zero and normalized table rows, the projected logits ignore a factor
`e > 0` on the table and factors `u, d > 0` on every Up and Down. -/
theorem projectedLogits_zero_scale {K V : Type*} [Fintype K] [Fintype V] {e : ℝ} (he : 0 < e)
    (hrows : sites.embeddingRows = true) (layers : List (ProjectedLayer (Channels K) H))
    (E : V → Channels K → ℝ) (a b : V) :
    projectedLogits 0 gain sites (layers.map (scaleLayer u d)) (fun q i => e * E q i) a b =
      projectedLogits 0 gain sites layers E a b := by
  rw [projectedLogits_zero_mul he gain hrows]
  simp only [projectedLogits, projectedLastState,
    foldl_scaleLayer hu hd gain hbefore hafter hdown]

end Block

variable {pairs ffnWidth depth : ℕ+}

/-- Factor `e` on the table, `u` on every Up entry and `d` on every Down entry. -/
def blockScale (e u d : ℝ) : Coordinate pairs ffnWidth depth → ℝ
  | .inl _ => e
  | .inr (_, .inl _) => u
  | .inr (_, .inr _) => d

theorem layers_blockScale (e u d : ℝ) (w : Weights pairs ffnWidth depth) :
    CapriNorm.layers (fun j => blockScale e u d j * w j) =
      (CapriNorm.layers w).map (scaleLayer u d) := by
  rw [CapriNorm.layers, CapriNorm.layers, List.map_ofFn]
  rfl

/-- With epsilon zero, Capri-norm's logits ignore positive factors on the table, on Up and on
Down. -/
theorem capriLogits_zero_blockScale {e u d : ℝ} (he : 0 < e) (hu : 0 < u) (hd : 0 < d)
    (w : Weights pairs ffnWidth depth) :
    capriLogits 0 (fun j => blockScale e u d j * w j) = capriLogits 0 w := by
  funext a b
  rw [capriLogits, capriLogits, layers_blockScale]
  exact projectedLogits_zero_scale hu hd _ (by decide) (by decide) (by decide) he (by decide)
    _ _ a b


example : (fun j : Fin 2 => max (0 : ℝ) (2 * ![-3, 1] j)) = fun j => 2 * max 0 (![-3, 1] j) :=
  relu_const_mul two_pos.le _

example (w : ProjectedLayer (Fin 2) (Fin 3)) (x : Fin 2 → ℝ) :
    projectedBlock 0 (1 / 4) firstTwelveSites (scaleLayer 2 3 w) x =
      projectedBlock 0 (1 / 4) firstTwelveSites w x :=
  projectedBlock_scaleLayer two_pos three_pos _ (by decide) (by decide) (by decide) w x

example (E : Fin 3 → Channels (Fin 2) → ℝ) :
    projectedLogits 0 1 firstTwelveSites
        (([] : List (ProjectedLayer (Channels (Fin 2)) (Fin 4))).map (scaleLayer 2 3))
        (fun q i => 5 * E q i) 0 1 =
      projectedLogits 0 1 firstTwelveSites
        ([] : List (ProjectedLayer (Channels (Fin 2)) (Fin 4))) E 0 1 :=
  projectedLogits_zero_scale two_pos three_pos 1 (by decide) (by decide) (by decide)
    (by norm_num) (by decide) [] E 0 1

example (w : Weights 16 32 8) :
    capriLogits 0 (fun j => blockScale (Real.sqrt 2) 2 3 j * w j) = capriLogits 0 w :=
  capriLogits_zero_blockScale (by positivity) two_pos three_pos w

end Transformer.Rotate90.CapriMicro
