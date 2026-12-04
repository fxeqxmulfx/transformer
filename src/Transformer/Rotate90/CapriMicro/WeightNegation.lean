module

public import Transformer.Rotate90.CapriMicro.FiniteEpsilonRowGradient
public import Transformer.Rotate90.CapriMicro.RowAdjointContinuity
public import Transformer.Rotate90.Memory.Symmetry

/-!
# Simultaneous sign reversal in mask 675

Sources: `review/flat_spectrum.md`, *A positive rate in the opposite adaptive
direction*, and `review/schedule_free/training.md`, M3. Negating the
tied rows and both matrices of every block changes the signs of the
residual stream but leaves the ReLU preactivations and logits unchanged.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Landscape.Neural Scale
open Memory (rms_neg dense_neg_both)
open CapriMini (residualGain)

theorem rotate90_neg {K : Type*} (v : Channels K → ℝ) :
    rotate90 (-v) = -rotate90 v := by
  funext i
  simp only [rotate90, Pi.neg_apply]
  split <;> simp

theorem tiedInput_neg {V K : Type*} (E : V → Channels K → ℝ) (a b : V) :
    tiedInput (-E) a b = -tiedInput E a b := by
  funext i
  change -E a i + rotate90 (-E b) i = -(E a i + rotate90 (E b) i)
  rw [rotate90_neg, Pi.neg_apply, neg_add]

variable {C H : Type*} [Fintype C] [Fintype H]

omit [Fintype H] in
/-- Negating the Up matrix and the residual input leaves the ReLU
activation unchanged, including at zero. -/
theorem dense_up_neg (w : ProjectedLayer C H) (x : C → ℝ) :
    dense (scaleLayer (-1) (-1) w).up (-x) = dense w.up x := by
  change dense (fun i j => -1 * w.up i j) (fun i => -x i) = _
  simp only [neg_one_mul, dense_neg_both]

/-- A block sends a negated residual stream to the negated output
when both the Up and Down matrices are negated. -/
theorem projectedBlock_neg (eps gain : ℝ) (w : ProjectedLayer C H) (x : C → ℝ) :
    projectedBlock eps gain firstTwelveSites (scaleLayer (-1) (-1) w) (-x) =
      -projectedBlock eps gain firstTwelveSites w x := by
  have hd (v : H → ℝ) : dense (scaleLayer (-1) (-1) w).down v =
      fun i => -dense w.down v i := by
    change dense (fun i j => -1 * w.down i j) v = _
    rw [dense_const_mul]
    simp only [neg_one_mul]
  rw [projectedBlock_firstTwelve_eq, projectedBlock_firstTwelve_eq]
  simp only [dense_up_neg, hd, rms_neg]
  funext i
  simp only [Pi.neg_apply, neg_add, mul_neg]

theorem foldl_neg (eps gain : ℝ) (layers : List (ProjectedLayer C H)) (x : C → ℝ) :
    (layers.map (scaleLayer (-1) (-1))).foldl
      (fun v w => projectedBlock eps gain firstTwelveSites w v) (-x) =
      -(layers.foldl (fun v w => projectedBlock eps gain firstTwelveSites w v) x) := by
  induction layers generalizing x with
  | nil => rfl
  | cons w rest ih => simp only [List.map_cons, List.foldl_cons, projectedBlock_neg, ih]

variable {pairs ffnWidth depth : ℕ+}

theorem layers_neg (w : Weights pairs ffnWidth depth) :
    CapriNorm.layers (-w) = (CapriNorm.layers w).map (scaleLayer (-1) (-1)) := by
  change CapriNorm.layers (fun i => -w i) = _
  simpa only [neg_one_mul] using layers_uniformScale (-1) w

theorem layer_neg (w : Weights pairs ffnWidth depth) (j : Fin (depth : ℕ)) :
    CapriNorm.layer (-w) j = scaleLayer (-1) (-1) (CapriNorm.layer w j) := by
  have h : CapriNorm.layer (fun i => -1 * w i) j =
      scaleLayer (-1) (-1) (CapriNorm.layer w j) := rfl
  change CapriNorm.layer (fun i => -w i) j = _
  simpa only [neg_one_mul] using h

theorem CapriNorm.WithEpsilon.rows_neg (eps : ℝ) (w : Weights pairs ffnWidth depth) :
    CapriNorm.WithEpsilon.rows eps (-w) = -CapriNorm.WithEpsilon.rows eps w := by
  funext q
  change rmsNorm eps (fun i => -CapriMini.Projected.embedding w q i) =
    fun i => -rmsNorm eps (CapriMini.Projected.embedding w q) i
  exact rms_neg eps (CapriMini.Projected.embedding w q)

theorem CapriNorm.WithEpsilon.layerInput_neg (eps : ℝ) (w : Weights pairs ffnWidth depth)
    (a b : Token) (j : Fin (depth : ℕ)) :
    layerInput eps (-w) a b j = -layerInput eps w a b j := by
  rw [layerInput, layerInput, layers_neg, ← List.map_take, rows_neg, tiedInput_neg, foldl_neg]

/-- Reflection preserves every original ReLU preactivation in a row. -/
theorem CapriNorm.reluPreactivation_neg (w : Weights pairs ffnWidth depth)
    (a b : Token) (j : Fin (depth : ℕ)) (i : Inner ffnWidth) :
    reluPreactivation (-w) a b j i = reluPreactivation w a b j i := by
  change dense (layer (-w) j).up (WithEpsilon.layerInput CapriMini.epsilon (-w) a b j) i =
    dense (layer w j).up (WithEpsilon.layerInput CapriMini.epsilon w a b j) i
  rw [layer_neg, WithEpsilon.layerInput_neg, dense_up_neg]

theorem projectedHidden_neg (eps : ℝ) (w : Weights pairs ffnWidth depth) (a b : Token) :
    projectedLastState eps (residualGain depth) firstTwelveSites
        (CapriNorm.layers (-w)) (CapriMini.Projected.embedding (-w)) a b =
      -projectedLastState eps (residualGain depth) firstTwelveSites
        (CapriNorm.layers w) (CapriMini.Projected.embedding w) a b := by
  change (CapriNorm.layers (-w)).foldl
       (fun v block => projectedBlock eps (residualGain depth) firstTwelveSites block v)
       (tiedInput (CapriNorm.WithEpsilon.rows eps (-w)) a b) =
    -((CapriNorm.layers w).foldl
       (fun v block => projectedBlock eps (residualGain depth) firstTwelveSites block v)
       (tiedInput (CapriNorm.WithEpsilon.rows eps w) a b))
  rw [layers_neg, CapriNorm.WithEpsilon.rows_neg, tiedInput_neg, foldl_neg]

/-- All tied logits are even in the complete parameter vector. The
identity uses the finite RMS epsilon on both sides. -/
theorem capriLogits_neg (eps : ℝ) (w : Weights pairs ffnWidth depth) :
    capriLogits eps (-w) = capriLogits eps w := by
  funext a b
  let gain := residualGain depth
  let x := projectedLastState eps gain firstTwelveSites (CapriNorm.layers w) (CapriMini.Projected.embedding w) a b
  change tiedReadout (CapriNorm.WithEpsilon.rows eps (-w))
      (projectedLastState eps gain firstTwelveSites (CapriNorm.layers (-w)) (CapriMini.Projected.embedding (-w)) a b) =
    tiedReadout (CapriNorm.WithEpsilon.rows eps w) x
  rw [CapriNorm.WithEpsilon.rows_neg, projectedHidden_neg]
  funext q
  simp only [tiedReadout, Pi.neg_apply, neg_mul, mul_neg, neg_neg, x, gain]

theorem CapriNorm.logits_neg (w : Weights pairs ffnWidth depth) : logits (-w) = logits w := by
  rw [← capriLogits_epsilon, ← capriLogits_epsilon, capriLogits_neg]

/-- The finite-epsilon scaling identity extends to any nonzero uniform
scale. A negative scale reverses the residual stream but preserves
the tied logits in the adjusted RMS units. -/
theorem capriLogits_nonzeroScale {c : ℝ} (hc : c ≠ 0) (eps : ℝ)
    (w : Weights pairs ffnWidth depth) :
    capriLogits eps (fun j => c * w j) = capriLogits (eps / c ^ 2) w := by
  rcases lt_or_gt_of_ne hc with hneg | hpos
  · have he : (fun j => c * w j) = -(fun j => (-c) * w j) := by
      funext j
      simp only [Pi.neg_apply, neg_mul, neg_neg]
    rw [he, capriLogits_neg, capriLogits_uniformScale (neg_pos.mpr hneg), neg_sq]
  · exact capriLogits_uniformScale hpos eps w

example (w : Weights 8 16 4) (a b : Token) :
    CapriNorm.logits (-w) a b = CapriNorm.logits w a b :=
  congrFun (congrFun (CapriNorm.logits_neg w) a) b

example (w : Weights 8 16 4) :
    capriLogits (1 / 100000) (fun j => -2 * w j) = capriLogits (1 / 400000) w := by
  rw [capriLogits_nonzeroScale (by norm_num : (-2 : ℝ) ≠ 0)]
  norm_num

end Transformer.Rotate90.CapriMicro
