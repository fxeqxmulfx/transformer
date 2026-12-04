module

public import Transformer.Rotate90.CapriMicro.FiniteEpsilonBlockPullback
public import Transformer.Rotate90.CapriMicro.RowAdjoint

/-!
# The native row gradient under the fan-in change of coordinates

Source: the mask-675 reverse pass in `CapriMicro.RowAdjoint` and
“Can we drop the √2 from Capri-Norm’s embeddings?”. The adjusted forward
pass has the same hidden states and logit cotangents. The block adjoints
preserve the input cotangent and divide weight cotangents by the common
scale. The tied table combines the same three signals before its
own RMS pullback, which divides its cotangent by the scale as well.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.CapriNorm.WithEpsilon

open Landscape.Neural Scale
open CapriMini (epsilon residualGain softmaxValue)
open CapriMini.Paired (inputAdjoint readoutAdjoint lossCotangent)
open CapriMini.Projected (embedding)

variable {C H : Type*} [Fintype C] [Fintype H]

/-- Reverse the supplied segment using the same epsilon at both FFN norms. -/
noncomputable def stackInputPullback (eps gain : ℝ) (u : C → ℝ) :
    List (ProjectedLayer C H) → (C → ℝ) → C → ℝ
  | [], _ => u
  | w :: rest, x =>
      let y := projectedBlock eps gain firstTwelveSites w x
      (blockPullback eps gain w x (stackInputPullback eps gain u rest y)).input

private theorem stackInputPullback_default (gain : ℝ) (u : C → ℝ)
    (blocks : List (ProjectedLayer C H)) (x : C → ℝ) :
    stackInputPullback epsilon gain u blocks x = CapriNorm.stackInputPullback gain u blocks x := by
  induction blocks generalizing x with
  | nil => rfl
  | cons w rest ih =>
    simp only [stackInputPullback, CapriNorm.stackInputPullback, blockPullback_default, ih]

private theorem stackInputPullback_uniformScale {c : ℝ} (hc : 0 < c) (eps gain : ℝ)
    (u : C → ℝ) (blocks : List (ProjectedLayer C H)) (x : C → ℝ) :
    stackInputPullback eps gain u (blocks.map (scaleLayer c c)) x =
      stackInputPullback (eps / c ^ 2) gain u blocks x := by
  induction blocks generalizing x with
  | nil => rfl
  | cons w rest ih =>
    simp only [List.map_cons, stackInputPullback, projectedBlock_uniformScale hc, ih,
      blockPullback_uniformScale hc]

variable {pairs ffnWidth depth : ℕ+}

/-- The normalized tied rows with the specified RMS epsilon. -/
noncomputable def rows (eps : ℝ) (w : Weights pairs ffnWidth depth) :
    Token → Channel pairs → ℝ := fun q => rmsNorm eps (embedding w q)

private theorem rows_uniformScale {c : ℝ} (hc : 0 < c) (eps : ℝ)
    (w : Weights pairs ffnWidth depth) :
    rows eps (fun i => c * w i) = rows (eps / c ^ 2) w := by
  funext q
  exact rmsNorm_mul hc eps (embedding w q)

/-- Forward state before the selected layer. -/
noncomputable def layerInput (eps : ℝ) (w : Weights pairs ffnWidth depth)
    (a b : Token) (j : Fin (depth : ℕ)) : Channel pairs → ℝ :=
  ((layers w).take j.val).foldl (fun v block =>
    projectedBlock eps (residualGain depth) firstTwelveSites block v) (tiedInput (rows eps w) a b)

/-- Under positive uniform rescaling the gate sees the same normalized
input when the corresponding RMS epsilons differ by the scale squared. -/
theorem layerInput_uniformScale {c : ℝ} (hc : 0 < c) (eps : ℝ)
    (w : Weights pairs ffnWidth depth) (a b : Token) (j : Fin (depth : ℕ)) :
    layerInput eps (fun i => c * w i) a b j = layerInput (eps / c ^ 2) w a b j := by
  rw [layerInput, layerInput, layers_uniformScale, ← List.map_take, foldl_uniformScale hc,
    rows_uniformScale hc]

/-- Reverse the suffix to supply the selected layer's cotangent. -/
noncomputable def layerPullback (eps : ℝ) (w : Weights pairs ffnWidth depth)
    (a b : Token) (d : Token → ℝ) (j : Fin (depth : ℕ)) :
    BlockPullback (Channel pairs) (Inner ffnWidth) :=
  let gain := residualGain depth
  let x := layerInput eps w a b j
  let y := projectedBlock eps gain firstTwelveSites (layer w j) x
  let u := stackInputPullback eps gain (readoutAdjoint (rows eps w) d) ((layers w).drop (j.val + 1)) y
  blockPullback eps gain (layer w j) x u

/-- Combine the readout and operand contributions before reversing the tied RMSNorm. -/
noncomputable def embeddingPullback (eps : ℝ) (w : Weights pairs ffnWidth depth)
    (a b : Token) (d : Token → ℝ) (q : Token) : Channel pairs → ℝ :=
  let x := tiedInput (rows eps w) a b
  let out := projectedLastState eps (residualGain depth) firstTwelveSites (layers w) (embedding w) a b
  let back := stackInputPullback eps (residualGain depth) (readoutAdjoint (rows eps w) d) (layers w) x
  rmsTangent eps (embedding w q) (fun i => d q * out i + inputAdjoint a b q back i)

/-- Pack all cotangents from one row in the native optimizer coordinates. -/
noncomputable def rowPullbackAt (eps : ℝ) (w : Weights pairs ffnWidth depth)
    (a b : Token) (d : Token → ℝ) : Weights pairs ffnWidth depth
  | .inl (q, i) => embeddingPullback eps w a b d q i
  | .inr (j, .inl (i, k)) => (layerPullback eps w a b d j).up i k
  | .inr (j, .inr (k, i)) => (layerPullback eps w a b d j).down k i

/-- The exact native cross-entropy reverse pass when the RMS norms use
the given epsilon, with the same ReLU rule as the supplied update. -/
noncomputable def rowGradient (eps : ℝ) (w : Weights pairs ffnWidth depth)
    (a b target : Token) : Weights pairs ffnWidth depth :=
  rowPullbackAt eps w a b (lossCotangent (softmaxValue (capriLogits eps w a b)) target)

/-- At the original epsilon, this is the gradient supplied to the
seed-17 optimizer. The recurrence has the same cotangent in every coordinate. -/
theorem rowGradient_default (w : Weights pairs ffnWidth depth) (a b target : Token) :
    rowGradient epsilon w a b target = CapriNorm.rowGradient w a b target := by
  unfold rowGradient CapriNorm.rowGradient CapriNorm.rowLossCotangent
  rw [capriLogits_epsilon]
  funext i
  rcases i with ⟨q, i⟩ | ⟨j, ⟨i, k⟩ | ⟨k, i⟩⟩
  · simp only [rowPullbackAt, CapriNorm.rowPullback, embeddingPullback, CapriNorm.embeddingPullback,
      rmsTangent_default, stackInputPullback_default]
    rfl
  · simp only [rowPullbackAt, CapriNorm.rowPullback, layerPullback, CapriNorm.layerPullback,
      CapriNorm.layerOutputCotangent, blockPullback_default, stackInputPullback_default]
    rfl
  · simp only [rowPullbackAt, CapriNorm.rowPullback, layerPullback, CapriNorm.layerPullback,
      CapriNorm.layerOutputCotangent, blockPullback_default, stackInputPullback_default]
    rfl

private theorem layerPullback_uniformScale {c : ℝ} (hc : 0 < c) (eps : ℝ)
    (w : Weights pairs ffnWidth depth) (a b : Token) (d : Token → ℝ) (j : Fin (depth : ℕ)) :
    let original := layerPullback (eps / c ^ 2) w a b d j
    layerPullback eps (fun i => c * w i) a b d j =
      ⟨original.input, fun i k => original.up i k / c, fun k i => original.down k i / c⟩ := by
  have hLayer : layer (fun i => c * w i) j = scaleLayer c c (layer w j) := rfl
  simp only [layerPullback, layerInput_uniformScale hc, hLayer, projectedBlock_uniformScale hc, layers_uniformScale,
    ← List.map_drop, rows_uniformScale hc, stackInputPullback_uniformScale hc, blockPullback_uniformScale hc]

private theorem embeddingPullback_uniformScale {c : ℝ} (hc : 0 < c) (eps : ℝ)
    (w : Weights pairs ffnWidth depth) (a b : Token) (d : Token → ℝ) (q : Token) :
    embeddingPullback eps (fun i => c * w i) a b d q =
      fun i => embeddingPullback (eps / c ^ 2) w a b d q i / c := by
  have hEmbed : embedding (fun i => c * w i) q = fun i => c * embedding w q i := rfl
  dsimp only [embeddingPullback]
  rw [projectedHidden_uniformScale hc, layers_uniformScale, rows_uniformScale hc,
    stackInputPullback_uniformScale hc, hEmbed, rmsTangent_uniformScale hc]

/-- The native row gradient at uniformly scaled weights is divided by
the scale when both sides use their corresponding RMS epsilon. This
uses the implemented pullback at every ReLU, including ties at zero. -/
theorem rowGradient_uniformScale {c : ℝ} (hc : 0 < c) (eps : ℝ)
    (w : Weights pairs ffnWidth depth) (a b target : Token) :
    rowGradient eps (fun i => c * w i) a b target =
      fun i => rowGradient (eps / c ^ 2) w a b target i / c := by
  unfold rowGradient
  rw [capriLogits_uniformScale hc]
  funext i
  rcases i with ⟨q, i⟩ | ⟨j, ⟨i, k⟩ | ⟨k, i⟩⟩
  · simp only [rowPullbackAt, embeddingPullback_uniformScale hc]
  · simp only [rowPullbackAt, layerPullback_uniformScale hc]
  · simp only [rowPullbackAt, layerPullback_uniformScale hc]

example (w : Weights 8 16 4) := rowGradient_uniformScale two_pos epsilon w 0 1 0

end Transformer.Rotate90.CapriMicro.CapriNorm.WithEpsilon
