module

public import Transformer.CapriMilli.V1.ForwardBounds
public import Transformer.Residual.GradientPaths

/-!
# Unbounded value-projection gradients in Capri-Milli v1

Field Notes “Capri-Milli v1”, forward and backward bounds. In the
32-block division configuration, a zero value projection can leave the
attention output at zero while the following output projection amplifies
its derivative. The witness varies a fixed direction in the last block's
value matrix and reads a tied logit of the full model.
-/

@[expose] public section

namespace Transformer.CapriMilli.V1

open Capri (Shape Channel Layer Weights Row addWrite firstLayer lastLayer middleLayers
  dot gain project realOps rowEps)
open Landscape.Neural (meanSquare rmsNorm rmsNorm_radicand_pos)
open Residual (radialRMS radialRMS_hasDerivAt)

/-- Shape of the width-32, one-head division configuration. -/
def divisionShape : Shape := ⟨97, 1, 16, 32, 2, some 32⟩

abbrev DivisionStream := Fin ((2 : ℕ+) : ℕ) → Row divisionShape ℝ

abbrev DivisionWeightSpace := EuclideanSpace ℝ (Capri.Coordinate divisionShape)

/-- The selected full-model logit as a function on Euclidean weight space. -/
noncomputable def divisionReadout (w : DivisionWeightSpace) : ℝ :=
  forward (document := 2) 1 w.ofLp (fun _ => 0) 0 0

/-- A fixed value-matrix direction in the last block, with an independent
scale on its output matrix. All embedding coordinates are one. -/
def valueLineWeights (scale value : ℝ) : Weights divisionShape
  | .embedding .. => 1
  | .matrix l r .. =>
    if l = lastLayer divisionShape then
      if r = 2 then value else if r = 3 then scale else 0
    else 0
  | _ => 0

/-- One full v1 tied logit at the first position of a two-token input. -/
noncomputable def valueLineLogit (scale value : ℝ) : ℝ :=
  forward (document := 2) 1 (valueLineWeights scale value) (fun _ => 0) 0 0

private def valueDirection : Weights divisionShape :=
  valueLineWeights 0 1 - valueLineWeights 0 0

private theorem valueLine_affine (scale value : ℝ) :
    valueLineWeights scale value = valueLineWeights scale 0 + value • valueDirection := by
  funext i
  cases i <;> simp [valueDirection, valueLineWeights]
  split_ifs <;> simp

private theorem channelCount : Fintype.card (Channel divisionShape) = 32 := by decide

private theorem project_constant (a b : ℝ) (j : Channel divisionShape) :
    project realOps (fun _ : Channel divisionShape => a) (fun _ _ => b) j = 32 * a * b := by
  change (∑ _ : Channel divisionShape, a * b) = _
  rw [Finset.sum_const, Finset.card_univ, channelCount, nsmul_eq_mul, Nat.cast_ofNat]
  ring

private theorem rms_constant (eps a : ℝ) (j : Channel divisionShape) :
    rmsNorm eps (fun _ : Channel divisionShape => a) j = radialRMS eps a := by
  simp only [rmsNorm, radialRMS, meanSquare, Finset.sum_const, Finset.card_univ,
    channelCount, nsmul_eq_mul, Nat.cast_ofNat]
  ring_nf

private theorem keyWeight (eps scale : ℝ) (scores : Fin (0 + 1) → ℝ) :
    beforeSSMaxWeights eps scale scores 0 = 1 := by
  change beforeSSMaxWeights eps scale (show Fin 1 → ℝ from scores) 0 = 1
  simp [beforeSSMaxWeights, Rotate90.CapriNano.softmax]

private theorem sum_single_key (f : Fin (0 + 1) → ℝ) : ∑ u, f u = f 0 :=
  Fin.sum_univ_one f

private theorem ffn_zero (m v : ℝ) (l : Layer divisionShape) (x : Row divisionShape ℝ) :
    ffnWrite (valueLineWeights m v) l x = fun _ => 0 := by
  funext j
  simp [ffnWrite, valueLineWeights, project, realOps, rmsNorm]

private theorem inactiveBlock (m v : ℝ) (l : Layer divisionShape)
    (h : l ≠ lastLayer divisionShape) (x : DivisionStream) :
    block (document := 2) (valueLineWeights m v) l x = x := by
  funext t j
  simp [block, blockAt, blockAtWith, blockAtWithGain, attentionWriteAtWith, valueLineWeights, h, project, rmsNorm, addWrite, realOps, ffn_zero]

private theorem layerFold_eq (m v : ℝ) (ls : List (Layer divisionShape))
    (h : ∀ l ∈ ls, l ≠ lastLayer divisionShape) (x : DivisionStream) :
    ls.foldl (fun y l => block (document := 2) (valueLineWeights m v) l y) x = x := by
  induction ls generalizing x with
  | nil => rfl
  | cons l ls ih =>
    rw [List.foldl_cons, inactiveBlock m v l (h l (by simp))]
    exact ih (fun j hj => h j (by simp [hj])) x

private theorem middleFold_eq (m v : ℝ) (x : DivisionStream) :
    Capri.middleWith realOps (block (document := 2) (valueLineWeights m v)) x
      (fun _ => none) = x := by
  have hm : ∀ l ∈ middleLayers divisionShape, l ≠ lastLayer divisionShape := by decide
  have hnone (y : DivisionStream) : Capri.addMessage realOps y (fun _ => none) = y :=
    funext (fun _ => rfl)
  simpa only [Capri.middleWith, hnone] using layerFold_eq m v _ hm x

private noncomputable def embeddingAmplitude : ℝ := radialRMS rowEps 1

private theorem embedding_eq (m v : ℝ) (t : Capri.Token divisionShape) (j : Channel divisionShape) :
    embeddingRow (valueLineWeights m v) t j = embeddingAmplitude :=
  rms_constant rowEps 1 j

private theorem finalAttention (m v : ℝ) :
    attentionWrite (valueLineWeights m v) (lastLayer divisionShape) 0
      (fun _ => embeddingAmplitude) (fun _ _ => embeddingAmplitude) =
      fun _ => radialRMS rowEps ((32 * (32 * embeddingAmplitude * v)) * m) := by
  let w := valueLineWeights m v
  let l := lastLayer divisionShape
  have hv : project realOps (fun _ : Channel divisionShape => embeddingAmplitude)
      (fun i j => w (.matrix l 2 i j)) = fun _ => 32 * embeddingAmplitude * v := by
    funext j
    simpa [w, l, valueLineWeights] using project_constant embeddingAmplitude v j
  have ho : project realOps (fun _ : Channel divisionShape => 32 * embeddingAmplitude * v)
      (fun i j => w (.matrix l 3 i j)) = fun _ => 32 * (32 * embeddingAmplitude * v) * m := by
    funext j
    simpa [w, l, valueLineWeights] using project_constant (32 * embeddingAmplitude * v) m j
  change attentionWrite w l 0 _ _ = _
  unfold attentionWrite attentionWriteAt attentionWriteAtWith
  simp only [sum_single_key, keyWeight, one_mul, hv]
  rw [ho]
  exact funext (rms_constant _ _)

private theorem valueLineLogit_eq (m v : ℝ) :
    valueLineLogit m v = 32 * embeddingAmplitude * (embeddingAmplitude +
      gain divisionShape * radialRMS rowEps ((32 * (32 * embeddingAmplitude * v)) * m)) := by
  have hfirst : firstLayer divisionShape ≠ lastLayer divisionShape := by decide
  have oneLayer : ¬ (divisionShape.layers : ℕ) = 1 := by decide
  have hasMiddle : 2 < (divisionShape.layers : ℕ) := by decide
  let w := valueLineWeights m v
  change dot realOps (Capri.runStack realOps (block (document := 2) w) id 1
    (fun _ => embeddingRow w 0) 0) (embeddingRow w 0) = _
  dsimp only [w]
  unfold Capri.runStack
  rw [ite_eq_right oneLayer, ite_eq_left hasMiddle, show ((1 : Capri.MiddlePasses) : ℕ) - 1 = 0 by decide,
    InklingLoop.passes, middleFold_eq, inactiveBlock _ _ _ hfirst]
  have he : (fun _ : Fin ((2 : ℕ+) : ℕ) => embeddingRow (valueLineWeights m v) 0) =
      (fun _ _ => embeddingAmplitude) := by
    funext t j
    exact embedding_eq _ _ _ _
  change dot realOps (block (document := 2) (valueLineWeights m v) (lastLayer divisionShape)
    (fun _ => embeddingRow (valueLineWeights m v) 0) 0)
    (embeddingRow (valueLineWeights m v) 0) = _
  rw [he, funext (embedding_eq m v 0)]
  unfold block blockAt blockAtWith blockAtWithGain
  dsimp only
  rw [ffn_zero]
  change (∑ j : Channel divisionShape, (embeddingAmplitude + gain divisionShape *
    attentionWrite (valueLineWeights m v) (lastLayer divisionShape) 0
      (fun _ => embeddingAmplitude) (fun _ _ => embeddingAmplitude) j +
    gain divisionShape * 0) * embeddingAmplitude) = _
  simp only [finalAttention, mul_zero, add_zero, Finset.sum_const, Finset.card_univ,
    channelCount, nsmul_eq_mul, Nat.cast_ofNat]
  ring

/-- Some value-projection directional derivative exceeds any proposed bound
at a zero value projection, for the full tied logit of the division shape. -/
theorem valueLine_derivative_unbounded (bound : ℝ) :
    ∃ scale derivative : ℝ, HasDerivAt (valueLineLogit scale) derivative 0 ∧
      bound < |derivative| := by
  let c := embeddingAmplitude
  let k := 32 * c * gain divisionShape * (32 * (32 * c)) / Real.sqrt rowEps
  have he : 0 < rowEps := by norm_num [rowEps]
  have hc : 0 < c := by unfold c embeddingAmplitude radialRMS rowEps; positivity
  have hgain : 0 < gain divisionShape := by norm_num [gain, divisionShape]
  have hk : 0 < k := by unfold k; positivity
  let m := (max bound 0 + 1) / k
  refine ⟨m, k * m, ?_, ?_⟩
  · have hs : Real.sqrt rowEps ≠ 0 := (Real.sqrt_pos.mpr he).ne'
    have hv : HasDerivAt (fun z : ℝ => 32 * (32 * c * z) * m) (32 * (32 * c) * m) 0 := by
      simpa only [mul_one] using (((hasDerivAt_id' (0 : ℝ)).const_mul (32 * c)).const_mul 32).mul_const m
    have hzero : rowEps / Real.sqrt rowEps ^ 3 = 1 / Real.sqrt rowEps := by
      field_simp
      exact (Real.sq_sqrt he.le).symm
    have hr : HasDerivAt (radialRMS rowEps) (1 / Real.sqrt rowEps) 0 := by
      simpa [hzero] using radialRMS_hasDerivAt rowEps 0 he
    have h := hr.comp_of_eq 0 hv (by ring)
    have hz := (((h.const_mul (gain divisionShape)).const_add c).const_mul (32 * c))
    rw [show valueLineLogit m = (fun z => 32 * c *
      (c + gain divisionShape * radialRMS rowEps (32 * (32 * c * z) * m))) from
      funext (valueLineLogit_eq m)]
    refine hz.congr_deriv ?_
    unfold k
    ring
  · have h : k * m = max bound 0 + 1 := by dsimp [m]; field_simp
    rw [h, abs_of_nonneg (by positivity)]
    linarith [le_max_left bound 0]

/-- The weight-space derivative of the full v1 readout admits no uniform
operator-norm bound over checkpoints. The witness uses one fixed direction
in Euclidean weight space. -/
theorem no_uniform_backward_bound :
    ¬ ∃ B : ℝ, ∀ w : DivisionWeightSpace,
      ∃ D : DivisionWeightSpace →L[ℝ] ℝ, HasFDerivAt divisionReadout D w ∧ ‖D‖ ≤ B := by
  rintro ⟨B, h⟩
  let direction : DivisionWeightSpace := WithLp.toLp 2 valueDirection
  obtain ⟨scale, derivative, hderivative, hlarger⟩ :=
    valueLine_derivative_unbounded (B * ‖direction‖)
  let base : DivisionWeightSpace := WithLp.toLp 2 (valueLineWeights scale 0)
  obtain ⟨D, hD, hbound⟩ := h base
  have hpath : HasDerivAt (fun t : ℝ => base + t • direction) direction 0 := by
    simpa only [one_smul] using ((hasDerivAt_id' (0 : ℝ)).smul_const direction).const_add base
  have hbase : base + (0 : ℝ) • direction = base := by simp
  rw [← hbase] at hD
  have hcomp := hD.comp_hasDerivAt 0 hpath
  have heq : divisionReadout ∘ (fun t : ℝ => base + t • direction) = valueLineLogit scale := by
    funext t
    simp [divisionReadout, valueLineLogit, base, direction, ← valueLine_affine]
  rw [heq] at hcomp
  rw [hderivative.unique hcomp, ← Real.norm_eq_abs] at hlarger
  exact (not_lt_of_ge
    ((D.le_opNorm direction).trans (mul_le_mul_of_nonneg_right hbound (norm_nonneg direction)))) hlarger

/-- The division graph at one pass has every logit between −288 and 288. -/
theorem division_one_pass_logit_bounds (w : Weights divisionShape)
    (tokens : Fin ((2 : ℕ+) : ℕ) → Capri.Token divisionShape) (t : Fin ((2 : ℕ+) : ℕ))
    (q : Capri.Token divisionShape) :
    -288 ≤ forward (document := 2) 1 w tokens t q ∧ forward (document := 2) 1 w tokens t q ≤ 288 := by
  apply abs_le.mp
  have h := forward_abs_le (document := 2) w tokens 1 t q
  norm_num [finalRMSBound, middleRMSBound, divisionShape, gain, Capri.Shape.width,
    Capri.Shape.headWidth] at h
  exact h

/-- Three passes through the division graph give the bound 5275.5. -/
theorem division_three_pass_logit_bounds (w : Weights divisionShape)
    (tokens : Fin ((2 : ℕ+) : ℕ) → Capri.Token divisionShape) (t : Fin ((2 : ℕ+) : ℕ))
    (q : Capri.Token divisionShape) :
    -(10551 / 2 : ℝ) ≤ forward (document := 2) 3 w tokens t q ∧
      forward (document := 2) 3 w tokens t q ≤ 10551 / 2 := by
  apply abs_le.mp
  have h := forward_abs_le (document := 2) w tokens 3 t q
  norm_num [finalRMSBound, middleRMSBound, divisionShape, gain, Capri.Shape.width,
    Capri.Shape.headWidth] at h
  exact h

end Transformer.CapriMilli.V1
