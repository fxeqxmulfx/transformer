module

public import Transformer.Rotate90.Defs

/-!
# Residual scale and post-scale RMSNorm in the projected model

Source: the width-32 ReLU grid in the experiment README's “Normalization
across the projected FFN”, and the forward equations in its
`src/stacks/plain_projected.rs` and `src/stacks/plain.rs`, interpreted over ℝ.
-/

@[expose] public section

open scoped BigOperators

namespace Transformer.Rotate90.Scale

open Landscape.Neural

/-- The normalization sites of the projected ReLU grid. The three reads of
the tied embedding row use the same switch, as in the width-32 grid. -/
structure ProjectedSites where
  embeddingRows : Bool := false
  operandSum : Bool := false
  ffnInput : Bool := false
  skip : Bool := false
  beforeRelu : Bool := false
  afterRelu : Bool := false
  downOutput : Bool := false
  afterScale : Bool := false
  afterAddition : Bool := false
  finalState : Bool := false
  logits : Bool := false

/-- The two trainable projections of a ReLU block in the sweep. -/
structure ProjectedLayer (C H : Type*) where
  up : C → H → ℝ
  down : H → C → ℝ

variable {C H K V : Type*} [Fintype C] [Fintype H]

/-- The optional RMSNorm gate used at each projected normalization site. -/
noncomputable def normAt {I : Type*} [Fintype I] (eps : ℝ) (on : Bool)
    (x : I → ℝ) : I → ℝ :=
  if on then rmsNorm eps x else x

@[simp] theorem normAt_false {I : Type*} [Fintype I] (eps : ℝ) (x : I → ℝ) :
    normAt eps false x = x := rfl

/-- Down's output before its normalization or residual scaling. -/
noncomputable def projectedDown (eps : ℝ) (sites : ProjectedSites)
    (w : ProjectedLayer C H) (x : C → ℝ) : C → ℝ :=
  let up := normAt eps sites.beforeRelu (dense w.up (normAt eps sites.ffnInput x))
  let act := normAt eps sites.afterRelu (fun j => max 0 (up j))
  dense w.down act

/-- The write just after scale, before the post-scale RMSNorm. -/
noncomputable def projectedScaledWrite (eps gain : ℝ) (sites : ProjectedSites)
    (w : ProjectedLayer C H) (x : C → ℝ) : C → ℝ :=
  fun i => gain * normAt eps sites.downOutput (projectedDown eps sites w x) i

/-- The projected ReLU write just before the residual addition. -/
noncomputable def projectedWrite (eps gain : ℝ) (sites : ProjectedSites)
    (w : ProjectedLayer C H) (x : C → ℝ) : C → ℝ :=
  normAt eps sites.afterScale (projectedScaledWrite eps gain sites w x)

/-- The real ReLU block in the projected grid, including both residual paths. -/
noncomputable def projectedBlock (eps gain : ℝ) (sites : ProjectedSites)
    (w : ProjectedLayer C H) (x : C → ℝ) : C → ℝ :=
  let write := projectedWrite eps gain sites w x
  normAt eps sites.afterAddition (fun i => normAt eps sites.skip x i + write i)

/-- The state at the end of the projected stack, before the head's RMSNorm. -/
noncomputable def projectedLastState [Fintype K] (eps gain : ℝ)
    (sites : ProjectedSites) (layers : List (ProjectedLayer (Channels K) H))
    (E : V → Channels K → ℝ) (a b : V) : Channels K → ℝ :=
  let rows := fun q => normAt eps sites.embeddingRows (E q)
  let input := normAt eps sites.operandSum (tiedInput rows a b)
  layers.foldl (fun x w => projectedBlock eps gain sites w x) input

/-- The logits in the projected grid, including the tied operand rows,
quarter-turn, all ReLU blocks and the tied vocabulary readout. The scale
switch supplies either `1 / sqrt (2 * depth)` or `1` as the gain. -/
noncomputable def projectedLogits [Fintype K] [Fintype V] (eps gain : ℝ)
    (sites : ProjectedSites) (layers : List (ProjectedLayer (Channels K) H))
    (E : V → Channels K → ℝ) (a b : V) : V → ℝ :=
  let rows := fun q => normAt eps sites.embeddingRows (E q)
  let last := projectedLastState eps gain sites layers E a b
  normAt eps sites.logits (tiedReadout rows (normAt eps sites.finalState last))

/-- Multiply every entry of the layer's Down matrix by the same gain. -/
def ProjectedLayer.scaleDown (gain : ℝ) (w : ProjectedLayer C H) : ProjectedLayer C H :=
  { w with down := fun j i => gain * w.down j i }

omit [Fintype C] in
private theorem dense_scaleDown (gain : ℝ) (w : ProjectedLayer C H) (act : H → ℝ) :
    dense (w.scaleDown gain).down act = fun i => gain * dense w.down act i := by
  funext i
  simp only [ProjectedLayer.scaleDown, dense, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro j _
  ring

private theorem projectedBlock_scaleDown (eps gain : ℝ) (sites : ProjectedSites)
    (h : sites.downOutput = false) (w : ProjectedLayer C H) (x : C → ℝ) :
    projectedBlock eps 1 sites (w.scaleDown gain) x = projectedBlock eps gain sites w x := by
  unfold projectedBlock projectedWrite projectedScaledWrite projectedDown
  simp only [ProjectedLayer.scaleDown, h, normAt_false, one_mul]
  rw [show (fun j i => gain * w.down j i) = (w.scaleDown gain).down from rfl, dense_scaleDown]

/-- In the projected grid with a raw Down output, a scaled model has
exactly the same logits as the unscaled model with every Down matrix
multiplied by the gain. All other switches, inputs and weights are shared.
The equality passes through the entire forward model. -/
theorem projectedLogits_scaleDown [Fintype K] [Fintype V] (eps gain : ℝ)
    (sites : ProjectedSites) (h : sites.downOutput = false)
    (layers : List (ProjectedLayer (Channels K) H)) (E : V → Channels K → ℝ) (a b : V) :
    projectedLogits eps 1 sites (layers.map (ProjectedLayer.scaleDown gain)) E a b =
      projectedLogits eps gain sites layers E a b := by
  have hfold (x : Channels K → ℝ) :
      (layers.map (ProjectedLayer.scaleDown gain)).foldl
          (fun state w => projectedBlock eps 1 sites w state) x =
        layers.foldl (fun state w => projectedBlock eps gain sites w state) x := by
    induction layers generalizing x with
    | nil => rfl
    | cons w layers ih =>
        simp only [List.map_cons, List.foldl_cons]
        rw [projectedBlock_scaleDown eps gain sites h, ih]
  simp only [projectedLogits, projectedLastState, hfold]

private theorem meanSquare_rmsNorm {eps : ℝ} (heps : 0 < eps) (write : C → ℝ) :
    meanSquare (rmsNorm eps write) = meanSquare write / (eps + meanSquare write) := by
  have hnorm : rmsNorm eps write =
      fun i => (1 / Real.sqrt (eps + meanSquare write)) * write i := by
    funext i
    rw [rmsNorm, one_div, div_eq_mul_inv, mul_comm]
  rw [hnorm, Rotate90.meanSquare_mul, div_pow, Real.sq_sqrt (rmsNorm_radicand_pos heps write).le]
  ring

/-- In the projected grid, if the write with bit 8192 clear has squared
RMS `m`, the write with the bit set has squared RMS `m / (eps + m)`.
This compares the same layer input and weights before the residual addition. -/
theorem projectedWrite_afterScale_meanSquare {eps : ℝ} (heps : 0 < eps)
    (gain : ℝ) (sites : ProjectedSites) (w : ProjectedLayer C H) (x : C → ℝ) :
    let m := meanSquare (projectedWrite eps gain { sites with afterScale := false } w x)
    meanSquare (projectedWrite eps gain { sites with afterScale := true } w x) =
      m / (eps + m) :=
  meanSquare_rmsNorm heps _

/-- The normalized write at the projected residual addition has squared
RMS below one for every input and choice of the other switches. -/
theorem projectedWrite_afterScale_meanSquare_lt_one {eps : ℝ} (heps : 0 < eps)
    (gain : ℝ) (sites : ProjectedSites) (w : ProjectedLayer C H) (x : C → ℝ) :
    meanSquare (projectedWrite eps gain { sites with afterScale := true } w x) < 1 := by
  let write := projectedWrite eps gain { sites with afterScale := false } w x
  rw [projectedWrite_afterScale_meanSquare heps]
  change meanSquare write / (eps + meanSquare write) < 1
  apply (div_lt_iff₀ (rmsNorm_radicand_pos heps write)).2
  linarith

example (w : ProjectedLayer (Fin 32) (Fin 32)) :
    meanSquare (projectedWrite (1 / 100000) (1 / 8) { afterScale := true } w (fun _ => 0)) =
      meanSquare (projectedWrite (1 / 100000) (1 / 8) {} w (fun _ => 0)) /
        (1 / 100000 + meanSquare (projectedWrite (1 / 100000) (1 / 8) {} w (fun _ => 0))) :=
  projectedWrite_afterScale_meanSquare (by norm_num) _ {} w _

example (w : ProjectedLayer (Fin 32) (Fin 32)) :
    meanSquare (projectedWrite (1 / 100000) (1 / 8) { afterScale := true } w (fun _ => 0)) < 1 :=
  projectedWrite_afterScale_meanSquare_lt_one (by norm_num) _ {} w _

/-- At a common layer input in the projected grid, bit 512 changes the
squared RMS just after scale from `gain² * m` to `gain² * (m / (eps + m))`,
where `m` is the squared RMS of the raw Down output. -/
theorem projectedScaledWrite_downOutput_meanSquares {eps : ℝ} (heps : 0 < eps)
    (gain : ℝ) (sites : ProjectedSites) (w : ProjectedLayer C H) (x : C → ℝ) :
    let m := meanSquare (projectedDown eps sites w x)
    meanSquare (projectedScaledWrite eps gain { sites with downOutput := false } w x) =
        gain ^ 2 * m ∧
      meanSquare (projectedScaledWrite eps gain { sites with downOutput := true } w x) =
        gain ^ 2 * (m / (eps + m)) := by
  constructor
  · change meanSquare (fun i => gain * projectedDown eps sites w x i) = _
    rw [Rotate90.meanSquare_mul]
  · change meanSquare (fun i => gain * rmsNorm eps (projectedDown eps sites w x) i) = _
    rw [Rotate90.meanSquare_mul, meanSquare_rmsNorm heps]

example (w : ProjectedLayer (Fin 32) (Fin 32)) :
    let x : Fin 32 → ℝ := fun _ => 1
    let m := meanSquare (projectedDown (1 / 100000) {} w x)
    meanSquare (projectedScaledWrite (1 / 100000) (1 / 8) { downOutput := true } w x) =
      (1 / 8) ^ 2 * (m / (1 / 100000 + m)) :=
  (projectedScaledWrite_downOutput_meanSquares (by norm_num) (1 / 8) {} w _).2

end Transformer.Rotate90.Scale
