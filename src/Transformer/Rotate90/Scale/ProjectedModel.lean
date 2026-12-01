module

public import Transformer.Rotate90.Defs

/-!
# What the residual scale changes in the projected model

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

/-- The real ReLU block in the projected grid, including both residual paths. -/
noncomputable def projectedBlock (eps gain : ℝ) (sites : ProjectedSites)
    (w : ProjectedLayer C H) (x : C → ℝ) : C → ℝ :=
  let up := normAt eps sites.beforeRelu (dense w.up (normAt eps sites.ffnInput x))
  let act := normAt eps sites.afterRelu (fun j => max 0 (up j))
  let down := normAt eps sites.downOutput (dense w.down act)
  let write := normAt eps sites.afterScale (fun i => gain * down i)
  normAt eps sites.afterAddition (fun i => normAt eps sites.skip x i + write i)

/-- The logits in the projected grid, including the tied operand rows,
quarter-turn, all ReLU blocks and the tied vocabulary readout. The scale
switch supplies either `1 / sqrt (2 * depth)` or `1` as the gain. -/
noncomputable def projectedLogits [Fintype K] [Fintype V] (eps gain : ℝ)
    (sites : ProjectedSites) (layers : List (ProjectedLayer (Channels K) H))
    (E : V → Channels K → ℝ) (a b : V) : V → ℝ :=
  let rows := fun q => normAt eps sites.embeddingRows (E q)
  let input := normAt eps sites.operandSum (tiedInput rows a b)
  let last := layers.foldl (fun x w => projectedBlock eps gain sites w x) input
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
  simp only [projectedBlock, ProjectedLayer.scaleDown, h, normAt, Bool.false_eq_true, ite_false]
  rw [show (fun j i => gain * w.down j i) = (w.scaleDown gain).down from rfl, dense_scaleDown]
  simp only [one_mul]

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
  simp only [projectedLogits, hfold]

private abbrev Width32 := Channels (Fin 16)
private abbrev Token97 := Fin 97
private def left : Width32 := (0, 0)
private def right : Width32 := (0, 1)

private def axis (channel : Width32) (i : Width32) : ℝ := if i = channel then 1 else 0

private def exampleRows (q : Token97) : Width32 → ℝ :=
  if q = 0 then axis left else if q = 2 then axis right else fun _ => 0

private def idle : ProjectedLayer Width32 (Fin 32) := ⟨fun _ _ => 0, fun _ _ => 0⟩

private def active : ProjectedLayer Width32 (Fin 32) where
  up := fun i j => if j = 0 then axis left i else 0
  down := fun j i => if j = 0 then 2 * axis right i else 0

private def exampleLayers := List.replicate 31 idle ++ [active]

private theorem idle_prefix (eps gain : ℝ) (n : ℕ) (x : Width32 → ℝ) :
    (List.replicate n idle).foldl (fun y w => projectedBlock eps gain {} w y) x = x := by
  have hidle : projectedBlock eps gain {} idle x = x := by
    funext i
    simp [projectedBlock, normAt, idle, dense]
  induction n with
  | zero => rfl
  | succ n ih => simp only [List.replicate_succ, List.foldl_cons, hidle, ih]

private theorem active_state (eps gain : ℝ) (i : Width32) :
    projectedBlock eps gain {} active (axis left) i =
      axis left i + gain * (2 * axis right i) := by
  have hup (j : Fin 32) : dense active.up (axis left) j = if j = 0 then 1 else 0 := by
    by_cases hj : j = 0 <;> simp [dense, active, axis, hj, mul_ite]
  have hdown : dense active.down (fun j => max 0 (dense active.up (axis left) j)) i =
      2 * axis right i := by
    simp_rw [hup]
    simp [dense, active, mul_ite]
  simp only [projectedBlock, normAt, Bool.false_eq_true, ite_false, hdown]

/-- Exact logits of the width-32, depth-32 witness with one active write. -/
private theorem exampleLogits (eps gain : ℝ) (q : Token97) :
    projectedLogits eps gain {} exampleLayers exampleRows 0 1 q =
      if q = 0 then 1 else if q = 2 then 2 * gain else 0 := by
  have hin : tiedInput exampleRows 0 1 = axis left := by
    funext i
    unfold tiedInput rotate90
    split <;> norm_num [exampleRows]
  have readAxis (state : Width32 → ℝ) (channel : Width32) :
      (∑ i, state i * axis channel i) = state channel := by
    rw [Finset.sum_eq_single channel (fun i _ hi => by simp [axis, hi]) (by simp)]
    simp [axis]
  unfold projectedLogits
  simp only [normAt, Bool.false_eq_true, ite_false, hin, exampleLayers, List.foldl_append,
    idle_prefix, List.foldl_cons, List.foldl_nil, tiedReadout, active_state]
  by_cases h0 : q = 0
  · simp only [exampleRows, ite_eq_left h0, readAxis]
    norm_num [axis, left, right]
  · by_cases h2 : q = 2
    · simp only [exampleRows, ite_eq_right h0, ite_eq_left h2, readAxis]
      norm_num [axis, left, right]
      ring
    · simp [exampleRows, h0, h2]

/-- At fixed weights, toggling only the scale changes the unique predicted
class in the full depth-32 grid model. It is class 0 with scale and class 2
without it. The witness uses the width-32, 97-token tied embedding. -/
theorem projectedLogits_scale_changes_prediction :
    ∃ (layers : List (ProjectedLayer (Channels (Fin 16)) (Fin 32)))
      (E : Fin 97 → Channels (Fin 16) → ℝ),
      layers.length = 32 ∧
      (∀ q : Fin 97, q ≠ 0 →
        projectedLogits (1 / 100000) (1 / Real.sqrt 64) {} layers E 0 1 q <
          projectedLogits (1 / 100000) (1 / Real.sqrt 64) {} layers E 0 1 0) ∧
      (∀ q : Fin 97, q ≠ 2 →
        projectedLogits (1 / 100000) 1 {} layers E 0 1 q <
          projectedLogits (1 / 100000) 1 {} layers E 0 1 2) := by
  refine ⟨exampleLayers, exampleRows, by decide, ?_, ?_⟩
  · intro q hq
    rw [exampleLogits, exampleLogits]
    have hs : Real.sqrt 64 = 8 := by
      rw [show (64 : ℝ) = 8 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
    by_cases h2 : q = 2 <;> norm_num [hq, h2, hs]
  · intro q hq
    rw [exampleLogits, exampleLogits]
    by_cases h0 : q = 0 <;> norm_num [h0, hq]

example :
    projectedLogits (1 / 100000) 1 {}
        (exampleLayers.map (ProjectedLayer.scaleDown (1 / Real.sqrt 64))) exampleRows 0 1 =
      projectedLogits (1 / 100000) (1 / Real.sqrt 64) {} exampleLayers exampleRows 0 1 :=
  projectedLogits_scaleDown _ _ {} rfl _ _ _ _

end Transformer.Rotate90.Scale
