module

public import Transformer.Rotate90.CapriMicro.RowRightTangent
public import Transformer.Rotate90.CapriMicro.BlockAdjointContinuity

/-!
# Continuity in the direction of a native right tangent

Source: `review/flat_spectrum.md`, *Testing the phase sum directly*.
At a fixed forward pass the right tangent is continuous in its direction.
A tied ReLU takes the positive part of the incoming direction.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.CapriNorm

open Landscape.Neural Scale
open CapriMini (epsilon residualGain)
open CapriMini.Paired (rmsTangent)
open CapriMini.Projected (embedding)

private theorem continuous_reluRightTangent_direction (x : ℝ) :
    Continuous (reluRightTangent x) := by
  unfold reluRightTangent
  split_ifs
  · exact continuous_id
  · exact continuous_const
  · exact continuous_const.max continuous_id

private theorem continuous_rmsTangent_direction {α I : Type*} [TopologicalSpace α] [Fintype I]
    (x : I → ℝ) {dx : α → I → ℝ} (hdx : Continuous dx) :
    Continuous (fun u => rmsTangent x (dx u)) :=
  continuous_iff_continuousAt.mpr fun _ => continuousAt_rmsTangent continuous_const hdx.continuousAt

private theorem continuous_blockRightTangent_direction {α C H : Type*} [TopologicalSpace α]
    [Fintype C] [Fintype H] (gain : ℝ) (w : ProjectedLayer C H) (x : C → ℝ)
    {dw : α → ProjectedLayer C H} {dx : α → C → ℝ}
    (hup : Continuous (fun t => (dw t).up)) (hdown : Continuous (fun t => (dw t).down))
    (hdx : Continuous dx) :
    Continuous (fun t => blockRightTangent gain w (dw t) x (dx t)) := by
  let pre := dense w.up x
  let dpre (t : α) := dense w.up (dx t) + dense (dw t).up x
  let act (j : H) := max 0 (pre j)
  let dact (t : α) (j : H) := reluRightTangent (pre j) (dpre t j)
  let normed := rmsNorm epsilon act
  let dnormed (t : α) := rmsTangent act (dact t)
  have hpre : Continuous dpre := (continuous_dense continuous_const hdx).add
    (continuous_dense hup continuous_const)
  have hact : Continuous dact := continuous_pi fun j =>
    (continuous_reluRightTangent_direction (pre j)).comp ((continuous_apply j).comp hpre)
  have hnormed : Continuous dnormed := continuous_rmsTangent_direction act hact
  have hddown : Continuous (fun t => dense w.down (dnormed t) + dense (dw t).down normed) :=
    (continuous_dense continuous_const hnormed).add (continuous_dense hdown continuous_const)
  have hwrite := continuous_rmsTangent_direction (dense w.down normed) hddown
  exact continuous_pi fun i =>
    ((continuous_apply i).comp hdx).add (continuous_const.mul ((continuous_apply i).comp hwrite))

variable {pairs ffnWidth depth : ℕ+}

private theorem continuous_stackRightTangent_direction (w : Weights pairs ffnWidth depth)
    (l : List (Fin (depth : ℕ))) {x : Channel pairs → ℝ}
    {dx : Weights pairs ffnWidth depth → Channel pairs → ℝ} (hdx : Continuous dx) :
    Continuous (fun u => stackRightTangent (residualGain depth)
      (l.map fun j => (layer w j, layer u j)) x (dx u)) := by
  induction l generalizing x dx with
  | nil => exact hdx
  | cons j l ih =>
    simp only [List.map_cons, stackRightTangent]
    exact ih (continuous_blockRightTangent_direction (residualGain depth) (layer w j) x
      (continuous_upLayer j) (continuous_downLayer j) hdx)

private theorem continuous_rowsRightTangent_direction (w : Weights pairs ffnWidth depth) :
    Continuous (rowsRightTangent w) :=
  continuous_pi fun q => continuous_rmsTangent_direction (embedding w q)
    ((continuous_apply q).comp continuous_embedding)

private theorem continuous_hiddenRightTangent_direction (w : Weights pairs ffnWidth depth) (a b : Token) :
    Continuous (fun u => hiddenRightTangent w u a b) := by
  have hrows (q : Token) (i : Channel pairs) : Continuous (fun u => rowsRightTangent w u q i) :=
    (continuous_apply i).comp ((continuous_apply q).comp (continuous_rowsRightTangent_direction w))
  have hin : Continuous (fun u => tiedInput (rowsRightTangent w u) a b) := by
    apply continuous_pi
    intro i
    unfold tiedInput rotate90
    split_ifs
    · exact (hrows a i).add (hrows b _).neg
    · exact (hrows a i).add (hrows b _)
  simp only [hiddenRightTangent, List.ofFn_eq_map]
  exact continuous_stackRightTangent_direction w _ hin

/-- The logit right tangent is continuous as a function of the packed
direction with the forward weights fixed, including at tied gates. -/
theorem continuous_logitRightTangent_direction (w : Weights pairs ffnWidth depth) (a b : Token) :
    Continuous (fun u => logitRightTangent w u a b) := by
  have hh := continuous_hiddenRightTangent_direction w a b
  have hr := continuous_rowsRightTangent_direction w
  apply continuous_pi
  intro q
  unfold logitRightTangent tiedReadout
  exact (continuous_finsetSum _ fun i _ =>
    ((continuous_apply i).comp hh).mul continuous_const).add
      (continuous_finsetSum _ fun i _ =>
        continuous_const.mul ((continuous_apply i).comp ((continuous_apply q).comp hr)))

example : Continuous (reluRightTangent 0) := continuous_reluRightTangent_direction 0

end Transformer.Rotate90.CapriMicro.CapriNorm
