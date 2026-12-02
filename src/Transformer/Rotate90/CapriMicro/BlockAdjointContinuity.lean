module

public import Transformer.Rotate90.CapriMicro.BlockAdjoint
public import Transformer.Rotate90.CapriMicro.Continuity

/-!
# Local continuity of the mask-675 block pullback

Source: the reverse pass of mask 675 in `CapriMicro.BlockAdjoint` and
step 12 of “Normalization order and residual scaling matter”.
The RMS pullbacks have strictly positive divisors. Each ReLU pullback
is continuous wherever its preactivation is nonzero, because the
branch used at that point persists in a neighborhood.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.CapriNorm

open Filter Landscape.Neural Scale
open CapriMini (epsilon)
open CapriMini.Paired (denseAdjoint reluTangent rmsTangent)
open scoped Topology

/-- A dense transpose applied to a cotangent is continuous in the two inputs. -/
theorem continuousAt_denseAdjoint {α C H : Type*} [TopologicalSpace α] [Fintype H]
    {A : α → C → H → ℝ} {u : α → H → ℝ} {p : α}
    (hA : Continuous A) (hu : ContinuousAt u p) :
    ContinuousAt (fun x => denseAdjoint (A x) (u x)) p := by
  apply continuousAt_pi.mpr
  intro i
  unfold denseAdjoint
  exact tendsto_finsetSum Finset.univ fun j _ =>
    (((continuous_apply j).comp ((continuous_apply i).comp hA)).continuousAt).mul
      (continuousAt_pi.mp hu j)

/-- The native RMS pullback is continuous with the positive fixed epsilon. -/
theorem continuousAt_rmsTangent {α I : Type*} [TopologicalSpace α] [Fintype I]
    {x u : α → I → ℝ} {p : α} (hx : Continuous x) (hu : ContinuousAt u p) :
    ContinuousAt (fun s => rmsTangent (x s) (u s)) p := by
  let y (s : α) := rmsNorm epsilon (x s)
  have hy : Continuous y := (continuous_rmsNorm epsilon_pos).comp hx
  have hdot : ContinuousAt (fun s => ∑ j, y s j * u s j) p :=
    tendsto_finsetSum Finset.univ fun j _ =>
      (((continuous_apply j).comp hy).continuousAt).mul (continuousAt_pi.mp hu j)
  have hmean : Continuous fun s => meanSquare (x s) := by
    unfold meanSquare
    exact (continuous_finsetSum _ fun j _ => ((continuous_apply j).comp hx).pow 2).div_const _
  have hden : Continuous fun s => Real.sqrt (epsilon + meanSquare (x s)) :=
    (continuous_const.add hmean).sqrt
  apply continuousAt_pi.mpr
  intro i
  unfold rmsTangent
  exact ((continuousAt_pi.mp hu i).sub
    ((((continuous_apply i).comp hy).continuousAt).mul (hdot.div_const _))).div
      hden.continuousAt (rmsDivisor_pos (x p)).ne'

/-- A native ReLU pullback is continuous at a nonzero preactivation. -/
theorem continuousAt_reluTangent {α : Type*} [TopologicalSpace α] {f u : α → ℝ} {p : α}
    (hf : ContinuousAt f p) (hu : ContinuousAt u p) (hn : f p ≠ 0) :
    ContinuousAt (fun s => reluTangent (f s) (u s)) p := by
  rcases lt_or_gt_of_ne hn with h | h
  · have he := hf.eventually_lt (continuousAt_const (y := (0 : ℝ))) h
    apply (continuousAt_const (y := (0 : ℝ))).congr
    filter_upwards [he] with s hs
    simp [reluTangent, not_lt.mpr hs.le]
  · have he := (continuousAt_const (y := (0 : ℝ))).eventually_lt hf h
    apply hu.congr
    filter_upwards [he] with s hs
    simp [reluTangent, hs]

/-- With nonzero preactivations, the block's input, Up and Down
cotangents vary continuously with a continuous forward pass and a locally
continuous incoming cotangent. -/
theorem continuousAt_blockPullback {α C H : Type*} [TopologicalSpace α] [Fintype C] [Fintype H]
    {w : α → ProjectedLayer C H} {x u : α → C → ℝ} {p : α} (gain : ℝ)
    (hup : Continuous fun s => (w s).up) (hdown : Continuous fun s => (w s).down)
    (hx : Continuous x) (hu : ContinuousAt u p) (hgate : ∀ j, dense (w p).up (x p) j ≠ 0) :
    ContinuousAt (fun s => (blockPullback gain (w s) (x s) (u s)).input) p ∧
      ContinuousAt (fun s => (blockPullback gain (w s) (x s) (u s)).up) p ∧
      ContinuousAt (fun s => (blockPullback gain (w s) (x s) (u s)).down) p := by
  have hpre := continuous_dense hup hx
  have hrect : Continuous (fun s => rectified (w s) (x s)) :=
    continuous_pi fun j => continuous_const.max ((continuous_apply j).comp hpre)
  have hnorm : Continuous (fun s => downInput (w s) (x s)) :=
    (continuous_rmsNorm epsilon_pos).comp hrect
  have hgain : ContinuousAt (fun s i => gain * u s i) p :=
    continuousAt_pi.mpr fun i => (continuousAt_pi.mp hu i).const_mul gain
  have hgdown : ContinuousAt (fun s => downCotangent gain (w s) (x s) (u s)) p :=
    continuousAt_rmsTangent (continuous_dense hdown hnorm) hgain
  have hbefore := continuousAt_rmsTangent hrect (continuousAt_denseAdjoint hdown hgdown)
  have hgup : ContinuousAt (fun s => upCotangent gain (w s) (x s) (u s)) p := by
    apply continuousAt_pi.mpr
    intro j
    exact continuousAt_reluTangent
      (((continuous_apply j).comp hpre).continuousAt) (continuousAt_pi.mp hbefore j) (hgate j)
  refine ⟨?_, ?_, ?_⟩
  · exact hu.add (continuousAt_denseAdjoint hup hgup)
  · exact continuousAt_pi.mpr fun i => continuousAt_pi.mpr fun j =>
      (((continuous_apply i).comp hx).continuousAt).mul (continuousAt_pi.mp hgup j)
  · exact continuousAt_pi.mpr fun j => continuousAt_pi.mpr fun i =>
      (((continuous_apply j).comp hnorm).continuousAt).mul (continuousAt_pi.mp hgdown i)

example : ContinuousAt (fun t : ℝ => reluTangent (1 + t) (t ^ 2)) 0 :=
  continuousAt_reluTangent (continuousAt_const.add continuousAt_id) (continuousAt_id.pow 2)
    (by norm_num)

example := continuousAt_denseAdjoint (α := ℝ) (C := Fin 1) (H := Fin 1)
  (A := fun _ _ _ => 1) (u := fun t _ => t) (p := 0)
  continuous_const ((continuous_pi fun _ => continuous_id).continuousAt)

example := continuousAt_rmsTangent (α := ℝ) (I := Fin 1)
  (x := fun _ _ => 0) (u := fun t _ => t) (p := 0)
  continuous_const ((continuous_pi fun _ => continuous_id).continuousAt)

example := continuousAt_blockPullback (α := ℝ) (C := Fin 1) (H := Fin 1)
  (w := fun _ => ⟨fun _ _ => 1, fun _ _ => 1⟩) (x := fun _ _ => 1) (u := fun t _ => t)
  (p := 0) 1 continuous_const continuous_const continuous_const
  ((continuous_pi fun _ => continuous_id).continuousAt) (by intro j; norm_num [dense])

end Transformer.Rotate90.CapriMicro.CapriNorm
