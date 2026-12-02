module

public import Transformer.Rotate90.CapriMicro.BlockAdjointContinuity

/-!
# Evaluate the mask-675 block pullback with prescribed ReLU flags

Source: the reverse pass of mask 675 in `CapriMicro.BlockAdjoint`.
The forward pass keeps its usual activations and divisors. Boolean
flags select which cotangents pass through ReLU. With fixed flags the
backward pass is continuous, and the native flags recover the native
backward pass exactly.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.CapriNorm

open Landscape.Neural Scale
open CapriMini (epsilon)
open CapriMini.Paired (denseAdjoint reluTangent)

variable {C H : Type*} [Fintype C] [Fintype H]

/-- The usual block pullback with specified backward ReLU flags. -/
noncomputable def maskedBlockPullback (gain : ℝ) (w : ProjectedLayer C H)
    (x u : C → ℝ) (mask : H → Bool) : BlockPullback C H :=
  blockPullbackFromUp gain w x u fun j => if mask j then reluIncomingCotangent gain w x u j else 0

theorem maskedBlockPullback_eq_native (gain : ℝ) (w : ProjectedLayer C H) (x u : C → ℝ)
    (mask : H → Bool) (hmask : ∀ j, mask j = decide (0 < dense w.up x j)) :
    maskedBlockPullback gain w x u mask = blockPullback gain w x u := by
  unfold maskedBlockPullback blockPullback
  congr 1
  funext j
  by_cases h : 0 < dense w.up x j <;> simp [hmask j, h, upCotangent, reluTangent]

/-- With a fixed mask, all three block cotangents are continuous. -/
theorem continuousAt_maskedBlockPullback {α : Type*} [TopologicalSpace α]
    {w : α → ProjectedLayer C H} {x u : α → C → ℝ} {p : α} (gain : ℝ) (mask : H → Bool)
    (hup : Continuous fun s => (w s).up) (hdown : Continuous fun s => (w s).down)
    (hx : Continuous x) (hu : ContinuousAt u p) :
    ContinuousAt (fun s => (maskedBlockPullback gain (w s) (x s) (u s) mask).input) p ∧
      ContinuousAt (fun s => (maskedBlockPullback gain (w s) (x s) (u s) mask).up) p ∧
      ContinuousAt (fun s => (maskedBlockPullback gain (w s) (x s) (u s) mask).down) p := by
  have hpre := continuous_dense hup hx
  have hrect : Continuous (fun s => rectified (w s) (x s)) :=
    continuous_pi fun j => continuous_const.max ((continuous_apply j).comp hpre)
  have hnorm : Continuous (fun s => downInput (w s) (x s)) :=
    (continuous_rmsNorm epsilon_pos).comp hrect
  have hgain : ContinuousAt (fun s i => gain * u s i) p :=
    continuousAt_pi.mpr fun i => (continuousAt_pi.mp hu i).const_mul gain
  have hgdown : ContinuousAt (fun s => downCotangent gain (w s) (x s) (u s)) p :=
    continuousAt_rmsTangent (continuous_dense hdown hnorm) hgain
  have hbefore : ContinuousAt (fun s => reluIncomingCotangent gain (w s) (x s) (u s)) p :=
    continuousAt_rmsTangent hrect (continuousAt_denseAdjoint hdown hgdown)
  let gUp (s : α) (j : H) := if mask j then reluIncomingCotangent gain (w s) (x s) (u s) j else 0
  have hgup : ContinuousAt gUp p := continuousAt_pi.mpr fun j => by
    by_cases h : mask j
    · simpa only [gUp, ite_eq_left h] using continuousAt_pi.mp hbefore j
    · simp only [gUp, ite_eq_right h, continuousAt_const]
  refine ⟨hu.add (continuousAt_denseAdjoint hup hgup), ?_, ?_⟩
  · exact continuousAt_pi.mpr fun i => continuousAt_pi.mpr fun j =>
      (((continuous_apply i).comp hx).continuousAt).mul (continuousAt_pi.mp hgup j)
  · exact continuousAt_pi.mpr fun j => continuousAt_pi.mpr fun i =>
      (((continuous_apply j).comp hnorm).continuousAt).mul (continuousAt_pi.mp hgdown i)

example (w : ProjectedLayer (Fin 1) (Fin 1)) (x u : Fin 1 → ℝ) :=
  maskedBlockPullback_eq_native 1 w x u (fun j => decide (0 < dense w.up x j)) (fun _ => rfl)

end Transformer.Rotate90.CapriMicro.CapriNorm
