module

public import Transformer.Rotate90.CapriMicro.BlockAdjoint
public import Mathlib.Analysis.SpecialFunctions.Sqrt

/-!
# Smooth native block maps away from ReLU ties

Source: `review/flat_spectrum.md`, *The native minibatch Jacobian*.
With nonzero preactivations, the rectifier and its reverse mask agree
locally with fixed branches. The RMS divisors stay strictly positive
for every input, so the actual forward and reverse block maps are smooth.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.CapriNorm

open Filter Landscape.Neural Scale
open CapriMini (epsilon)
open CapriMini.Paired (denseAdjoint reluTangent rmsTangent)
open scoped Topology

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
variable {n : WithTop ℕ∞} {p : E}

theorem contDiffAt_dense {C H : Type*} [Fintype C] [Fintype H]
    {A : E → C → H → ℝ} {x : E → C → ℝ}
    (hA : ContDiffAt ℝ n A p) (hx : ContDiffAt ℝ n x p) :
    ContDiffAt ℝ n (fun w => dense (A w) (x w)) p := by
  apply contDiffAt_pi.mpr
  intro j
  unfold dense
  exact ContDiffAt.sum fun i _ =>
    (contDiffAt_pi.mp hx i).mul (contDiffAt_pi.mp (contDiffAt_pi.mp hA i) j)

theorem contDiffAt_denseAdjoint {C H : Type*} [Fintype C] [Fintype H]
    {A : E → C → H → ℝ} {u : E → H → ℝ}
    (hA : ContDiffAt ℝ n A p) (hu : ContDiffAt ℝ n u p) :
    ContDiffAt ℝ n (fun w => denseAdjoint (A w) (u w)) p := by
  apply contDiffAt_pi.mpr
  intro i
  unfold denseAdjoint
  exact ContDiffAt.sum fun j _ =>
    (contDiffAt_pi.mp (contDiffAt_pi.mp hA i) j).mul (contDiffAt_pi.mp hu j)

private theorem contDiffAt_rmsDivisor {I : Type*} [Fintype I]
    {x : E → I → ℝ} (hx : ContDiffAt ℝ n x p) :
    ContDiffAt ℝ n (fun w => rmsDivisor (x w)) p := by
  have hs : ContDiffAt ℝ n (fun w => ∑ i, x w i ^ 2) p :=
    ContDiffAt.sum fun i _ => (contDiffAt_pi.mp hx i).pow 2
  exact (contDiffAt_const.add (hs.div_const (Fintype.card I : ℝ))).sqrt
    (rmsNorm_radicand_pos (by norm_num [epsilon]) (x p)).ne'

theorem contDiffAt_nativeRmsNorm {I : Type*} [Fintype I]
    {x : E → I → ℝ} (hx : ContDiffAt ℝ n x p) :
    ContDiffAt ℝ n (fun w => rmsNorm epsilon (x w)) p := by
  apply contDiffAt_pi.mpr
  intro i
  exact (contDiffAt_pi.mp hx i).fun_div (contDiffAt_rmsDivisor hx) (rmsDivisor_pos (x p)).ne'

/-- The implemented RMS reverse map is smooth since its divisor never vanishes. -/
theorem contDiffAt_rmsTangent {I : Type*} [Fintype I]
    {x u : E → I → ℝ} (hx : ContDiffAt ℝ n x p) (hu : ContDiffAt ℝ n u p) :
    ContDiffAt ℝ n (fun w => rmsTangent (x w) (u w)) p := by
  let y (w : E) := rmsNorm epsilon (x w)
  have hy : ContDiffAt ℝ n y p := contDiffAt_nativeRmsNorm hx
  have hsum : ContDiffAt ℝ n (fun w => ∑ i, y w i * u w i) p :=
    ContDiffAt.sum fun i _ => (contDiffAt_pi.mp hy i).mul (contDiffAt_pi.mp hu i)
  apply contDiffAt_pi.mpr
  intro i
  exact ((contDiffAt_pi.mp hu i).sub ((contDiffAt_pi.mp hy i).mul
    (hsum.div_const (Fintype.card I : ℝ)))).fun_div (contDiffAt_rmsDivisor hx) (rmsDivisor_pos (x p)).ne'

private theorem contDiffAt_rectifier {f : E → ℝ}
    (hf : ContDiffAt ℝ n f p) (hne : f p ≠ 0) :
    ContDiffAt ℝ n (fun w => max 0 (f w)) p := by
  rcases lt_or_gt_of_ne hne with hneg | hpos
  · apply (contDiffAt_const (c := (0 : ℝ))).congr_of_eventuallyEq
    exact (hf.continuousAt.eventually_lt_const hneg).mono fun _ hw => max_eq_left hw.le
  · exact hf.congr_of_eventuallyEq
      ((hf.continuousAt.eventually_const_lt hpos).mono fun _ hw => max_eq_right hw.le)

private theorem contDiffAt_reluTangent {f u : E → ℝ}
    (hf : ContDiffAt ℝ n f p) (hu : ContDiffAt ℝ n u p) (hne : f p ≠ 0) :
    ContDiffAt ℝ n (fun w => reluTangent (f w) (u w)) p := by
  rcases lt_or_gt_of_ne hne with hneg | hpos
  · apply (contDiffAt_const (c := (0 : ℝ))).congr_of_eventuallyEq
    exact (hf.continuousAt.eventually_lt_const hneg).mono fun _ hw => ite_eq_right (not_lt.mpr hw.le)
  · exact hu.congr_of_eventuallyEq
      ((hf.continuousAt.eventually_const_lt hpos).mono fun _ hw => ite_eq_left hw)

private theorem contDiffAt_rectified {C H : Type*} [Fintype C] [Fintype H]
    {w : E → ProjectedLayer C H} {x : E → C → ℝ}
    (hup : ContDiffAt ℝ n (fun v => (w v).up) p) (hx : ContDiffAt ℝ n x p)
    (hgate : ∀ j, dense (w p).up (x p) j ≠ 0) :
    ContDiffAt ℝ n (fun v => rectified (w v) (x v)) p :=
  contDiffAt_pi.mpr fun j => contDiffAt_rectifier (contDiffAt_pi.mp (contDiffAt_dense hup hx) j) (hgate j)

/-- The native forward block is smooth when its realized ReLU gates
stay on locally constant branches. -/
theorem contDiffAt_projectedBlock {C H : Type*} [Fintype C] [Fintype H]
    {w : E → ProjectedLayer C H} {x : E → C → ℝ} (gain : ℝ)
    (hup : ContDiffAt ℝ n (fun v => (w v).up) p)
    (hdown : ContDiffAt ℝ n (fun v => (w v).down) p) (hx : ContDiffAt ℝ n x p)
    (hgate : ∀ j, dense (w p).up (x p) j ≠ 0) :
    ContDiffAt ℝ n (fun v => projectedBlock epsilon gain firstTwelveSites (w v) (x v)) p := by
  simp only [projectedBlock_firstTwelve_eq]
  have hnorm : ContDiffAt ℝ n (fun v => downInput (w v) (x v)) p :=
    contDiffAt_nativeRmsNorm (contDiffAt_rectified hup hx hgate)
  have hres := contDiffAt_nativeRmsNorm (contDiffAt_dense hdown hnorm)
  exact contDiffAt_pi.mpr fun i => (contDiffAt_pi.mp hx i).add
    (contDiffAt_const.mul (contDiffAt_pi.mp hres i))

/-- The three implemented block cotangents are smooth at a point
where all the stored preactivations are nonzero. -/
theorem contDiffAt_blockPullback {C H : Type*} [Fintype C] [Fintype H]
    {w : E → ProjectedLayer C H} {x u : E → C → ℝ} (gain : ℝ)
    (hup : ContDiffAt ℝ n (fun v => (w v).up) p)
    (hdown : ContDiffAt ℝ n (fun v => (w v).down) p)
    (hx : ContDiffAt ℝ n x p) (hu : ContDiffAt ℝ n u p)
    (hgate : ∀ j, dense (w p).up (x p) j ≠ 0) :
    ContDiffAt ℝ n (fun v => (blockPullback gain (w v) (x v) (u v)).input) p ∧
    ContDiffAt ℝ n (fun v => (blockPullback gain (w v) (x v) (u v)).up) p ∧
    ContDiffAt ℝ n (fun v => (blockPullback gain (w v) (x v) (u v)).down) p := by
  have hrect := contDiffAt_rectified hup hx hgate
  have hnorm : ContDiffAt ℝ n (fun v => downInput (w v) (x v)) p :=
    contDiffAt_nativeRmsNorm hrect
  have hgain : ContDiffAt ℝ n (fun v i => gain * u v i) p :=
    contDiffAt_pi.mpr fun i => contDiffAt_const.mul (contDiffAt_pi.mp hu i)
  have hback : ContDiffAt ℝ n (fun v => downCotangent gain (w v) (x v) (u v)) p :=
    contDiffAt_rmsTangent (contDiffAt_dense hdown hnorm) hgain
  have hbefore : ContDiffAt ℝ n (fun v => reluIncomingCotangent gain (w v) (x v) (u v)) p :=
    contDiffAt_rmsTangent hrect (contDiffAt_denseAdjoint hdown hback)
  have hmask : ContDiffAt ℝ n (fun v => upCotangent gain (w v) (x v) (u v)) p :=
    contDiffAt_pi.mpr fun j => contDiffAt_reluTangent
      (contDiffAt_pi.mp (contDiffAt_dense hup hx) j) (contDiffAt_pi.mp hbefore j) (hgate j)
  exact ⟨hu.add (contDiffAt_denseAdjoint hup hmask),
    contDiffAt_pi.mpr fun i => contDiffAt_pi.mpr fun j =>
      (contDiffAt_pi.mp hx i).mul (contDiffAt_pi.mp hmask j),
    contDiffAt_pi.mpr fun j => contDiffAt_pi.mpr fun i =>
      (contDiffAt_pi.mp hnorm j).mul (contDiffAt_pi.mp hback i)⟩

end Transformer.Rotate90.CapriMicro.CapriNorm
