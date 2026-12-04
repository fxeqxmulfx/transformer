module

public import Transformer.Rotate90.CapriMicro.V1
public import Transformer.CapriMilli.V1.RMSBackward
public import Mathlib.Analysis.Calculus.FDeriv.WithLp
public import Mathlib.Analysis.SpecialFunctions.Sigmoid

/-!
# Two-sided bounds for the Capri Micro v1 reverse pass

Differentiate the two projections, SiLU and the two RMS maps in the mask-675
block of the native v1 division experiment. The adjoint of the skip is the
identity. The product of the five branch operator norms bounds how far the
input cotangent can move from the incoming cotangent.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.V1

open Landscape.Neural Scale CapriMilli.V1
open CapriMini (epsilon residualGain)
open scoped InnerProduct

abbrev Vec (I : Type*) := EuclideanSpace ℝ I

variable {C H : Type*} [Fintype C] [Fintype H]

/-- The native row-vector product as a continuous linear map on Euclidean rows. -/
noncomputable def projection (A : C → H → ℝ) : Vec C →L[ℝ] Vec H := by
  classical
  exact (Matrix.toEuclideanLin (Matrix.of (fun j i => A i j))).toContinuousLinearMap

theorem projection_apply (A : C → H → ℝ) (x : Vec C) :
    projection A x = WithLp.toLp 2 (dense A x.ofLp) := by
  classical
  change Matrix.toLpLin 2 2 _ x = _
  rw [Matrix.toLpLin_apply]
  congr 1
  funext j
  simp [Matrix.mulVec, dotProduct, dense, mul_comm]

noncomputable def gate (x : Vec H) : Vec H := WithLp.toLp 2 (fun j => silu (x j))

/-- Differentiate SiLU at the raw Up output, as the native adjoint does. -/
theorem silu_derivative (t : ℝ) : HasDerivAt silu
    (Real.sigmoid t + t * (Real.sigmoid t * (1 - Real.sigmoid t))) t := by
  rw [show silu = id * Real.sigmoid from funext fun t => by simp [silu, div_eq_mul_inv, Real.sigmoid_def]]
  simpa [add_comm] using
    (hasDerivAt_id t).mul (Real.hasDerivAt_sigmoid t)

theorem gate_diff (x : Vec H) : DifferentiableAt ℝ gate x :=
  (differentiableAt_piLp 2).mpr fun i =>
    by
      let p : Vec H →L[ℝ] ℝ := PiLp.proj 2 (fun _ : H => ℝ) i
      change DifferentiableAt ℝ (silu ∘ p) x
      exact (silu_derivative (x i)).differentiableAt.comp x p.differentiableAt

/-- The diagonal entries of the actual SiLU Jacobian, in native coordinates. -/
theorem gate_derivative_apply (x v : Vec H) (i : H) :
    (fderiv ℝ gate x v) i =
      (Real.sigmoid (x i) + x i * (Real.sigmoid (x i) * (1 - Real.sigmoid (x i)))) * v i := by
  let p : Vec H →L[ℝ] ℝ := PiLp.proj 2 (fun _ : H => ℝ) i
  have h₁ := p.hasFDerivAt.comp x (gate_diff x).hasFDerivAt
  have h₂ := (silu_derivative (x i)).comp_hasFDerivAt x p.hasFDerivAt
  have he := h₁.unique h₂
  exact congrArg (fun L : Vec H →L[ℝ] ℝ => L v) he |>.trans (by simp [p])

/-- Realized branch Jacobian, before multiplication by the residual gain. -/
noncomputable def branchJacobian (w : ProjectedLayer C H) (x : Vec C) : Vec C →L[ℝ] Vec C :=
  let up := projection w.up
  let down := projection w.down
  let z := up x
  let a := gate z
  let d := down (rmsVector epsilon a)
  (rmsJacobian epsilon d).comp (down.comp ((rmsJacobian epsilon a).comp
    ((fderiv ℝ gate z).comp up)))

/-- Euclidean version of the actual coordinate block, with no approximation. -/
noncomputable def vectorBlock (g : ℝ) (w : ProjectedLayer C H) (x : Vec C) : Vec C :=
  WithLp.toLp 2 (block g w x.ofLp)

theorem block_derivative (g : ℝ) (w : ProjectedLayer C H) (x : Vec C) :
    HasFDerivAt (vectorBlock g w) (ContinuousLinearMap.id ℝ _ + g • branchJacobian w x) x := by
  let up := projection w.up
  let down := projection w.down
  have he : 0 < epsilon := by norm_num [epsilon]
  have ha := (gate_diff (up x)).hasFDerivAt.comp x up.hasFDerivAt
  have hn := (rmsVector_hasFDerivAt he _).comp x ha
  have hd := down.hasFDerivAt.comp x hn
  have hw := (rmsVector_hasFDerivAt he _).comp x hd
  have hf : vectorBlock g w = id + g • (rmsVector epsilon ∘ down ∘ rmsVector epsilon ∘ gate ∘ up) := by
    funext v
    simp only [vectorBlock, up, down, Function.comp_apply, Pi.add_apply, Pi.smul_apply,
      projection_apply, id_eq, gate, rmsVector]
    rfl
  rw [hf]
  exact (hasFDerivAt_id (𝕜 := ℝ) x).add (hw.const_smul g)

/-- The actual component operator norms give a checkpoint-specific branch budget. -/
noncomputable def branchBudget (w : ProjectedLayer C H) (x : Vec C) : ℝ :=
  let up := projection w.up
  let down := projection w.down
  let a := gate (up x)
  ‖rmsJacobian epsilon (down (rmsVector epsilon a))‖ *
    (‖down‖ * (‖rmsJacobian epsilon a‖ * (‖fderiv ℝ gate (up x)‖ * ‖up‖)))

theorem branch_norm_le (w : ProjectedLayer C H) (x : Vec C) :
    ‖branchJacobian w x‖ ≤ branchBudget w x := by
  unfold branchJacobian branchBudget
  exact (ContinuousLinearMap.opNorm_comp_le _ _).trans (mul_le_mul_of_nonneg_left
    ((ContinuousLinearMap.opNorm_comp_le _ _).trans (mul_le_mul_of_nonneg_left
      ((ContinuousLinearMap.opNorm_comp_le _ _).trans (mul_le_mul_of_nonneg_left
        (ContinuousLinearMap.opNorm_comp_le _ _) (norm_nonneg _))) (norm_nonneg _))) (norm_nonneg _))

/-- Two-sided bounds for the transpose of the true block derivative on an
arbitrary cotangent. The lower factor is positive whenever the branch budget
times the gain is below one. -/
theorem backward_interval (g : ℝ) (w : ProjectedLayer C H) (x u : Vec C) :
    let k := |g| * branchBudget w x
    max 0 (1-k) * ‖u‖ ≤ ‖((fderiv ℝ (vectorBlock g w) x)†) u‖ ∧
      ‖((fderiv ℝ (vectorBlock g w) x)†) u‖ ≤ (1+k) * ‖u‖ := by
  dsimp only
  rw [(block_derivative g w x).fderiv, map_add, ContinuousLinearMap.adjoint_id]
  let v := ((g • branchJacobian w x)†) u
  change max 0 _ * ‖u‖ ≤ ‖u + v‖ ∧ ‖u + v‖ ≤ _
  have hv : ‖v‖ ≤ (|g| * branchBudget w x) * ‖u‖ := by
    have h := ((g • branchJacobian w x)†).le_opNorm u
    rw [ContinuousLinearMap.adjoint.norm_map, norm_smul, Real.norm_eq_abs] at h
    exact h.trans (mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left (branch_norm_le w x) (abs_nonneg g)) (norm_nonneg u))
  have hlow : ‖u‖ ≤ ‖u + v‖ + ‖v‖ := by simpa using norm_sub_le (u + v) v
  constructor
  · rw [max_mul_of_nonneg _ _ (norm_nonneg u), zero_mul]
    exact max_le (norm_nonneg _) (by linarith)
  · linarith [norm_add_le u v]

example (w : Weights 8 16 4) (x u : Vec (Channel 8)) :=
  backward_interval (residualGain 4) (CapriNorm.layer w 0) x u

end Transformer.Rotate90.CapriMicro.V1
