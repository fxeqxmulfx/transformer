module

public import Transformer.Rotate90.CapriMicro.Continuity
public import Transformer.Rotate90.CapriMini.Gradient
public import Mathlib.Analysis.Calculus.Deriv.Slope
public import Mathlib.Analysis.SpecialFunctions.Sqrt

/-!
# Right tangents for the mask-675 forward pass

Sources: the mask-675 forward computation and `review/flat_spectrum.md`,
*Minibatch AdamW on the same split*. A ReLU whose value is zero opens
in a rightward direction exactly when the input tangent is positive.
This concerns the directional derivative of the forward computation.
AdamW still uses the prescribed backward pass in forming its direction.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.CapriNorm

open Filter Set Landscape.Neural
open CapriMini (epsilon)
open CapriMini.Paired (rmsTangent)
open scoped Topology

/-- Right tangent of ReLU at `x` with input tangent `v`. -/
noncomputable def reluRightTangent (x v : ℝ) : ℝ :=
  if 0 < x then v else if x < 0 then 0 else max 0 v

/-- The right tangent is valid even at a zero preactivation. -/
theorem hasDerivWithinAt_reluRight {f : ℝ → ℝ} {p d : ℝ}
    (hf : HasDerivWithinAt f d (Ioi p) p) :
    HasDerivWithinAt (fun t => max 0 (f t)) (reluRightTangent (f p) d) (Ioi p) p := by
  by_cases hpos : 0 < f p
  · rw [reluRightTangent, ite_eq_left hpos]
    apply hf.congr_of_eventuallyEq _ (max_eq_right hpos.le)
    filter_upwards [hf.continuousWithinAt.eventually_const_lt hpos] with t ht
    exact max_eq_right ht.le
  · by_cases hneg : f p < 0
    · rw [reluRightTangent, ite_eq_right hpos, ite_eq_left hneg]
      have hp : (fun t => max 0 (f t)) p = (fun _ : ℝ => (0 : ℝ)) p := max_eq_left hneg.le
      refine (hasDerivWithinAt_const p (Ioi p) (0 : ℝ)).congr_of_eventuallyEq ?_ hp
      filter_upwards [hf.continuousWithinAt.eventually_lt_const hneg] with t ht
      exact max_eq_left ht.le
    · have hz : f p = 0 := by linarith
      have hp : p ∉ Ioi p := lt_irrefl p
      rw [reluRightTangent, hz]
      simp only [lt_self_iff_false, ite_false]
      rw [hasDerivWithinAt_iff_tendsto_slope' hp] at hf ⊢
      have hmax : Continuous (fun v : ℝ => max 0 v) := continuous_const.max continuous_id
      refine (hmax.continuousAt.tendsto.comp hf).congr' ?_
      filter_upwards [self_mem_nhdsWithin] with t ht
      have ht' : 0 ≤ t - p := (sub_pos.mpr ht).le
      simp only [Function.comp_apply, slope_def_field, hz, sub_zero, max_self]
      rw [← max_div_div_right ht', zero_div]

/-- The exact RMS pullback uses a symmetric tangent, which is also the
forward derivative of RMSNorm with positive epsilon. -/
theorem hasDerivWithinAt_rmsNorm {I : Type*} [Fintype I] {x : ℝ → I → ℝ}
    {dx : I → ℝ} {s : Set ℝ} {p : ℝ}
    (hx : ∀ i, HasDerivWithinAt (fun t => x t i) (dx i) s p) (i : I) :
    HasDerivWithinAt (fun t => rmsNorm epsilon (x t) i) (rmsTangent (x p) dx i) s p := by
  let dot : ℝ := ∑ j, x p j * dx j
  let dim : ℝ := Fintype.card I
  let rad := epsilon + meanSquare (x p)
  let den := Real.sqrt rad
  have hrad : 0 < rad := rmsNorm_radicand_pos epsilon_pos _
  have hden : 0 < den := Real.sqrt_pos.mpr hrad
  have hsum : HasDerivWithinAt (fun t => ∑ j, x t j ^ 2) (2 * dot) s p := by
    refine (HasDerivWithinAt.fun_sum fun j _ => (hx j).pow 2).congr_deriv ?_
    simp only [dot, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j _
    ring
  have hr : HasDerivWithinAt (fun t => epsilon + meanSquare (x t)) ((2 * dot) / dim) s p :=
    (hsum.div_const dim).const_add epsilon
  have hroot := hr.sqrt hrad.ne'
  change HasDerivWithinAt (fun t => Real.sqrt (epsilon + meanSquare (x t)))
    (((2 * dot) / dim) / (2 * den)) s p at hroot
  refine ((hx i).div hroot hden.ne').congr_deriv ?_
  unfold rmsTangent rmsNorm
  change (dx i * den - x p i * (((2 * dot) / dim) / (2 * den))) / den ^ 2 =
    (dx i - (x p i / den) * ((∑ j, (x p j / den) * dx j) / dim)) / den
  have hdot : (∑ j, (x p j / den) * dx j) = dot / den := by
    simp only [dot, div_mul_eq_mul_div, Finset.sum_div]
  rw [hdot]
  have hc : 0 < dim := by
    let _ : Nonempty I := ⟨i⟩
    change (0 : ℝ) < (Fintype.card I : ℝ)
    exact_mod_cast Fintype.card_pos (α := I)
  field_simp [hden.ne', hc.ne']

/-- The two terms of the dense tangent come from its input and its matrix. -/
theorem hasDerivWithinAt_dense {C H : Type*} [Fintype C]
    {A : ℝ → C → H → ℝ} {x : ℝ → C → ℝ} {dA : C → H → ℝ} {dx : C → ℝ}
    {s : Set ℝ} {p : ℝ}
    (hA : ∀ i j, HasDerivWithinAt (fun t => A t i j) (dA i j) s p)
    (hx : ∀ i, HasDerivWithinAt (fun t => x t i) (dx i) s p) (j : H) :
    HasDerivWithinAt (fun t => dense (A t) (x t) j)
      (dense (A p) dx j + dense dA (x p) j) s p := by
  unfold dense
  refine (HasDerivWithinAt.fun_sum fun i _ => (hx i).mul (hA i j)).congr_deriv ?_
  rw [Finset.sum_add_distrib]

example : HasDerivWithinAt (fun t : ℝ => max 0 t) (1 : ℝ) (Ioi 0) 0 := by
  simpa [reluRightTangent] using hasDerivWithinAt_reluRight
    ((hasDerivAt_id (0 : ℝ)).hasDerivWithinAt (s := Ioi 0))

example := hasDerivWithinAt_rmsNorm (I := Fin 1) (x := fun t _ => t)
  (dx := fun _ => 1) (s := Ioi 0) (p := 0) (fun _ => (hasDerivAt_id 0).hasDerivWithinAt) 0

example := hasDerivWithinAt_dense (C := Fin 1) (H := Fin 1)
  (A := fun _ _ _ => 1) (dA := fun _ _ => 0) (x := fun t _ => t) (dx := fun _ => 1)
  (s := Ioi 0) (p := 0) (fun _ _ => hasDerivWithinAt_const _ _ _)
  (fun _ => (hasDerivAt_id 0).hasDerivWithinAt) 0

end Transformer.Rotate90.CapriMicro.CapriNorm
