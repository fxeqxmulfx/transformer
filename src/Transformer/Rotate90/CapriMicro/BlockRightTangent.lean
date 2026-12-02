module

public import Transformer.Rotate90.CapriMicro.RightTangent

/-!
# Right tangent through a projected residual block

Sources: the mask-675 forward pass and step 12 of “Normalization order
and residual scaling matter”. Propagate the input tangent and both
matrix tangents through the realized Up, ReLU, RMSNorm, Down and
RMSNorm. The residual branch adds its tangent to that of the skip.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.CapriNorm

open Set Landscape.Neural Scale
open CapriMini (epsilon)
open CapriMini.Paired (rmsTangent)

variable {C H : Type*} [Fintype C] [Fintype H]

/-- The forward right tangent of one residual block under simultaneous
changes in the input, the Up matrix and the Down matrix. -/
noncomputable def blockRightTangent (gain : ℝ) (w dw : ProjectedLayer C H)
    (x dx : C → ℝ) : C → ℝ :=
  let pre := dense w.up x
  let dpre := fun j => dense w.up dx j + dense dw.up x j
  let act := fun j => max 0 (pre j)
  let dact := fun j => reluRightTangent (pre j) (dpre j)
  let normed := rmsNorm epsilon act
  let dnormed := rmsTangent act dact
  let down := dense w.down normed
  let ddown := fun i => dense w.down dnormed i + dense dw.down normed i
  fun i => dx i + gain * rmsTangent down ddown i

/-- Every gate value, including zero, gives the indicated right tangent. -/
theorem hasDerivWithinAt_projectedBlock_right (gain : ℝ) {w : ℝ → ProjectedLayer C H}
    {dw : ProjectedLayer C H} {x : ℝ → C → ℝ} {dx : C → ℝ} {p : ℝ}
    (hup : ∀ i j, HasDerivWithinAt (fun t => (w t).up i j) (dw.up i j) (Ioi p) p)
    (hdown : ∀ j i, HasDerivWithinAt (fun t => (w t).down j i) (dw.down j i) (Ioi p) p)
    (hx : ∀ i, HasDerivWithinAt (fun t => x t i) (dx i) (Ioi p) p) (i : C) :
    HasDerivWithinAt (fun t => projectedBlock epsilon gain firstTwelveSites (w t) (x t) i)
      (blockRightTangent gain (w p) dw (x p) dx i) (Ioi p) p := by
  let act (t : ℝ) (j : H) := max 0 (dense (w t).up (x t) j)
  let dact (j : H) := reluRightTangent (dense (w p).up (x p) j)
    (dense (w p).up dx j + dense dw.up (x p) j)
  have ha (j : H) : HasDerivWithinAt (fun t => act t j) (dact j) (Ioi p) p :=
    hasDerivWithinAt_reluRight (hasDerivWithinAt_dense hup hx j)
  let normed (t : ℝ) := rmsNorm epsilon (act t)
  let dnormed := rmsTangent (act p) dact
  have hn (j : H) : HasDerivWithinAt (fun t => normed t j) (dnormed j) (Ioi p) p :=
    hasDerivWithinAt_rmsNorm ha j
  let down (t : ℝ) := dense (w t).down (normed t)
  let ddown (k : C) := dense (w p).down dnormed k + dense dw.down (normed p) k
  have hd (k : C) : HasDerivWithinAt (fun t => down t k) (ddown k) (Ioi p) p :=
    hasDerivWithinAt_dense hdown hn k
  simp_rw [projectedBlock_firstTwelve_eq]
  exact (hx i).fun_add ((hasDerivWithinAt_rmsNorm hd i).const_mul gain)

example := hasDerivWithinAt_projectedBlock_right (C := Fin 1) (H := Fin 1)
  1 (w := fun _ => ⟨fun _ _ => 1, fun _ _ => 1⟩) (dw := ⟨fun _ _ => 0, fun _ _ => 0⟩)
  (x := fun t _ => t) (dx := fun _ => 1) (p := 0)
  (fun _ _ => hasDerivWithinAt_const _ _ _)
  (fun _ _ => hasDerivWithinAt_const _ _ _)
  (fun _ => (hasDerivAt_id _).hasDerivWithinAt) 0

end Transformer.Rotate90.CapriMicro.CapriNorm
