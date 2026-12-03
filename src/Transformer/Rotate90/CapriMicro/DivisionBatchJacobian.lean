module

public import Transformer.Rotate90.CapriMicro.RowAdjointSmooth
public import Transformer.Rotate90.CapriMicro.DivisionCycleJacobian

/-!
# The native minibatch Jacobian

Source: `review/flat_spectrum.md`, *The native minibatch Jacobian*.
Taking the finite mean of the actual packed gradients preserves
smoothness on a fixed ReLU sign region. Hence the cycle derivative
can be assembled from the native minibatch derivatives themselves.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Grokking.AdamW

private theorem contDiffAt_sum_map {E I : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {w : E} {n : WithTop ℕ∞} {f : I → E → ℝ} (l : List I)
    (h : ∀ slot ∈ l, ContDiffAt ℝ n (f slot) w) :
    ContDiffAt ℝ n (fun v => (l.map fun slot => f slot v).sum) w := by
  induction l with
  | nil => exact contDiffAt_const
  | cons slot rest ih =>
    exact (h slot (List.mem_cons_self ..)).add (ih fun j hj => h j (List.mem_cons_of_mem _ hj))

/-- The actual mean on the scheduled list is smooth at weights with
nonzero gates on its rows. Repeated slots keep their multiplicity. -/
theorem contDiffAt_divisionBatchGradient {w : Weights 8 16 4} {n : WithTop ℕ∞}
    (batch : List (Fin 9312)) (hgate : divisionBatchNonzeroPreactivations w batch) :
    ContDiffAt ℝ n (fun v => divisionBatchGradient CapriMini.epsilon v batch) w := by
  apply contDiffAt_pi.mpr
  intro i
  simp only [divisionBatchGradient, CapriNorm.WithEpsilon.rowGradient_default]
  apply ContDiffAt.div_const
  apply contDiffAt_sum_map
  intro slot hs
  let row := Reference.operands slot
  exact contDiffAt_pi.mp (CapriNorm.contDiffAt_rowGradient row.1 row.2
    (division97Label row.1 row.2) (hgate slot hs)) i

/-- Each packed coordinate has the actual partial-gradient derivative
on the nonzero-gate region. -/
theorem hasFDerivAt_divisionBatchGradient_coordinate {w : Weights 8 16 4}
    (batch : List (Fin 9312)) (hgate : divisionBatchNonzeroPreactivations w batch)
    (i : Coordinate 8 16 4) :
    HasFDerivAt (fun v => divisionBatchGradient CapriMini.epsilon v batch i)
      (fderiv ℝ (fun v => divisionBatchGradient CapriMini.epsilon v batch i) w) w :=
  ((contDiffAt_pi.mp (contDiffAt_divisionBatchGradient (n := 1) batch hgate) i).differentiableAt
    (by norm_num)).hasFDerivAt

/-- Assemble the exact weighted cycle Jacobian from derivatives of the
native batch gradients, using one period of their absolute phases. -/
noncomputable def divisionCycleNativeJacobian (anchor p : ℕ) (batch : ℕ → List (Fin 9312))
    (effective : ℕ → ℝ) (w : Weights 8 16 4) : Weights 8 16 4 →L[ℝ] Weights 8 16 4 :=
  divisionCycleWeightedTargetDerivative anchor p batch effective w (fun t i =>
    fderiv ℝ (fun v => divisionBatchGradient CapriMini.epsilon v (batch (t % p)) i) w)

/-- Nonzero realized preactivations suffice for the existence of the
exact weighted target's derivative, even at a zero frozen variance. -/
theorem hasFDerivAt_divisionCycleNativeJacobian {anchor p : ℕ} {batch : ℕ → List (Fin 9312)}
    {effective : ℕ → ℝ} {w : Weights 8 16 4} (hp : 0 < p) (hperiod : Function.Periodic batch p)
    (hgate : ∀ t < p, divisionBatchNonzeroPreactivations w (batch t)) :
    HasFDerivAt (divisionCycleWeightedTargetAt anchor p batch effective)
      (divisionCycleNativeJacobian anchor p batch effective w) w := by
  unfold divisionCycleNativeJacobian
  exact hasFDerivAt_divisionCycleWeightedTargetAt_of_period (anchor := anchor)
    (effective := effective)
    (G := fun t i => fderiv ℝ (fun v => divisionBatchGradient CapriMini.epsilon v (batch t) i) w) hp hperiod
    (fun t ht i => hasFDerivAt_divisionBatchGradient_coordinate (batch t) (hgate t ht) i)

open scoped Classical in
/-- On a convex region with nonzero realized gates, the signed row
bounds can be stated directly on the native cycle Jacobian. -/
theorem divisionCycle_averagedStepPairwiseContracts_of_native_jacobian
    {anchor p : ℕ} {batch : ℕ → List (Fin 9312)} {effective : ℕ → ℝ}
    {U : Set (Weights 8 16 4)} (hU : Convex ℝ U)
    (hp : 0 < p) (hperiod : Function.Periodic batch p)
    (hgate : ∀ w ∈ U, ∀ t < p, divisionBatchNonzeroPreactivations w (batch t))
    {K q : ℝ} (hK : 0 ≤ K) (hq : 0 ≤ q)
    (hrows : ∀ w ∈ U,
      let D := divisionCycleNativeJacobian anchor p batch effective w
      ∀ i, -K ≤ D (Pi.single i 1) i ∧
        D (Pi.single i 1) i + ∑ j ∈ univ.erase i, |D (Pi.single j 1) i| ≤ q) :
    AveragedStepPairwiseContracts (divisionCycleWeightedTargetAt anchor p batch effective) U q (1 + K)⁻¹ :=
  averagedStepPairwiseContracts_of_signed_rows_on_convex
    (D := divisionCycleNativeJacobian anchor p batch effective) hU hK hq
    (fun w hw =>
      (hasFDerivAt_divisionCycleNativeJacobian (anchor := anchor) (effective := effective)
        hp hperiod (hgate w hw)).hasFDerivWithinAt)
    (fun w hw i => (hrows w hw i).1) (fun w hw i => (hrows w hw i).2)

example (w : Weights 8 16 4) :
    HasFDerivAt (divisionCycleWeightedTargetAt 0 1 (fun _ => []) (fun _ => 1))
      (divisionCycleNativeJacobian 0 1 (fun _ => []) (fun _ => 1) w) w :=
  hasFDerivAt_divisionCycleNativeJacobian (by decide) (fun _ => rfl)
    (fun _ _ _ h => (List.not_mem_nil h).elim)

end Transformer.Rotate90.CapriMicro
