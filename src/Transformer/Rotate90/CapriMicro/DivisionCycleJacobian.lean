module

public import Transformer.Rotate90.CapriMicro.DivisionCycleMaps
public import Transformer.Grokking.AdamW.PeriodicDirectionDerivative
public import Transformer.Grokking.AdamW.AveragedStepJacobian
public import Mathlib.Analysis.Calculus.FDeriv.Prod

/-!
# Jacobian of the native weighted cycle target

Source: `review/flat_spectrum.md`, *Differentiating the native cycle target*.
The derivative uses the two true periodic moment filters and the
absolute phases of the recurring batches. Evaluating it on a coordinate
unit vector gives the entries for the small-step contraction test.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Grokking.AdamW

/-- Differentiate each phase direction, then average with the same
effective rates and decay coefficient as the native target. -/
noncomputable def divisionCycleWeightedTargetDerivative (anchor p : ℕ)
    (batch : ℕ → List (Fin 9312)) (effective : ℕ → ℝ) (center : Weights 8 16 4)
    (G : ℕ → Coordinate 8 16 4 → Weights 8 16 4 →L[ℝ] ℝ) :
    Weights 8 16 4 →L[ℝ] Weights 8 16 4 :=
  ContinuousLinearMap.pi fun i => (-100 / (∑ r ∈ range p, effective r)) •
    (∑ r ∈ range p, effective r •
      periodicDirectionDerivative (9 / 10) (98 / 100) (1 / 100000000) p
        (fun t => divisionBatchGradient CapriMini.epsilon center (batch t) i) (fun t => G t i) (anchor + r))

/-- Scalar derivatives of the native minibatch gradients give the
full Jacobian of the exact weighted cycle target. -/
theorem hasFDerivAt_divisionCycleWeightedTargetAt
    {anchor p : ℕ} {batch : ℕ → List (Fin 9312)} {effective : ℕ → ℝ}
    {center : Weights 8 16 4} {G : ℕ → Coordinate 8 16 4 → Weights 8 16 4 →L[ℝ] ℝ}
    (hp : 0 < p) (hperiod : Function.Periodic batch p)
    (hG : ∀ t i, HasFDerivAt (fun w => divisionBatchGradient CapriMini.epsilon w (batch t) i) (G t i) center) :
    HasFDerivAt (divisionCycleWeightedTargetAt anchor p batch effective)
      (divisionCycleWeightedTargetDerivative anchor p batch effective center G) center := by
  apply hasFDerivAt_pi.mpr
  intro i
  have hd (r : ℕ) := hasFDerivAt_periodicDirection hp (b₁ := 9 / 10) (b₂ := 98 / 100)
    (epsilon := 1 / 100000000) (by norm_num) (by norm_num) (by norm_num)
    (fun w => hperiod.comp fun b => divisionBatchGradient CapriMini.epsilon w b i)
    (fun t => hG t i) (anchor + r)
  have hs := HasFDerivAt.fun_sum (u := range p) fun r _ => (hd r).const_mul (effective r)
  have hm := hs.const_mul (-100 / (∑ r ∈ range p, effective r))
  convert hm using 1
  · funext w
    simp only [divisionCycleWeightedTargetAt, divisionFrozenCycleDirection, Function.comp_apply]
    ring
  · rfl

/-- The list of differentiated batches need only cover one period.
Repeated phases reuse the derivative of the identical batch. -/
theorem hasFDerivAt_divisionCycleWeightedTargetAt_of_period
    {anchor p : ℕ} {batch : ℕ → List (Fin 9312)} {effective : ℕ → ℝ}
    {center : Weights 8 16 4} {G : ℕ → Coordinate 8 16 4 → Weights 8 16 4 →L[ℝ] ℝ}
    (hp : 0 < p) (hperiod : Function.Periodic batch p)
    (hG : ∀ t < p, ∀ i,
      HasFDerivAt (fun w => divisionBatchGradient CapriMini.epsilon w (batch t) i) (G t i) center) :
    HasFDerivAt (divisionCycleWeightedTargetAt anchor p batch effective)
      (divisionCycleWeightedTargetDerivative anchor p batch effective center (fun t => G (t % p))) center := by
  apply hasFDerivAt_divisionCycleWeightedTargetAt hp hperiod
  intro t i
  have he := hperiod.nat_mul (t / p) (t % p)
  change batch (t % p + (t / p) * p) = batch (t % p) at he
  rw [Nat.mul_comm, Nat.mod_add_div] at he
  rw [he]
  exact hG (t % p) (Nat.mod_lt t hp) i

/-- A minibatch derivative evaluated in uniformly rescaled weights
transports to the original gradient with the inverse square factor.
For Capri-Initialization take `c = √2` and RMS epsilon `eps / 2`
in the rescaled gradient function. -/
theorem hasFDerivAt_divisionBatchGradient_uniformScale {c : ℝ} (hc : 0 < c)
    (eps : ℝ) {center : Weights 8 16 4} (batch : List (Fin 9312)) (i : Coordinate 8 16 4)
    {G : Weights 8 16 4 →L[ℝ] ℝ}
    (hG : HasFDerivAt (fun w => divisionBatchGradient (eps / c ^ 2) w batch i) G center) :
    HasFDerivAt (fun w => divisionBatchGradient eps w batch i) ((c ^ 2)⁻¹ • G) (c • center) := by
  let U : Weights 8 16 4 →L[ℝ] Weights 8 16 4 := c⁻¹ • ContinuousLinearMap.id ℝ _
  have hstart : U (c • center) = center := by
    simp only [U, smul_apply, ContinuousLinearMap.id_apply, smul_smul, inv_mul_cancel₀ hc.ne', one_smul]
  have hcomp := ((hstart.symm ▸ hG).comp (c • center) U.hasFDerivAt).const_mul c⁻¹
  convert hcomp using 1
  · funext w
    have hw : (fun j => c * U w j) = w := by
      funext j
      simp only [U, smul_apply, ContinuousLinearMap.id_apply, Pi.smul_apply, smul_eq_mul,
        ← mul_assoc, mul_inv_cancel₀ hc.ne', one_mul]
    simp only [Function.comp_apply]
    rw [← hw, divisionBatchGradient_uniformScale hc]
    rw [hw, div_eq_mul_inv, mul_comm]
  · apply ContinuousLinearMap.ext
    intro u
    simp only [smul_apply, smul_eq_mul, ContinuousLinearMap.comp_apply, U, ContinuousLinearMap.id_apply,
      map_smul, mul_inv, pow_two, ← mul_assoc]

open scoped Classical in
/-- Signed row bounds on the derivative assembled from one batch
period give a neighborhood for the exact native averaged step. -/
theorem divisionCycle_exists_averagedStepContracts_of_signed_rows
    {anchor p : ℕ} {batch : ℕ → List (Fin 9312)} {effective : ℕ → ℝ}
    {center : Weights 8 16 4} {G : ℕ → Coordinate 8 16 4 → Weights 8 16 4 →L[ℝ] ℝ}
    (hp : 0 < p) (hperiod : Function.Periodic batch p)
    (hG : ∀ t < p, ∀ i,
      HasFDerivAt (fun w => divisionBatchGradient CapriMini.epsilon w (batch t) i) (G t i) center)
    (hfixed : divisionCycleWeightedTargetAt anchor p batch effective center = center)
    {K q : ℝ} (hK : 0 ≤ K) (hq : 0 ≤ q) (hq' : q < 1)
    (hrows :
      let D := divisionCycleWeightedTargetDerivative anchor p batch effective center (fun t => G (t % p))
      ∀ i, -K ≤ D (Pi.single i 1) i ∧
        D (Pi.single i 1) i + ∑ j ∈ univ.erase i, |D (Pi.single j 1) i| ≤ q) :
    ∃ radius > 0, AveragedStepContracts (divisionCycleWeightedTargetAt anchor p batch effective)
      center (Metric.closedBall center radius) ((1 + q) / 2) (1 + K)⁻¹ :=
  exists_averagedStepContracts_of_hasFDerivAt hfixed
    (hasFDerivAt_divisionCycleWeightedTargetAt_of_period hp hperiod hG) hK hq hq'
    (fun i => (hrows i).1) (fun i => (hrows i).2)

open scoped Classical in
/-- Uniform signed row bounds on the native Jacobian give the
pairwise estimate without assuming a fixed point in advance. -/
theorem divisionCycle_averagedStepPairwiseContracts_of_signed_rows
    {anchor p : ℕ} {batch : ℕ → List (Fin 9312)} {effective : ℕ → ℝ}
    {U : Set (Weights 8 16 4)} (hU : Convex ℝ U)
    {G : Weights 8 16 4 → ℕ → Coordinate 8 16 4 → Weights 8 16 4 →L[ℝ] ℝ}
    (hp : 0 < p) (hperiod : Function.Periodic batch p)
    (hG : ∀ w ∈ U, ∀ t < p, ∀ i,
      HasFDerivAt (fun v => divisionBatchGradient CapriMini.epsilon v (batch t) i) (G w t i) w)
    {K q : ℝ} (hK : 0 ≤ K) (hq : 0 ≤ q)
    (hrows : ∀ w ∈ U,
      let D := divisionCycleWeightedTargetDerivative anchor p batch effective w (fun t => G w (t % p))
      ∀ i, -K ≤ D (Pi.single i 1) i ∧
        D (Pi.single i 1) i + ∑ j ∈ univ.erase i, |D (Pi.single j 1) i| ≤ q) :
    AveragedStepPairwiseContracts (divisionCycleWeightedTargetAt anchor p batch effective) U q (1 + K)⁻¹ :=
  averagedStepPairwiseContracts_of_signed_rows_on_convex hU hK hq
    (fun w hw => (hasFDerivAt_divisionCycleWeightedTargetAt_of_period hp hperiod (hG w hw)).hasFDerivWithinAt)
    (fun w hw i => (hrows w hw i).1) (fun w hw i => (hrows w hw i).2)

example (center : Weights 8 16 4) :
    HasFDerivAt (divisionCycleWeightedTargetAt 0 1 (fun _ => []) (fun _ => 1))
      (divisionCycleWeightedTargetDerivative 0 1 (fun _ => []) (fun _ => 1) center (fun _ _ => 0))
      center := by
  apply hasFDerivAt_divisionCycleWeightedTargetAt (by decide) (fun _ => rfl)
  intro t i
  simpa only [divisionBatchGradient, List.map_nil, List.sum_nil, zero_div] using
    hasFDerivAt_const (𝕜 := ℝ) (0 : ℝ) center

end Transformer.Rotate90.CapriMicro
