module

public import Transformer.Rotate90.CapriMicro.DivisionBatchJacobian
public import Transformer.Rotate90.CapriMicro.DivisionCycleBasinContinuity
public import Transformer.Grokking.AdamW.PeriodicDirectionDerivativeContinuity
public import Mathlib.Topology.Algebra.Module.Spaces.ContinuousLinearMap

/-!
# Continuity of the native cycle Jacobian

Source: `review/flat_spectrum.md`, *The cycle Jacobian at zero variance*.
Smoothness of the recurring batches and cancellation of the square-root
factor give continuity of the full Jacobian at nonzero gate preactivations.
Strict signed row estimates at one candidate therefore persist nearby.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Finset Grokking.AdamW
open scoped Topology

/-- The exact weighted cycle Jacobian is continuous at a weight
with nonzero realized preactivations. The frozen variances may vanish. -/
theorem continuousAt_divisionCycleNativeJacobian {anchor p : ℕ} {batch : ℕ → List (Fin 9312)}
    {effective : ℕ → ℝ} {w : Weights 8 16 4} (hp : 0 < p) (hperiod : Function.Periodic batch p)
    (hgate : ∀ t < p, divisionBatchNonzeroPreactivations w (batch t)) :
    ContinuousAt (divisionCycleNativeJacobian anchor p batch effective) w := by
  let g (i : Coordinate 8 16 4) (t : ℕ) (v : Weights 8 16 4) :=
    divisionBatchGradient CapriMini.epsilon v (batch t) i
  let G (i : Coordinate 8 16 4) (t : ℕ) (v : Weights 8 16 4) :=
    fderiv ℝ (g i (t % p)) v
  have hg (i : Coordinate 8 16 4) (t : ℕ) : ContinuousAt (g i t) w := by
    have he := hperiod.nat_mul (t / p) (t % p)
    change batch (t % p + (t / p) * p) = batch (t % p) at he
    rw [Nat.mul_comm, Nat.mod_add_div] at he
    dsimp only [g]
    rw [he]
    exact continuousAt_pi.mp
      (continuousAt_divisionBatchGradient _ (hgate _ (Nat.mod_lt t hp))) i
  have hG (i : Coordinate 8 16 4) (t : ℕ) : ContinuousAt (G i t) w := by
    have h := contDiffAt_pi.mp
      (contDiffAt_divisionBatchGradient (n := 1) _ (hgate _ (Nat.mod_lt t hp))) i
    exact (ContDiffAt.fderiv_right_succ (n := 0) (by simpa only [zero_add] using h)).continuousAt
  have hd (i : Coordinate 8 16 4) (r : ℕ) :=
    continuousAt_periodicDirectionDerivative (b₁ := 9 / 10) (b₂ := 98 / 100) (epsilon := 1 / 100000000)
      (g := g i) (G := G i) hp (by norm_num) (by norm_num) (by norm_num)
      (fun v => hperiod.comp (fun b => divisionBatchGradient CapriMini.epsilon v b i))
      (hg i) (hG i) (anchor + r)
  let row (v : Weights 8 16 4) (i : Coordinate 8 16 4) :=
    (-100 / (∑ r ∈ range p, effective r)) •
      (∑ r ∈ range p, effective r • periodicDirectionDerivative (9 / 10) (98 / 100) (1 / 100000000)
        p (fun t => g i t v) (fun t => G i t v) (anchor + r))
  have hrow (i : Coordinate 8 16 4) : ContinuousAt (fun v => row v i) w := by
    dsimp only [row]
    exact (tendsto_finsetSum _ fun r _ => (hd i r).tendsto.const_smul (effective r)).const_smul _
  let assemble : (Coordinate 8 16 4 → (Weights 8 16 4 →L[ℝ] ℝ)) ≃L[ℝ]
      (Weights 8 16 4 →L[ℝ] Weights 8 16 4) :=
    ContinuousLinearMap.piEquivL ℝ (Weights 8 16 4) (fun _ => ℝ)
  exact assemble.continuous.continuousAt.comp (continuousAt_pi.mpr hrow)

open scoped Classical in
/-- Strict signed Jacobian rows at a candidate and nonzero gates at
that candidate give a ball of pairwise contraction. On the same ball
the recurring native gradients are continuous. -/
theorem divisionCycle_exists_pairwise_contraction_ball_of_strict_rows
    {anchor p : ℕ} {batch : ℕ → List (Fin 9312)} {effective : ℕ → ℝ}
    {candidate : Weights 8 16 4} (hp : 0 < p) (hperiod : Function.Periodic batch p)
    (hgate : ∀ t < p, divisionBatchNonzeroPreactivations candidate (batch t))
    {K q : ℝ} (hK : 0 ≤ K) (hq : 0 ≤ q)
    (hrows :
      let D := divisionCycleNativeJacobian anchor p batch effective candidate
      ∀ i, -K < D (Pi.single i 1) i ∧
        D (Pi.single i 1) i + ∑ j ∈ univ.erase i, |D (Pi.single j 1) i| < q) :
    ∃ R > 0, (∀ t < p, ContinuousOn (fun v => divisionBatchGradient CapriMini.epsilon v (batch t))
      (Metric.closedBall candidate R)) ∧
      AveragedStepPairwiseContracts (divisionCycleWeightedTargetAt anchor p batch effective)
        (Metric.closedBall candidate R) q (1 + K)⁻¹ := by
  let D := divisionCycleNativeJacobian anchor p batch effective
  have hD := continuousAt_divisionCycleNativeJacobian (anchor := anchor) (effective := effective) hp hperiod hgate
  have hentry (i j : Coordinate 8 16 4) : ContinuousAt (fun v => D v (Pi.single j 1) i) candidate := by
    have hvec : ContinuousAt (fun v => D v (Pi.single j 1)) candidate :=
      hD.clm_apply continuousAt_const
    exact (continuousAt_pi.mp hvec) i
  have hnear (i : Coordinate 8 16 4) :
      ∀ᶠ v in 𝓝 candidate, -K ≤ D v (Pi.single i 1) i ∧
        D v (Pi.single i 1) i + ∑ j ∈ univ.erase i, |D v (Pi.single j 1) i| ≤ q := by
    have hlt := (hentry i i).eventually_const_lt (hrows i).1
    have hsum : ContinuousAt (fun v => ∑ j ∈ univ.erase i, |D v (Pi.single j 1) i|) candidate :=
      tendsto_finsetSum _ fun j _ => (hentry i j).abs
    have hq' := ((hentry i i).add hsum).eventually_lt_const (hrows i).2
    exact (hlt.and hq').mono fun _ hv => ⟨hv.1.le, hv.2.le⟩
  obtain ⟨δ, hδ, hδ'⟩ := Metric.eventually_nhds_iff.mp (eventually_all.mpr hnear)
  obtain ⟨ρ, hρ, hρ'⟩ := divisionCycle_exists_nonzero_preactivation_ball candidate p batch hgate
  let R := min (δ / 2) ρ
  have hR : 0 < R := lt_min (by positivity) hρ
  have hgates (v : Weights 8 16 4) (hv : v ∈ Metric.closedBall candidate R) (t : ℕ) (ht : t < p) :
      divisionBatchNonzeroPreactivations v (batch t) :=
    hρ' v (Metric.closedBall_subset_closedBall (min_le_right _ _) hv) t ht
  refine ⟨R, hR, fun t ht v hv =>
    (continuousAt_divisionBatchGradient _ (hgates v hv t ht)).continuousWithinAt, ?_⟩
  apply divisionCycle_averagedStepPairwiseContracts_of_native_jacobian
    (convex_closedBall _ _) hp hperiod hgates hK hq
  intro v hv
  dsimp only
  intro i
  exact hδ' (((Metric.mem_closedBall.mp hv).trans (min_le_left _ _)).trans_lt (by linarith only [hδ])) i

example (w : Weights 8 16 4) :
    ContinuousAt (divisionCycleNativeJacobian 0 1 (fun _ => []) (fun _ => 1)) w :=
  continuousAt_divisionCycleNativeJacobian (by decide) (fun _ => rfl)
    (fun _ _ _ h => (List.not_mem_nil h).elim)

end Transformer.Rotate90.CapriMicro
