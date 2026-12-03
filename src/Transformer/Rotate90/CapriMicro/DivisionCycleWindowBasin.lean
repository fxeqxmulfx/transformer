module

public import Transformer.Rotate90.CapriMicro.DivisionCycleFiniteHistory
public import Transformer.Rotate90.CapriMicro.DivisionCycleWindowJacobian
public import Transformer.Rotate90.CapriMicro.DivisionCycleSparseShares

/-!
# Native candidate-ball attraction from finite windows

Source: `review/flat_spectrum.md`, *A finite-history bound for the cycle Jacobian*.
The window target bounds the balance defect at one point. The window
Jacobian gives contraction on a prescribed ball. Together they
give a native positive-rate continuation with the chosen limit bound.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Finset Grokking.AdamW
open scoped Topology

open scoped Classical in
/-- Finite-history balance and row bounds for a sparse profile on
the actual sampler imply a convergent positive-rate continuation.
Both the entry distance and the allowed limit displacement use the
same prescribed candidate radius. -/
theorem divisionContinuation_exists_weighted_tail_of_window_bounds
    {seed : UInt32} {oldRate : ℕ → ℝ} {baseline : ℕ → DivisionAdamWState}
    (hbaseline : ∀ t, divisionAdamWContinuation oldRate t seed = some (baseline t))
    (anchor length : ℕ) (hbefore : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) (batch : ℕ → List (Fin 9312)) (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (baseline t) t).2) =ᶠ[atTop] batch)
    (sparse : ℕ → ℝ) (hnonneg : ∀ r < p, 0 ≤ sparse r) (hsum : (∑ r ∈ range p, sparse r) = 1)
    (candidate : Weights 8 16 4) {R displacement B L K q : ℝ}
    (hq : 0 ≤ q) (hq' : q < 1) (hK : 0 ≤ K)
    (hstart : dist (baseline anchor).weights candidate < R) (hdisplacement : displacement < R)
    (hgate : ∀ w ∈ Metric.closedBall candidate R, ∀ t < p, divisionBatchNonzeroPreactivations w (batch t))
    (hB : ∀ w ∈ Metric.closedBall candidate R, ∀ i t, |divisionBatchGradient CapriMini.epsilon w (batch t) i| ≤ B)
    (hL : ∀ w ∈ Metric.closedBall candidate R, ∀ i t,
      ‖fderiv ℝ (fun v => divisionBatchGradient CapriMini.epsilon v (batch (t % p)) i) w‖ ≤ L)
    (hdefect : dist (divisionCycleWeightedWindowTargetAt anchor p length batch sparse candidate) candidate +
      100 * divisionCycleWindowDirectionError B length < (1 - q) * displacement)
    (hrows : ∀ w ∈ Metric.closedBall candidate R,
      let A := divisionCycleWindowJacobian anchor p length batch sparse w
      let error := 100 * periodicWindowJacobianError (1 / 100000000) B L length
      ∀ i, -K + error ≤ A (Pi.single i 1) i ∧
        A (Pi.single i 1) i + ∑ j ∈ univ.erase i, |A (Pi.single j 1) i| ≤ q - error) :
    ∃ (rate : ℕ → ℝ) (s : ℕ → DivisionAdamWState) (z : Weights 8 16 4),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (s t)) ∧
      (∀ t ≤ anchor, s t = baseline t) ∧
      Tendsto (fun t => (s t).weights) atTop (𝓝 z) ∧ z ∈ Metric.closedBall candidate displacement := by
  have htotal : 0 < ∑ r ∈ range p, sparse r := by rw [hsum]; exact zero_lt_one
  have hcenter : candidate ∈ Metric.closedBall candidate R :=
    Metric.mem_closedBall.mpr (by rw [dist_self]; exact (dist_nonneg.trans_lt hstart).le)
  have he := divisionCycleWeightedTargetAt_window_error anchor length hp hperiod sparse hnonneg htotal
    candidate (hB candidate hcenter)
  have hbal : dist (divisionCycleWeightedTargetAt anchor p batch sparse candidate) candidate <
      (1 - q) * displacement := by
    let full := divisionCycleWeightedTargetAt anchor p batch sparse candidate
    let window := divisionCycleWeightedWindowTargetAt anchor p length batch sparse candidate
    calc
      dist full candidate ≤ dist full window + dist window candidate := dist_triangle _ _ _
      _ ≤ 100 * divisionCycleWindowDirectionError B length + dist window candidate :=
        add_le_add (by rw [dist_eq_norm]; exact he) le_rfl
      _ < _ := by rw [add_comm]; exact hdefect
  have hc := divisionCycle_averagedStepPairwiseContracts_of_window_rows anchor length hp hperiod sparse
    hnonneg htotal (convex_closedBall candidate R) hgate hB hL hK hq hrows
  exact divisionContinuation_exists_weighted_tail_of_sparse_target_in_candidate_ball hbaseline anchor hbefore
    hp batch hperiod hbatch sparse hnonneg hsum candidate hq hq' (by positivity) hbal hstart hdisplacement hgate hc

end Transformer.Rotate90.CapriMicro
