module

public import Transformer.Rotate90.CapriMicro.DivisionBatchJacobian
public import Transformer.Rotate90.CapriMicro.DivisionCycleJacobianContinuity
public import Transformer.Grokking.AdamW.PeriodicWindowJacobian

/-!
# Finite-history operator-norm bounds for the native cycle Jacobian

Source: `review/flat_spectrum.md`, *A finite-history bound for the cycle Jacobian*.
Nonnegative phase shares preserve the per-phase error bound. The
operator norm on the packed weights is the sup norm, so composing
the rows adds no factor for the number of parameters.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Grokking.AdamW

/-- The native cycle Jacobian estimated from finite minibatch windows. -/
noncomputable def divisionCycleWindowJacobian (anchor p length : ℕ)
    (batch : ℕ → List (Fin 9312)) (effective : ℕ → ℝ) (w : Weights 8 16 4) :
    Weights 8 16 4 →L[ℝ] Weights 8 16 4 :=
  ContinuousLinearMap.pi fun i => (-100 / (∑ r ∈ range p, effective r)) •
    (∑ r ∈ range p, effective r • periodicWindowDirectionDerivative (1 / 100000000) p
      (fun t => divisionBatchGradient CapriMini.epsilon w (batch t) i)
      (fun t => fderiv ℝ (fun v => divisionBatchGradient CapriMini.epsilon v (batch (t % p)) i) w)
      (anchor + r) length)

/-- A uniform bound on the input gradients and their derivatives
gives an error bound on the full weighted native Jacobian. -/
theorem divisionCycleNativeJacobian_window_error (anchor length : ℕ) {p : ℕ} (hp : 0 < p)
    {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (effective : ℕ → ℝ) (heff : ∀ r < p, 0 ≤ effective r)
    (htotal : 0 < ∑ r ∈ range p, effective r) (w : Weights 8 16 4)
    (hgate : ∀ t < p, divisionBatchNonzeroPreactivations w (batch t)) {B L : ℝ}
    (hB : ∀ i t, |divisionBatchGradient CapriMini.epsilon w (batch t) i| ≤ B)
    (hL : ∀ i t, ‖fderiv ℝ (fun v => divisionBatchGradient CapriMini.epsilon v (batch (t % p)) i) w‖ ≤ L) :
    ‖divisionCycleNativeJacobian anchor p batch effective w -
      divisionCycleWindowJacobian anchor p length batch effective w‖ ≤
        100 * periodicWindowJacobianError (1 / 100000000) B L length := by
  let eps : ℝ := 1 / 100000000
  let total := ∑ r ∈ range p, effective r
  let error := periodicWindowJacobianError eps B L length
  have hB₀ : 0 ≤ B := (abs_nonneg _).trans (hB (.inl (0, (0, 0))) 0)
  have hL₀ : 0 ≤ L := (norm_nonneg _).trans (hL (.inl (0, (0, 0))) 0)
  have herr : 0 ≤ error := by unfold error periodicWindowJacobianError eps; positivity
  let g (i : Coordinate 8 16 4) (t : ℕ) (v : Weights 8 16 4) :=
    divisionBatchGradient CapriMini.epsilon v (batch t) i
  let G (i : Coordinate 8 16 4) (t : ℕ) := fderiv ℝ (g i (t % p)) w
  have hg (i : Coordinate 8 16 4) (t : ℕ) : HasFDerivAt (g i t) (G i t) w := by
    have he := hperiod.nat_mul (t / p) (t % p)
    change batch (t % p + (t / p) * p) = batch (t % p) at he
    rw [Nat.mul_comm, Nat.mod_add_div] at he
    dsimp only [g, G]
    rw [he]
    exact hasFDerivAt_divisionBatchGradient_coordinate _ (hgate _ (Nat.mod_lt t hp)) i
  let D (i : Coordinate 8 16 4) (r : ℕ) :=
    periodicDirectionDerivative (9 / 10) (98 / 100) eps p (fun t => g i t w) (G i) (anchor + r)
  let W (i : Coordinate 8 16 4) (r : ℕ) :=
    periodicWindowDirectionDerivative eps p (fun t => g i t w) (G i) (anchor + r) length
  have hd (i : Coordinate 8 16 4) (r : ℕ) : ‖D i r - W i r‖ ≤ error :=
    norm_periodicDirectionDerivative_sub_window_le hp (by norm_num) (g := g i)
      (fun v => hperiod.comp (fun b => divisionBatchGradient CapriMini.epsilon v b i))
      (hg i) (hB i) (hL i) (anchor + r) length
  have hrow (i : Coordinate 8 16 4) :
      ‖(-100 / total) • (∑ r ∈ range p, effective r • D i r) -
        (-100 / total) • (∑ r ∈ range p, effective r • W i r)‖ ≤ 100 * error := by
    have hs : ‖∑ r ∈ range p, effective r • (D i r - W i r)‖ ≤ total * error := by
      refine (norm_sum_le _ _).trans ?_
      change _ ≤ (∑ r ∈ range p, effective r) * error
      rw [sum_mul]
      apply sum_le_sum
      intro r hr
      have he := heff r (mem_range.mp hr)
      rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg he]
      exact mul_le_mul_of_nonneg_left (hd i r) he
    have he :
        (-100 / total : ℝ) • (∑ r ∈ range p, effective r • D i r) -
          (-100 / total : ℝ) • (∑ r ∈ range p, effective r • W i r) =
        (-100 / total : ℝ) • (∑ r ∈ range p, effective r • (D i r - W i r)) := by
      simp only [smul_sub, sum_sub_distrib]
    change ‖(-100 / total : ℝ) • (∑ r ∈ range p, effective r • D i r) -
        (-100 / total : ℝ) • (∑ r ∈ range p, effective r • W i r)‖ ≤ 100 * error
    rw [he]
    rw [norm_smul, Real.norm_eq_abs, abs_div, abs_of_pos htotal, show |(-100 : ℝ)| = 100 by norm_num]
    exact (mul_le_mul_of_nonneg_left hs (div_nonneg (by norm_num) htotal.le)).trans_eq
      (by rw [← mul_assoc, div_mul_cancel₀ _ (show total ≠ 0 from htotal.ne')])
  apply ContinuousLinearMap.opNorm_le_bound _ (mul_nonneg (by norm_num) herr)
  intro x
  apply (pi_norm_le_iff_of_nonneg (mul_nonneg (mul_nonneg (by norm_num) herr) (norm_nonneg _))).mpr
  intro i
  let row := (-100 / total) • (∑ r ∈ range p, effective r • D i r) -
    (-100 / total) • (∑ r ∈ range p, effective r • W i r)
  change ‖row x‖ ≤ _
  exact (row.le_opNorm x).trans (mul_le_mul_of_nonneg_right (hrow i) (norm_nonneg x))

open scoped Classical in
/-- The finite-window rows certify a contraction ball if their strict
slack exceeds the explicit operator error. -/
theorem divisionCycle_exists_contraction_ball_of_window_rows
    (anchor length : ℕ) {p : ℕ} (hp : 0 < p)
    {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (effective : ℕ → ℝ) (heff : ∀ r < p, 0 ≤ effective r)
    (htotal : 0 < ∑ r ∈ range p, effective r) (w : Weights 8 16 4)
    (hgate : ∀ t < p, divisionBatchNonzeroPreactivations w (batch t)) {B L K q : ℝ}
    (hB : ∀ i t, |divisionBatchGradient CapriMini.epsilon w (batch t) i| ≤ B)
    (hL : ∀ i t, ‖fderiv ℝ (fun v => divisionBatchGradient CapriMini.epsilon v (batch (t % p)) i) w‖ ≤ L)
    (hK : 0 ≤ K) (hq : 0 ≤ q)
    (hrows :
      let A := divisionCycleWindowJacobian anchor p length batch effective w
      let error := 100 * periodicWindowJacobianError (1 / 100000000) B L length
      ∀ i, -K + error < A (Pi.single i 1) i ∧
        A (Pi.single i 1) i + ∑ j ∈ univ.erase i, |A (Pi.single j 1) i| < q - error) :
    ∃ R > 0, (∀ t < p, ContinuousOn (fun v => divisionBatchGradient CapriMini.epsilon v (batch t))
      (Metric.closedBall w R)) ∧
      AveragedStepPairwiseContracts (divisionCycleWeightedTargetAt anchor p batch effective)
        (Metric.closedBall w R) q (1 + K)⁻¹ := by
  let D := divisionCycleNativeJacobian anchor p batch effective w
  let A := divisionCycleWindowJacobian anchor p length batch effective w
  let error := 100 * periodicWindowJacobianError (1 / 100000000) B L length
  have he : ‖D - A‖ ≤ error :=
    divisionCycleNativeJacobian_window_error anchor length hp hperiod effective heff htotal w hgate hB hL
  apply divisionCycle_exists_pairwise_contraction_ball_of_strict_rows hp hperiod hgate hK hq
  dsimp only
  intro i
  obtain ⟨hdiag, hrow⟩ := signed_row_le_of_opNorm_sub_le D A he i
  obtain ⟨hdiag', hrow'⟩ := hrows i
  change -K < D (Pi.single i 1) i ∧
    D (Pi.single i 1) i + ∑ j ∈ univ.erase i, |D (Pi.single j 1) i| < q
  exact ⟨by linarith only [hdiag, hdiag', neg_abs_le (D (Pi.single i 1) i - A (Pi.single i 1) i)],
    by linarith only [hrow, hrow']⟩

open scoped Classical in
/-- Uniform window row bounds certify contraction on the prescribed
convex region. The row budgets include the same operator allowance
at each weight in the region. -/
theorem divisionCycle_averagedStepPairwiseContracts_of_window_rows
    (anchor length : ℕ) {p : ℕ} (hp : 0 < p)
    {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (effective : ℕ → ℝ) (heff : ∀ r < p, 0 ≤ effective r)
    (htotal : 0 < ∑ r ∈ range p, effective r) {U : Set (Weights 8 16 4)} (hU : Convex ℝ U)
    (hgate : ∀ w ∈ U, ∀ t < p, divisionBatchNonzeroPreactivations w (batch t)) {B L K q : ℝ}
    (hB : ∀ w ∈ U, ∀ i t, |divisionBatchGradient CapriMini.epsilon w (batch t) i| ≤ B)
    (hL : ∀ w ∈ U, ∀ i t, ‖fderiv ℝ (fun v => divisionBatchGradient CapriMini.epsilon v (batch (t % p)) i) w‖ ≤ L)
    (hK : 0 ≤ K) (hq : 0 ≤ q)
    (hrows : ∀ w ∈ U,
      let A := divisionCycleWindowJacobian anchor p length batch effective w
      let error := 100 * periodicWindowJacobianError (1 / 100000000) B L length
      ∀ i, -K + error ≤ A (Pi.single i 1) i ∧
        A (Pi.single i 1) i + ∑ j ∈ univ.erase i, |A (Pi.single j 1) i| ≤ q - error) :
    AveragedStepPairwiseContracts (divisionCycleWeightedTargetAt anchor p batch effective) U q (1 + K)⁻¹ := by
  apply divisionCycle_averagedStepPairwiseContracts_of_native_jacobian hU hp hperiod hgate hK hq
  intro w hw
  dsimp only
  intro i
  have he := divisionCycleNativeJacobian_window_error anchor length hp hperiod effective heff htotal w
    (hgate w hw) (hB w hw) (hL w hw)
  obtain ⟨hdiag, hrow⟩ := signed_row_le_of_opNorm_sub_le _ _ he i
  obtain ⟨hdiagonal, hsum⟩ := hrows w hw i
  have hleft := neg_abs_le (divisionCycleNativeJacobian anchor p batch effective w (Pi.single i 1) i -
    divisionCycleWindowJacobian anchor p length batch effective w (Pi.single i 1) i)
  exact ⟨by linarith only [hdiag, hdiagonal, hleft], by linarith only [hrow, hsum]⟩

end Transformer.Rotate90.CapriMicro
