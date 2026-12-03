module

public import Transformer.Rotate90.CapriMicro.DivisionNativeProjectedWindow
public import Transformer.Rotate90.CapriMicro.DivisionReflectedMixture

/-!
# Bounding a reflected mixture from recent native batches

Source: `review/flat_spectrum.md`, *Bounding a reflected mixture from recent
native batches*. At fixed weights, the coordinate bounds on singleton
gradients control the inherited periodic first moment. A strict inward
test can therefore use only the selected windows of actual scheduled batches.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Filter Set Grokking.AdamW
open scoped Topology

/-- A finite first moment of zero-RMS-epsilon gradients evaluated at the
same weights on a window of the actual sampler. -/
noncomputable def divisionNativeWindowMoment (state : ℕ → DivisionAdamWState)
    (w : Weights 8 16 4) (start length : ℕ) : Weights 8 16 4 :=
  fun i => divisionNativeProjectedWindow state w (ContinuousLinearMap.proj i) start length

/-- Every coordinate of the first moment inherited by a window costs at
most the singleton bound times the retained memory over that window. -/
theorem norm_divisionZeroEpsilonPhaseMoment_sub_nativeWindow_le {seed : UInt32}
    {referenceRate : ℕ → ℝ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p cutoff : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hper : Function.Periodic batch p)
    (hbatch : ∀ t, cutoff ≤ t → (divisionContinuationSample (reference t) t).2 = batch t)
    (w : Weights 8 16 4) {B : ℝ} (hB₀ : 0 ≤ B)
    (hB : ∀ i (r : Fin CapriMini.fullTraining.rows),
      |divisionBatchGradient 0 w [(reference 0).table.get (r.castLE (by decide))] i| ≤ B)
    {start length : ℕ} (hstart : cutoff ≤ start) (hlength : 0 < length) :
    ‖divisionZeroEpsilonPhaseMoment w p batch (start + length - 1) -
      divisionNativeWindowMoment reference w start length‖ ≤ (9 / 10 : ℝ) ^ length * B := by
  apply (pi_norm_le_iff_of_nonneg (mul_nonneg (pow_nonneg (by norm_num) _) hB₀)).mpr
  intro i
  let D : Weights 8 16 4 →L[ℝ] ℝ := ContinuousLinearMap.proj i
  let g (t : ℕ) := divisionBatchMean (divisionProjectedRowGradient w D) (batch t)
  have hg : Function.Periodic g p := hper.comp (divisionBatchMean (divisionProjectedRowGradient w D))
  have hinterval (t : ℕ) : g t ∈ Icc (-B) B := by
    have ht : cutoff ≤ t + cutoff * p :=
      (Nat.le_mul_of_pos_right cutoff hp).trans (Nat.le_add_left _ _)
    rw [← hg.nat_mul cutoff t]
    have hrow (r : Fin CapriMini.fullTraining.rows) :
        divisionProjectedRowGradient w D ((reference 0).table.get (r.castLE (by decide))) ∈ Icc (-B) B :=
      abs_le.mp (hB i r)
    have hnative := divisionNativeProjectedBatch_mem_Icc href w D hrow (t + cutoff * p)
    rw [hbatch _ ht] at hnative
    exact hnative
  have hwindow : momentAt (9 / 10) (fun j => g (start + j)) 0 length =
      divisionNativeWindowMoment reference w start length i := by
    change _ = divisionNativeProjectedWindow reference w D start length
    unfold divisionNativeProjectedWindow
    congr 1
    funext j
    exact congrArg (divisionBatchMean (divisionProjectedRowGradient w D)) (hbatch _ (by omega)).symm
  have hphase : divisionZeroEpsilonPhaseMoment w p batch (start + length - 1) i =
      periodicMoment (9 / 10) p g (start + length) := by
    unfold divisionZeroEpsilonPhaseMoment
    rw [show start + length - 1 + 1 = start + length by omega]
    congr 1
    funext t
    exact divisionBatchGradient_eq_batchMean 0 w (batch t) i
  have ⟨hl, hu⟩ :=
    periodicMoment_mem_Icc_of_selected_window hp (by norm_num : 0 ≤ (9 / 10 : ℝ))
      (by norm_num) hg hinterval start length
  rw [← hphase, hwindow] at hl hu
  rw [Real.norm_eq_abs, Pi.sub_apply, abs_le]
  rw [mul_neg] at hl
  constructor <;> linarith only [hl, hu]

/-- For any requested phase, whole-period shifts place a window of any
positive length in the verified tail of the original sampler. -/
theorem norm_divisionZeroEpsilonPhaseMoment_sub_nativeWindow_atPhase_le {seed : UInt32}
    {referenceRate : ℕ → ℝ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p cutoff : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hper : Function.Periodic batch p)
    (hbatch : ∀ t, cutoff ≤ t → (divisionContinuationSample (reference t) t).2 = batch t)
    (w : Weights 8 16 4) {B : ℝ} (hB₀ : 0 ≤ B)
    (hB : ∀ i (r : Fin CapriMini.fullTraining.rows),
      |divisionBatchGradient 0 w [(reference 0).table.get (r.castLE (by decide))] i| ≤ B)
    (phase : ℕ) {length : ℕ} (hlength : 0 < length) :
    ‖divisionZeroEpsilonPhaseMoment w p batch phase -
      divisionNativeWindowMoment reference w (periodicWindowStart p phase length + cutoff * p) length‖ ≤
      (9 / 10 : ℝ) ^ length * B := by
  let start := periodicWindowStart p phase length + cutoff * p
  have hstart : cutoff ≤ start :=
    (Nat.le_mul_of_pos_right cutoff hp).trans (Nat.le_add_left _ _)
  have hend : start + length - 1 + 1 = phase + 1 + (length + cutoff) * p := by
    have hw := periodicWindowStart_add_length hp phase length
    dsimp only [start]
    rw [Nat.add_mul]
    omega
  have hphase : divisionZeroEpsilonPhaseMoment w p batch (start + length - 1) =
      divisionZeroEpsilonPhaseMoment w p batch phase := by
    funext i
    unfold divisionZeroEpsilonPhaseMoment
    rw [hend]
    let g (t : ℕ) := divisionBatchGradient 0 w (batch t) i
    exact (periodicMoment_periodic (9 / 10) p g hp (by norm_num) (by norm_num)
      (hper.comp fun slots => divisionBatchGradient 0 w slots i)).nat_mul (length + cutoff) (phase + 1)
  rw [← hphase]
  exact norm_divisionZeroEpsilonPhaseMoment_sub_nativeWindow_le href hp hper hbatch w hB₀ hB hstart hlength

/-- The errors of several recent windows add with their nonnegative
phase coefficients, allowing different lengths at different phases. -/
theorem norm_divisionReflectedPhaseMixture_sub_nativeWindows_le {seed : UInt32}
    {referenceRate : ℕ → ℝ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p cutoff : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hper : Function.Periodic batch p)
    (hbatch : ∀ t, cutoff ≤ t → (divisionContinuationSample (reference t) t).2 = batch t)
    (w : Weights 8 16 4) {B : ℝ} (hB₀ : 0 ≤ B)
    (hB : ∀ i (r : Fin CapriMini.fullTraining.rows),
      |divisionBatchGradient 0 w [(reference 0).table.get (r.castLE (by decide))] i| ≤ B)
    {k : ℕ} (start length : Fin k → ℕ) (a : Fin k → ℝ) (ha : ∀ j, 0 ≤ a j)
    (hstart : ∀ j, cutoff ≤ start j) (hlength : ∀ j, 0 < length j) :
    ‖divisionReflectedPhaseMixture w p batch (fun j => start j + length j - 1) a -
      ∑ j, a j • divisionNativeWindowMoment reference w (start j) (length j)‖ ≤
      ∑ j, a j * ((9 / 10 : ℝ) ^ length j * B) := by
  rw [divisionReflectedPhaseMixture, ← sum_sub_distrib]
  simp_rw [← smul_sub]
  exact (norm_sum_le _ _).trans (sum_le_sum fun j _ => by
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (ha j)]
    exact mul_le_mul_of_nonneg_left
      (norm_divisionZeroEpsilonPhaseMoment_sub_nativeWindow_le href hp hper hbatch w hB₀ hB
        (hstart j) (hlength j)) (ha j))

/-- An inward test on the entire window error ball suffices for the exact
continuation, with the original moments, clock, and scheduled sampler. -/
theorem division_adamW_limit_of_reflected_native_windows_exact_inward {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p cutoff : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hper : Function.Periodic batch p)
    (hbatch : ∀ t, cutoff ≤ t → (divisionContinuationSample (reference t) t).2 = batch t)
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    {B : ℝ} (hB₀ : 0 ≤ B)
    (hB : ∀ i (r : Fin CapriMini.fullTraining.rows),
      |divisionBatchGradient 0 w [(reference 0).table.get (r.castLE (by decide))] i| ≤ B)
    {k : ℕ} (start length : Fin k → ℕ) (a : Fin k → ℝ) (ha : ∀ j, 0 ≤ a j) (final : ℕ)
    (hstart : ∀ j, cutoff ≤ start j) (hlength : ∀ j, 0 < length j)
    (hreg : ∀ slot : Fin 9312, let (x, y) := Reference.operands slot
      ZeroEpsilonRegular w x y ∧ ZeroEpsilonRowNonzeroGates w x y)
    (χ : MulChar (ZMod 97) ℂ) {U S : Set (Weights 8 16 4)} (hU : IsOpen U) (hS : IsOpen S)
    (hball : Metric.closedBall (∑ j, a j • divisionNativeWindowMoment reference w (start j) (length j))
      (∑ j, a j * ((9 / 10 : ℝ) ^ length j * B)) ⊆ U)
    (hspec : ∀ u ∈ U, HasDivisionInwardSpectralBudgets χ (divisionObserved (reference 0).table) w u)
    (henter : ∀ u ∈ U, ∀ {curve : ℝ → Weights 8 16 4}, curve 0 = w →
      (∀ i, HasDerivWithinAt (fun t => curve t i) (u i) (Ioi 0) 0) →
      ∀ᶠ t in 𝓝[>] (0 : ℝ), curve t ∈ S) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (limit : Weights 8 16 4),
      (∀ t < anchor, rate t = prefixRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 limit) ∧
      limit ∈ divisionStrictSpectralBounds (divisionObserved (state 0).table) χ ∧ limit ∈ S := by
  apply division_adamW_limit_of_reflected_mixture_exact_inward href hp hper
    (eventually_atTop.mpr ⟨cutoff, hbatch⟩) hline (fun j => start j + length j - 1)
    a ha final hreg χ hU hS _ hspec henter
  apply hball
  rw [Metric.mem_closedBall, dist_eq_norm]
  exact norm_divisionReflectedPhaseMixture_sub_nativeWindows_le href hp hper hbatch w hB₀ hB
    start length a ha hstart hlength

example (w : Weights 8 16 4) (phase : ℕ) :
    let reference (t : ℕ) := (divisionAdamWContinuation_total (fun _ => 1) t 17).choose
    ∃ p : ℕ, ∃ batch : ℕ → List (Fin 9312), ∃ B : ℝ,
      0 < p ∧ Function.Periodic batch p ∧ 0 ≤ B ∧
      ‖divisionZeroEpsilonPhaseMoment w p batch phase - divisionNativeWindowMoment reference w
        (periodicWindowStart p phase 64 + (10 * Reference.wordModulus) * p) 64‖ ≤
        (9 / 10 : ℝ) ^ 64 * B := by
  dsimp only
  let reference (t : ℕ) := (divisionAdamWContinuation_total (fun _ => 1) t 17).choose
  have href (t : ℕ) : divisionAdamWContinuation (fun _ => 1) t 17 = some (reference t) :=
    (divisionAdamWContinuation_total (fun _ => 1) t 17).choose_spec
  obtain ⟨p, batch, hp, hper, hbatch⟩ := divisionContinuation_batch_cycle_agrees_by_wordBound href
  let row (ir : Coordinate 8 16 4 × Fin CapriMini.fullTraining.rows) :=
    |divisionBatchGradient 0 w [(reference 0).table.get (ir.2.castLE (by decide))] ir.1|
  obtain ⟨upper, hupper⟩ := (finite_range row).bddAbove
  let B := max 0 upper
  have hB₀ : 0 ≤ B := le_max_left _ _
  have hB (i : Coordinate 8 16 4) (r : Fin CapriMini.fullTraining.rows) : row (i, r) ≤ B :=
    le_max_of_le_right (hupper (mem_range_self (i, r)))
  have hwindow := norm_divisionZeroEpsilonPhaseMoment_sub_nativeWindow_atPhase_le
    (length := 64) href hp hper hbatch w hB₀ hB phase (by decide)
  exact ⟨p, batch, B, hp, hper, hB₀, hwindow⟩

end Transformer.Rotate90.CapriMicro
