module

public import Transformer.Rotate90.CapriMicro.DivisionDecayWindowMixture
public import Transformer.Rotate90.CapriMicro.DivisionTrainingMeanDescent
public import Transformer.Rotate90.CapriMicro.DivisionInwardDirection

/-!
# The exact training gradient as a native tangent

Source: `review/flat_spectrum.md`, *Realizing one epoch's training gradient*.
One window for each of the ten batches removes the inherited first
moment by the same share. The sum is exactly the unweighted gradient
on the seed's fixed training split.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Finset Set Grokking.AdamW
open scoped Topology

/-- The gradient evaluated with zero RMS epsilon on the fixed training half. -/
noncomputable def divisionTrainingMeanGradient (table : Vector (Fin 9312) 9312)
    (w : Weights 8 16 4) : Weights 8 16 4 :=
  fun i => divisionTrainingRowMean table (fun slot => divisionBatchGradient 0 w [slot] i)

/-- With the native positive rate shares, the ten first moments of
one epoch average to the training gradient plus the inherited moment. -/
theorem divisionEpochRateShare_phaseMean_eq_training {seed : UInt32}
    {referenceRate : ℕ → ℝ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p cut : ℕ} {batch : ℕ → List (Fin 9312)}
    (hbatch : ∀ t, cut ≤ t → (divisionContinuationSample (reference t) t).2 = batch t)
    (epoch : ℕ) (hstart : cut ≤ 10 * epoch) (hepoch : 0 < epoch) (w : Weights 8 16 4) :
    let M := divisionZeroEpsilonPhaseMoment w p batch
    (∑ j ∈ range 10, divisionEpochRateShare j • M (10 * epoch + j)) =
      (97 / 193 : ℝ) • divisionTrainingMeanGradient (reference 0).table w +
        (96 / 193 : ℝ) • M (10 * epoch - 1) := by
  dsimp only
  funext i
  let u := 10 * epoch
  let f (slot : Fin 9312) := divisionBatchGradient 0 w [slot] i
  let g (t : ℕ) := divisionBatchMean f (batch t)
  let m := periodicMoment (9 / 10) p g
  have hmoment (t : ℕ) : divisionZeroEpsilonPhaseMoment w p batch t i = m (t + 1) := by
    unfold divisionZeroEpsilonPhaseMoment m
    congr 1
    funext s
    exact divisionBatchGradient_eq_batchMean 0 w (batch s) i
  have hin : u - 1 + 1 = u := by dsimp only [u]; omega
  have hmean : (∑ j ∈ range 10, (divisionEpochSampleCount j : ℝ) * g (u + j)) / 4656 =
      divisionTrainingRowMean (reference 0).table f := by
    have heq (j : ℕ) : g (u + j) = divisionBatchMean f
        (divisionContinuationSample (reference (u + j)) (u + j)).2 :=
      congrArg (divisionBatchMean f) (hbatch _ (by omega)).symm
    simp only [heq]
    exact divisionContinuation_weightedBatchMean_eq_training href f epoch
  have hbalance := divisionEpochRateShare_moment (fun j => m (u + j)) (fun j => g (u + j))
    (fun j _ => by rw [← Nat.add_assoc]; rfl)
  simp only [hmean, Nat.add_zero] at hbalance
  simp only [Finset.sum_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul, hmoment, Nat.add_assoc]
  rw [show 10 * epoch - 1 + 1 = u from hin]
  exact hbalance

/-- One complete epoch on the exact sampler tail suffices to realize
the whole training gradient as a right tangent of reached lines.
All ten windows subtract the same incoming periodic moment. -/
theorem hasDivisionReachedLineTangent_trainingMean {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    {cut : ℕ} (hbatch : ∀ t, cut ≤ t → (divisionContinuationSample (reference t) t).2 = batch t)
    (epoch : ℕ) (hstart : cut ≤ 10 * epoch) (hepoch : 0 < epoch)
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    (hreg : ∀ slot : Fin 9312, let (x, y) := Reference.operands slot
      ZeroEpsilonRegular w x y ∧ ZeroEpsilonRowNonzeroGates w x y) :
    HasDivisionReachedLineTangent (closure (divisionReachedWeights seed prefixRate anchor)) w
      (divisionTrainingMeanGradient (reference 0).table w) := by
  obtain ⟨a, ha, n, hshare⟩ := exists_divisionDecayPhaseShare_eq
    (share := 96 / 193) (by norm_num) (by norm_num)
  let u := 10 * epoch
  let gain (j : ℕ) := (193 / 97 : ℝ) * (1 / 100000000) * divisionEpochRateShare j
  let windows : List (ℕ × ℕ × ℝ) := List.ofFn (fun j : Fin 10 => (u - 1, u + j.val, gain j))
  have hgain (t : ℕ × ℕ × ℝ) (ht : t ∈ windows) : 0 ≤ t.2.2 := by
    obtain ⟨j, rfl⟩ := List.mem_ofFn.mp ht
    exact mul_nonneg (by norm_num) (divisionEpochRateShare_pos j.isLt).le
  have h := hasDivisionReachedLineTangent_decay_mixture href hp hperiod
    (eventually_atTop.mpr ⟨cut, hbatch⟩) hline hreg ha n windows hgain
  let M := divisionZeroEpsilonPhaseMoment w p batch
  convert h using 1
  funext i
  have hcoord := congrArg (fun x : Weights 8 16 4 => x i)
    (divisionEpochRateShare_phaseMean_eq_training (p := p) href hbatch epoch hstart hepoch w)
  simp only [Finset.sum_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul] at hcoord
  simp only [windows, List.map_ofFn, List.sum_ofFn, Function.comp_apply, Finset.sum_apply,
    Pi.smul_apply, smul_eq_mul, divisionDecayWindowDirection, hshare]
  rw [Fin.sum_univ_eq_sum_range (fun j => gain j * ((M (u + j) i - (96 / 193 : ℝ) * M (u - 1) i) /
    (1 / 100000000))) 10]
  symm
  calc
    _ = ∑ j ∈ range 10, (193 / 97 : ℝ) *
        (divisionEpochRateShare j * M (u + j) i -
          divisionEpochRateShare j * ((96 / 193 : ℝ) * M (u - 1) i)) := sum_congr rfl fun j _ => by
      dsimp only [gain]
      ring
    _ = _ := by
      rw [← mul_sum, sum_sub_distrib, ← sum_mul, divisionEpochRateShare_sum, one_mul]
      change (193 / 97 : ℝ) * ((∑ j ∈ range 10, divisionEpochRateShare j * M (u + j) i) -
        (96 / 193 : ℝ) * M (u - 1) i) = _
      rw [show (∑ j ∈ range 10, divisionEpochRateShare j * M (u + j) i) =
        (97 / 193 : ℝ) * divisionTrainingMeanGradient (reference 0).table w i +
          (96 / 193 : ℝ) * M (u - 1) i from hcoord]
      ring

example : ∃ a ∈ Ioo (0 : ℝ) 1, ∃ n : ℕ, divisionDecayPhaseShare a n = 96 / 193 :=
  exists_divisionDecayPhaseShare_eq (by norm_num) (by norm_num)

/-- If the whole training gradient points into both exact spectral
budgets and the open held-out region, one exact native continuation
converges inside their intersection. A single epoch of tangent
windows suffices, without choosing a sampler-wide phase mixture. -/
theorem division_adamW_limit_of_trainingGradient_exact_inward {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    (hreg : ∀ slot : Fin 9312, let (x, y) := Reference.operands slot
      ZeroEpsilonRegular w x y ∧ ZeroEpsilonRowNonzeroGates w x y)
    (χ : MulChar (ZMod 97) ℂ) {S : Set (Weights 8 16 4)} (hS : IsOpen S) :
    let observed := divisionObserved (reference 0).table
    let direction := divisionTrainingMeanGradient (reference 0).table w
    HasDivisionInwardSpectralBudgets χ observed w direction →
    (∀ {curve : ℝ → Weights 8 16 4}, curve 0 = w →
      (∀ i, HasDerivWithinAt (fun t => curve t i) (direction i) (Ioi 0) 0) →
      ∀ᶠ t in 𝓝[>] (0 : ℝ), curve t ∈ S) →
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (limit : Weights 8 16 4),
      (∀ t < anchor, rate t = prefixRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 limit) ∧
      limit ∈ divisionStrictSpectralBounds (divisionObserved (state 0).table) χ ∧ limit ∈ S := by
  dsimp only
  intro hspec henter
  obtain ⟨cut, p, σ, batch, hp, _, hperiod, hbatch⟩ := divisionContinuation_batch_cycle_factored href
  have hpos : 0 < 10 * (orderOf σ * p) := Nat.mul_pos (by decide) (Nat.mul_pos (orderOf_pos σ) hp)
  have htangent :=
    hasDivisionReachedLineTangent_trainingMean href hpos hperiod hbatch (cut + 1) (by omega) (by omega) hline hreg
  exact HasDivisionReachedLineTangent.limit_exact_inward href htangent χ hS hspec henter

/-- The full training gradient can be tested against the two exact unit
budgets and the signed phase and principal-character supports at once.
The affine certificate at the same native limit gives a uniform margin,
including on zero-numerator comparisons. -/
theorem division_adamW_limit_of_trainingGradient_affine_inward {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    (hreg : ∀ slot : Fin 9312, let (x, y) := Reference.operands slot
      ZeroEpsilonRegular w x y ∧ ZeroEpsilonRowNonzeroGates w x y)
    (χ : MulChar (ZMod 97) ℂ) :
    let observed := divisionObserved (reference 0).table
    let direction := divisionTrainingMeanGradient (reference 0).table w
    HasDivisionInwardSpectralBudgets χ observed w direction →
    HasDivisionInwardAffineSupports χ observed w direction →
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (limit : Weights 8 16 4),
      (∀ t < anchor, rate t = prefixRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 limit) ∧
      let observed := divisionObserved (state 0).table
      limit ∈ divisionStrictSpectralBounds observed χ ∧ HasDivisionAffineRecovery χ observed limit ∧
      ∃ margin > 0, HasDivisionHeldoutMarginOn observed limit margin := by
  dsimp only
  intro hspec haffine
  let observed := divisionObserved (reference 0).table
  obtain ⟨rate, state, limit, hkeep, hpos, hzero, hrun, hlim, hspec', hrec⟩ :=
    division_adamW_limit_of_trainingGradient_exact_inward href hline hreg χ
      (isOpen_divisionAffineRecovery χ observed) hspec (by
        intro curve h₀ hder
        exact eventually_divisionAffineRecovery_of_inward χ observed hder (by simpa only [h₀] using haffine))
  have htable := (divisionContinuation_sampler_independent hrun href 0).2.1
  have hrec' : HasDivisionAffineRecovery χ (divisionObserved (state 0).table) limit := htable.symm ▸ hrec
  exact ⟨rate, state, limit, hkeep, hpos, hzero, hrun, hlim, hspec', hrec',
    division_heldoutMargin_of_affine_recovery χ _ limit hrec'⟩

end Transformer.Rotate90.CapriMicro
