module

public import Transformer.Rotate90.CapriMicro.DivisionSeedNormalRecovery
public import Transformer.Rotate90.CapriMicro.DivisionSupportedSpectralInward
public import Transformer.Rotate90.CapriMicro.DivisionWeightedCompletion
public import Transformer.Rotate90.CapriMicro.DivisionAffineContinuation

/-!
# A fixed nuclear completion witness on each exact split

Source: `review/flat_spectrum.md`, *Fixed supported witnesses at controlled exits*.
Restore the target phases of the nonzero block certificate and pad it
with a zero numerator row. The result is a supported contraction in the
actual phase-table coordinates for either original split.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Finset Matrix Grokking.FlatSpectrum Grokking.FlatSpectrum.Training
open Grokking.FlatSpectrum.Training.Scope
open scoped Topology

/-- A single fixed witness for either seeded split pairs with the ideal
phase table at its nuclear norm. Its observed-noise bound holds for
every phase table and retains only the error on that seed's split. -/
theorem divisionSeed_exists_completionWitness {seed : UInt32} (hseed : seed = 11 ∨ seed = 17)
    {table : Vector (Fin 9312) 9312} (htable : Reference.splitOrder seed = some table)
    (χ : MulChar (ZMod 97) ℂ) :
    let Ω := divisionObserved table
    let K := divisionTargetFeature χ
    ∃ Z ∈ nuclearCompletionDualSet (↑Ω : Set (Token × Fin 96)),
      pairing Z K = 96 ∧
      frobeniusSq Z = 96 / 33 ∧
      ∀ (X : Matrix Token (Fin 96) ℂ) {ρ : ℝ}, 0 ≤ ρ →
        observedSquaredError Ω K X ≤ ρ ^ 2 → |pairing Z X - 96| ≤ √(96 / 33 : ℝ) * ρ := by
  let Ω := divisionObserved table
  let K := divisionTargetFeature χ
  obtain ⟨Y, hsupp, hrow, hcol, hcontract, hY⟩ := divisionSeed_nonzeroBlock_strict_certificate hseed htable
  let Z : Matrix Token (Fin 96) ℂ :=
    of fun a => Fin.cases (fun _ => 0) (fun i b => K i.succ b * Y i b) a
  have hpair (X : Matrix Token (Fin 96) ℂ) :
      pairing Z X = pairing Y (divisionPhaseNormalizedNonzeroBlock χ X) := by
    simp only [pairing, trace_conjTranspose_mul, Z, divisionPhaseNormalizedNonzeroBlock, of_apply]
    congr 1
    rw [Fin.sum_univ_succ]
    simp only [Fin.cases_zero, Fin.cases_succ, star_zero, zero_mul, sum_const_zero, zero_add,
      star_mul', mul_assoc]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => mul_left_comm _ _ _
  have hsupport (a : Token) (b : Fin 96) (h : (a, b) ∉ (↑Ω : Set (Token × Fin 96))) : Z a b = 0 := by
    revert h
    refine Fin.cases (fun _ => rfl) (fun i hi => ?_) a
    simp only [Z, of_apply, Fin.cases_succ, hsupp i b hi, mul_zero]
  have hZ : Z ∈ nuclearCompletionDualSet (↑Ω : Set (Token × Fin 96)) := by
    refine ⟨isContraction_of_re_trace_le ?_, hsupport⟩
    intro X
    change pairing Z X ≤ nuclearNorm X
    let F := divisionPhaseNormalizedNonzeroBlock χ X
    have h := pairing_add_normal_le_nuclearNorm hrow hcol (r := 4 / 7)
      (by norm_num) (by norm_num) (by convert hcontract using 2; norm_num) F
    rw [hpair]
    exact (le_add_of_nonneg_right (mul_nonneg (by norm_num)
      (nuclearNorm_nonneg _))).trans (h.trans (nuclearNorm_divisionPhaseNormalizedNonzeroBlock_le χ X))
  have hphase : divisionPhaseNormalizedNonzeroBlock χ K = onesMatrix (Fin 96) := by
    ext a b
    simp only [divisionPhaseNormalizedNonzeroBlock, onesMatrix, of_apply, K]
    rw [Complex.star_def, Complex.conj_mul', divisionTargetFeature_norm χ (Fin.succ_ne_zero a)]
    norm_num
  have hcal : pairing Z K = 96 := by
    rw [hpair, hphase]
    simp only [pairing, trace_conjTranspose_mul, onesMatrix, of_apply, mul_one, Complex.star_def,
      ← map_sum, hrow, map_one, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
    norm_num
  have hnorm : frobeniusSq Z = 96 / 33 := by
    rw [frobeniusSq, Fin.sum_univ_succ]
    simp only [Z, of_apply, Fin.cases_zero, Fin.cases_succ, norm_mul, norm_zero, zero_pow two_ne_zero,
      sum_const_zero, zero_add, K, divisionTargetFeature_norm χ (Fin.succ_ne_zero _), one_mul]
    exact hY
  refine ⟨Z, hZ, hcal, hnorm, ?_⟩
  intro X ρ hρ hfit
  let E := Training.mask (Ω : Set (Token × Fin 96)) (X - K)
  have hE : frobeniusSq E ≤ ρ ^ 2 := by
    change frobeniusSq (Training.mask (Ω : Set (Token × Fin 96)) (X - K)) ≤ _
    rw [frobeniusSq_division_observed_mask]
    exact hfit
  have hpairE : pairing Z (X - K) = pairing Z E := by
    apply pairing_eq_of_supported hsupport
    intro cell hc
    simp only [E, Training.mask, of_apply, ite_eq_left hc]
  have hdiff : pairing Z X - 96 = pairing Z E := by
    have h : pairing Z (X - K) + pairing Z K = pairing Z X := by
      rw [← pairing_add_right, sub_add_cancel]
    rw [hpairE, hcal] at h
    linarith only [h]
  rw [hdiff]
  apply abs_pairing_le (by positivity)
  rw [hnorm, mul_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 96 / 33)]
  exact mul_le_mul_of_nonneg_left hE (by norm_num)

/-- A lower bound on the minimum completion cost on either exact split
uses only the observed error radius and the fixed calibrated witness. -/
theorem divisionSeed_completionCost_ge {seed : UInt32} (hseed : seed = 11 ∨ seed = 17)
    {table : Vector (Fin 9312) 9312} (htable : Reference.splitOrder seed = some table)
    (χ : MulChar (ZMod 97) ℂ) (X : Matrix Token (Fin 96) ℂ) {ρ : ℝ} (hρ : 0 ≤ ρ)
    (hfit : observedSquaredError (divisionObserved table) (divisionTargetFeature χ) X ≤ ρ ^ 2) :
    96 - √(96 / 33 : ℝ) * ρ ≤ nuclearCompletionCost (↑(divisionObserved table)) X := by
  obtain ⟨Z, hZ, _, _, hnoise⟩ := divisionSeed_exists_completionWitness hseed htable χ
  have hlower := (abs_le.mp (hnoise X hρ hfit)).1
  have hcost := pairing_le_nuclearCompletionCost (↑(divisionObserved table)) hZ X
  linarith only [hlower, hcost]

/-- For both seeds the fixed witness is tight at the ideal phase table. -/
theorem divisionSeed_completionCost_target_eq {seed : UInt32} (hseed : seed = 11 ∨ seed = 17)
    {table : Vector (Fin 9312) 9312} (htable : Reference.splitOrder seed = some table)
    (χ : MulChar (ZMod 97) ℂ) :
    nuclearCompletionCost (↑(divisionObserved table)) (divisionTargetFeature χ) = 96 := by
  let K := divisionTargetFeature χ
  let Ω : Set (Token × Fin 96) := ↑(divisionObserved table)
  obtain ⟨Z, hZ, hK, _, _⟩ := divisionSeed_exists_completionWitness hseed htable χ
  have hl : 96 ≤ nuclearCompletionCost Ω K := hK ▸ pairing_le_nuclearCompletionCost Ω hZ K
  have hu := nuclearCompletionCost_le Ω K K (fun _ _ => rfl)
  change nuclearCompletionCost Ω K = 96
  exact le_antisymm (hu.trans (nuclearNorm_divisionTargetFeature χ).le) hl

/-- The observed fit and a bound on the full nuclear norm give both
strict spectral budgets at one weight, using the seed's supported witness. -/
theorem divisionStrictSpectralBounds_of_seed_completionWitness {seed : UInt32} (hseed : seed = 11 ∨ seed = 17)
    {table : Vector (Fin 9312) 9312} (htable : Reference.splitOrder seed = some table)
    (χ : MulChar (ZMod 97) ℂ) (w : Weights 8 16 4) {ρ : ℝ} (hρ : 0 ≤ ρ) (hρ' : ρ < 1)
    (hfit : observedSquaredError (divisionObserved table) (divisionTargetFeature χ) (divisionFeature χ w) ≤ ρ ^ 2)
    (hnorm : nuclearNorm (divisionFeature χ w) + √(96 / 33 : ℝ) * ρ < 97) :
    w ∈ divisionStrictSpectralBounds (divisionObserved table) χ := by
  have hcost := divisionSeed_completionCost_ge hseed htable χ (divisionFeature χ w) hρ hfit
  refine (divisionStrictSpectralBounds_iff_exact χ (divisionObserved table) w).mpr ⟨?_, ?_⟩
  · exact hfit.trans_lt ((pow_lt_pow_left₀ hρ' hρ two_ne_zero).trans_eq (one_pow _))
  · change nuclearNorm (divisionFeature χ w) - nuclearCompletionCost (↑(divisionObserved table))
      (divisionFeature χ w) < 1
    linarith only [hcost, hnorm]

/-- At the ideal full nuclear norm cap, observed squared error below
`11/32` suffices for the two strict spectral budgets on either split. -/
theorem divisionStrictSpectralBounds_of_seed_ideal_norm_cap {seed : UInt32} (hseed : seed = 11 ∨ seed = 17)
    {table : Vector (Fin 9312) 9312} (htable : Reference.splitOrder seed = some table)
    (χ : MulChar (ZMod 97) ℂ) (w : Weights 8 16 4)
    (hfit : observedSquaredError (divisionObserved table) (divisionTargetFeature χ) (divisionFeature χ w) < 11 / 32)
    (hnorm : nuclearNorm (divisionFeature χ w) ≤ 96) :
    w ∈ divisionStrictSpectralBounds (divisionObserved table) χ := by
  let error := observedSquaredError (divisionObserved table) (divisionTargetFeature χ) (divisionFeature χ w)
  change error < (11 / 32 : ℝ) at hfit
  have he : 0 ≤ error := sum_nonneg fun _ _ => sq_nonneg _
  have hρ : √error < 1 := (Real.sqrt_lt' zero_lt_one).2 (by linarith only [hfit])
  have hbound : √(96 / 33 : ℝ) * √error < 1 := by
    rw [← Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 96 / 33), Real.sqrt_lt' zero_lt_one]
    linarith only [hfit]
  exact divisionStrictSpectralBounds_of_seed_completionWitness hseed htable χ w (Real.sqrt_nonneg _) hρ
    (Real.sq_sqrt he).ge (by linarith only [hnorm, hbound])

/-- At a candidate exit weight, a strict norm cap makes the spectral
conditions hold for every tangent. The fixed witness uses the original
seed's split, as retained by the anchor state. -/
theorem division_inwardSpectralBudgets_of_seed_norm_cap {seed : UInt32} (hseed : seed = 11 ∨ seed = 17)
    {rates : ℕ → ℝ} {n : ℕ} {s : DivisionAdamWState}
    (hs : divisionAdamWContinuation rates n seed = some s)
    (χ : MulChar (ZMod 97) ℂ) (w u : Weights 8 16 4) {ρ : ℝ} (hρ : 0 ≤ ρ) (hρ' : ρ < 1)
    (hfit : observedSquaredError (divisionObserved s.table) (divisionTargetFeature χ) (divisionFeature χ w) ≤ ρ ^ 2)
    (hnorm : nuclearNorm (divisionFeature χ w) + √(96 / 33 : ℝ) * ρ < 97) :
    HasDivisionInwardSpectralBudgets χ (divisionObserved s.table) w u :=
  hasDivisionInwardSpectralBudgets_of_strict χ (divisionObserved s.table)
    (divisionStrictSpectralBounds_of_seed_completionWitness hseed (divisionAdamWContinuation_split hs)
      χ w hρ hρ' hfit hnorm) u

/-- A reached checkpoint with the seeded norm cap and signed recovery
admits a positive native continuation retaining both budgets, the
affine certificate and the positive held-out margin. -/
theorem division_adamW_limit_of_reached_seed_norm_cap {seed : UInt32} (hseed : seed = 11 ∨ seed = 17)
    {rates : ℕ → ℝ} {n : ℕ} {s : DivisionAdamWState}
    (hs : divisionAdamWContinuation rates n seed = some s) (hr : ∀ t < n, 0 < rates t)
    (χ : MulChar (ZMod 97) ℂ) {ρ : ℝ} (hρ : 0 ≤ ρ) (hρ' : ρ < 1)
    (hfit : observedSquaredError (divisionObserved s.table) (divisionTargetFeature χ)
      (divisionFeature χ s.weights) ≤ ρ ^ 2)
    (hnorm : nuclearNorm (divisionFeature χ s.weights) + √(96 / 33 : ℝ) * ρ < 97)
    (hrec : HasDivisionAffineRecovery χ (divisionObserved s.table) s.weights) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t < n, rate t = rates t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      let observed := divisionObserved (state 0).table
      w ∈ divisionStrictSpectralBounds observed χ ∧ HasDivisionAffineRecovery χ observed w ∧
      ∃ margin > 0, HasDivisionHeldoutMarginOn observed w margin :=
  division_adamW_limit_of_reached_affine hs hr χ
    (divisionStrictSpectralBounds_of_seed_completionWitness hseed (divisionAdamWContinuation_split hs)
      χ s.weights hρ hρ' hfit hnorm) hrec

example {table : Vector (Fin 9312) 9312} (htable : Reference.splitOrder 17 = some table)
    (χ : MulChar (ZMod 97) ℂ) :=
  divisionSeed_completionCost_ge (Or.inr rfl) htable χ (divisionTargetFeature χ) le_rfl (by
    simp only [observedSquaredError, sub_self, norm_zero, zero_pow two_ne_zero, sum_const_zero, le_rfl])

example {table : Vector (Fin 9312) 9312} (htable : Reference.splitOrder 11 = some table)
    (χ : MulChar (ZMod 97) ℂ) :=
  divisionSeed_completionCost_target_eq (Or.inl rfl) htable χ

end Transformer.Rotate90.CapriMicro
