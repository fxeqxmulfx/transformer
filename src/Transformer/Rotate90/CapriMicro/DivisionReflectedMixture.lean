module

public import Transformer.Rotate90.CapriMicro.DivisionReflectedExactRecovery
public import Mathlib.Algebra.Order.Floor.Semiring

/-!
# Reflected phase mixtures with real coefficients

Source: `review/flat_spectrum.md`, *Rounding a reflected phase mixture*.
Nonnegative real coefficients can be approximated by multiplicities.
The error bound also includes the last scale-restoring phase.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Finset Set
open scoped Topology

/-- A weighted sum of first moments at selected native phases. -/
noncomputable def divisionReflectedPhaseMixture {k : ℕ} (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (phase : Fin k → ℕ) (a : Fin k → ℝ) : Weights 8 16 4 :=
  ∑ j, a j • divisionZeroEpsilonPhaseMoment w p batch (phase j)

/-- A list sum is the mixture whose coefficient at each occurrence is one. -/
theorem divisionReflectedPhaseMixture_list (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (phases : List ℕ) :
    divisionReflectedPhaseMixture w p batch phases.get (fun _ => 1) =
      divisionReflectedMomentSum w p batch phases := by
  funext i
  simp only [divisionReflectedPhaseMixture, one_smul]
  rw [Finset.sum_apply, ← List.sum_ofFn]
  change (List.ofFn ((fun r => divisionZeroEpsilonPhaseMoment w p batch r i) ∘ phases.get)).sum = _
  rw [← List.map_ofFn, List.ofFn_get]
  rfl

/-- Round each phase multiplicity down in the chosen positive units. -/
noncomputable def divisionReflectedRoundedPhases {k : ℕ} (phase : Fin k → ℕ)
    (a : Fin k → ℝ) (units : ℝ) : List ℕ :=
  (List.ofFn fun j => List.replicate ⌊units * a j⌋₊ (phase j)).flatten

private theorem abs_reflectedCoefficient_rounding (a units : ℝ) (ha : 0 ≤ a) (hunits : 0 < units) :
    |(⌊units * a⌋₊ : ℝ) / units - a| ≤ 1 / units := by
  have hdown := Nat.floor_le (mul_nonneg hunits.le ha)
  have hup := Nat.lt_floor_add_one (units * a)
  have hle : (⌊units * a⌋₊ : ℝ) / units ≤ a := (div_le_iff₀ hunits).mpr (by
    simpa only [mul_comm] using hdown)
  rw [abs_of_nonpos (sub_nonpos.mpr hle)]
  apply (le_div_iff₀ hunits).mpr
  rw [neg_sub, sub_mul, div_mul_cancel₀ _ hunits.ne']
  linarith only [hup]

private theorem divisionReflectedRoundedDirection_eq {k : ℕ} (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (phase : Fin k → ℕ) (a : Fin k → ℝ) (final : ℕ)
    {units : ℝ} (hunits : 0 < units) :
    ((1 / 100000000 : ℝ) / (2 * units)) •
        divisionReflectedWindowDirection w p batch (divisionReflectedRoundedPhases phase a units) final =
      (∑ j, ((⌊units * a j⌋₊ : ℝ) / units) • divisionZeroEpsilonPhaseMoment w p batch (phase j)) +
        (1 / (2 * units)) • divisionZeroEpsilonPhaseMoment w p batch final := by
  funext i
  rw [Pi.add_apply, Finset.sum_apply]
  simp only [divisionReflectedWindowDirection, divisionReflectedRoundedPhases, List.map_flatten,
    List.map_ofFn, List.sum_flatten, List.sum_ofFn, Function.comp_apply, List.map_replicate,
    List.sum_replicate, nsmul_eq_mul, Pi.smul_apply, smul_eq_mul]
  have hsum : (∑ j, (↑⌊units * a j⌋₊ / units) * divisionZeroEpsilonPhaseMoment w p batch (phase j) i) =
      (∑ j, ↑⌊units * a j⌋₊ * divisionZeroEpsilonPhaseMoment w p batch (phase j) i) / units := by
    rw [sum_div]
    exact sum_congr rfl fun _ _ => div_mul_eq_mul_div _ _ _
  rw [hsum]
  field_simp [hunits.ne']

/-- Rounding loses at most one copy of each phase. After scale
restoration, the final moment costs half a copy in the same units. -/
theorem divisionReflectedRoundedDirection_error_le {k : ℕ} (w : Weights 8 16 4) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (phase : Fin k → ℕ) (a : Fin k → ℝ) (ha : ∀ j, 0 ≤ a j)
    (final : ℕ) {units : ℝ} (hunits : 0 < units) :
    ‖((1 / 100000000 : ℝ) / (2 * units)) •
        divisionReflectedWindowDirection w p batch (divisionReflectedRoundedPhases phase a units) final -
      divisionReflectedPhaseMixture w p batch phase a‖ ≤
      ((∑ j, ‖divisionZeroEpsilonPhaseMoment w p batch (phase j)‖) +
        ‖divisionZeroEpsilonPhaseMoment w p batch final‖ / 2) / units := by
  let M := divisionZeroEpsilonPhaseMoment w p batch
  let error (j : Fin k) := (⌊units * a j⌋₊ : ℝ) / units - a j
  rw [divisionReflectedRoundedDirection_eq w p batch phase a final hunits,
    divisionReflectedPhaseMixture, add_sub_right_comm, ← sum_sub_distrib]
  simp_rw [← sub_smul]
  change ‖(∑ j, error j • M (phase j)) + (1 / (2 * units)) • M final‖ ≤
    ((∑ j, ‖M (phase j)‖) + ‖M final‖ / 2) / units
  have hsum : ‖∑ j, error j • M (phase j)‖ ≤ ∑ j, (1 / units) * ‖M (phase j)‖ :=
    (norm_sum_le _ _).trans (sum_le_sum fun j _ => by
      rw [norm_smul, Real.norm_eq_abs]
      exact mul_le_mul_of_nonneg_right (abs_reflectedCoefficient_rounding (a j) units (ha j) hunits)
        (norm_nonneg _))
  calc
    _ ≤ ‖∑ j, error j • M (phase j)‖ + ‖(1 / (2 * units)) • M final‖ := norm_add_le _ _
    _ ≤ (∑ j, (1 / units) * ‖M (phase j)‖) + (1 / (2 * units)) * ‖M final‖ := by
      rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (by positivity)]
      exact add_le_add hsum le_rfl
    _ = _ := by rw [← mul_sum]; ring

/-- A nonnegative real mixture inside an open set of inward directions
gives an exact continuation limit. The multiplicities are finite even
when the coefficients are irrational. -/
theorem division_adamW_limit_of_reflected_mixture_exact_inward {seed : UInt32}
    {prefixRate referenceRate : ℕ → ℝ} {anchor : ℕ} {reference : ℕ → DivisionAdamWState}
    (href : ∀ t, divisionAdamWContinuation referenceRate t seed = some (reference t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (reference t) t).2) =ᶠ[atTop] batch)
    {w : Weights 8 16 4} (hline : ∀ c : ℝ, c • w ∈ closure (divisionReachedWeights seed prefixRate anchor))
    {k : ℕ} (phase : Fin k → ℕ) (a : Fin k → ℝ) (ha : ∀ j, 0 ≤ a j) (final : ℕ)
    (hreg : ∀ slot : Fin 9312, let (x, y) := Reference.operands slot
      ZeroEpsilonRegular w x y ∧ ZeroEpsilonRowNonzeroGates w x y)
    (χ : MulChar (ZMod 97) ℂ) {U S : Set (Weights 8 16 4)} (hU : IsOpen U) (hS : IsOpen S)
    (hmixture : divisionReflectedPhaseMixture w p batch phase a ∈ U)
    (hspec : ∀ u ∈ U, HasDivisionInwardSpectralBudgets χ (divisionObserved (reference 0).table) w u)
    (henter : ∀ u ∈ U, ∀ {curve : ℝ → Weights 8 16 4}, curve 0 = w →
      (∀ i, HasDerivWithinAt (fun t => curve t i) (u i) (Ioi 0) 0) →
      ∀ᶠ t in 𝓝[>] (0 : ℝ), curve t ∈ S) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (limit : Weights 8 16 4),
      (∀ t < anchor, rate t = prefixRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 limit) ∧
      limit ∈ divisionStrictSpectralBounds (divisionObserved (state 0).table) χ ∧ limit ∈ S := by
  obtain ⟨radius, hr, hball⟩ := Metric.mem_nhds_iff.mp (hU.mem_nhds hmixture)
  let M := divisionZeroEpsilonPhaseMoment w p batch
  let cost := (∑ j, ‖M (phase j)‖) + ‖M final‖ / 2
  let units := cost / radius + 1
  have hcost : 0 ≤ cost :=
    add_nonneg (sum_nonneg fun _ _ => norm_nonneg _) (div_nonneg (norm_nonneg _) (by norm_num))
  have hunits : 0 < units := add_pos_of_nonneg_of_pos (div_nonneg hcost hr.le) one_pos
  have hsmall : cost / units < radius := by
    apply (div_lt_iff₀ hunits).mpr
    change cost < radius * (cost / radius + 1)
    rw [mul_add, mul_one, mul_comm radius (cost / radius), div_mul_cancel₀ _ hr.ne']
    exact lt_add_of_pos_right _ hr
  let scale := (1 / 100000000 : ℝ) / (2 * units)
  let phases := divisionReflectedRoundedPhases phase a units
  have hmem : scale • divisionReflectedWindowDirection w p batch phases final ∈ U := by
    apply hball
    rw [Metric.mem_ball, dist_eq_norm]
    exact (divisionReflectedRoundedDirection_error_le w p batch phase a ha final hunits).trans_lt hsmall
  exact division_adamW_limit_of_reflected_exact_inward href hp hperiod hbatch hline
    phases final hreg scale (by dsimp [scale]; positivity) χ hS (hspec _ hmem) (henter _ hmem)

example (phase : Fin 2 → ℕ) :
    divisionReflectedRoundedPhases phase ![(1 : ℝ) / 3, 2 / 3] 6 =
      [phase 0, phase 0, phase 1, phase 1, phase 1, phase 1] := by
  norm_num [divisionReflectedRoundedPhases, List.ofFn_succ]

end Transformer.Rotate90.CapriMicro
