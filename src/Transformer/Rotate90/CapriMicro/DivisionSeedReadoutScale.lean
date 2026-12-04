module

public import Transformer.Rotate90.CapriMicro.DivisionSeedReadoutRectangle
public import Transformer.Rotate90.CapriMicro.DivisionExpandedReachability
public import Transformer.Rotate90.CapriNano.Norm

/-!
# Effective RMS epsilon and antipodal readout separation

Source: `review/flat_spectrum.md`, *Readout separation on held-out
rectangles*. The native readout condition can be checked on the two raw
embedding rows of the exact large-rate direction for either seed.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Reference Landscape.Neural
open CapriNorm (rows l2 l2_nonneg l2_eq)

/-- Signed recovery on the scaled weights imposes a bound using only
the two raw embedding rows and their RMS divisors. -/
theorem divisionSeed_rms_product_lt_of_affineLogitRecovery
    {seed : UInt32} (hseed : seed = 11 ∨ seed = 17)
    {table : Vector (Fin 9312) 9312} (hs : splitOrder seed = some table)
    (χ : MulChar (ZMod 97) ℂ) (hχ : Function.Injective χ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (w : Weights 8 16 4) {eps : ℝ} (heps : 0 < eps)
    (hrec : HasDivisionAffineLogitRecovery χ (divisionObserved table) (divisionLogitTable eps w)) :
    let e := CapriMini.Projected.embedding w 1
    let f := CapriMini.Projected.embedding w 96
    CapriNano.rms eps e * CapriNano.rms eps f < (32 / 49) * l2 (fun i => e i - f i) ^ 2 := by
  let c := Real.sqrt (CapriMini.epsilon / eps)
  let v : Weights 8 16 4 := fun j => c * w j
  let e := CapriMini.Projected.embedding w 1
  let f := CapriMini.Projected.embedding w 96
  let mass := CapriNano.rms eps e * CapriNano.rms eps f
  have hn : 0 < CapriMini.epsilon := by norm_num [CapriMini.epsilon]
  have hc : 0 < c := Real.sqrt_pos.mpr (div_pos hn heps)
  have hrows (q : Token) : rows v q = rmsNorm eps (CapriMini.Projected.embedding w q) := by
    change rmsNorm CapriMini.epsilon (fun i => c * CapriMini.Projected.embedding w q i) = _
    rw [rmsNorm_mul hc, show c ^ 2 = CapriMini.epsilon / eps from
      Real.sq_sqrt (div_nonneg hn.le heps.le)]
    congr 1
    field_simp [hn.ne', heps.ne']
  rw [divisionLogitTable_eq_scaled_native heps w, HasDivisionAffineLogitRecovery,
    divisionFeatureOfLogits_native, divisionFeatureOfLogits_native] at hrec
  have h := divisionSeed_opposite_readout_gap hseed hs χ hχ hfive v hrec
  rw [hrows 1, hrows 96] at h
  let dist := l2 (fun i => rmsNorm eps e i - rmsNorm eps f i)
  change 7 < (16 / Real.sqrt 8) * dist at h
  have hsq := (sq_lt_sq₀ (by norm_num : (0 : ℝ) ≤ 7)
    (mul_nonneg (div_nonneg (by norm_num) (Real.sqrt_nonneg _)) (l2_nonneg _))).mpr h
  have hconstant : (16 / Real.sqrt 8) ^ 2 = 32 := by
    rw [div_pow, Real.sq_sqrt (by norm_num)]
    norm_num
  rw [mul_pow, hconstant] at hsq
  have hm : 0 < mass := mul_pos (CapriNano.rms_pos heps _) (CapriNano.rms_pos heps _)
  have hscaled := mul_lt_mul_of_pos_right hsq hm
  have hlip : dist ^ 2 * mass ≤ l2 (fun i => e i - f i) ^ 2 := by
    simpa only [dist, mass, l2_eq, CapriNano.nrm] using CapriNano.sq_nrm_rmsNorm_sub_le heps e f
  change mass < (32 / 49) * l2 (fun i => e i - f i) ^ 2
  linarith only [hlip, show (7 : ℝ) ^ 2 * mass < 32 * (dist ^ 2 * mass) by
    simpa only [mul_assoc] using hscaled]

/-- The readout condition applies on the exact large-rate direction
from the 2,000-update state of each original sampler. -/
theorem divisionSeed_largeRate_rms_product_lt
    {seed : UInt32} (hseed : seed = 11 ∨ seed = 17)
    {s : DivisionAdamWState} (hs : divisionAdamWRun 2000 seed = some s)
    (χ : MulChar (ZMod 97) ℂ) (hχ : Function.Injective χ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    {eps : ℝ} (heps : 0 < eps)
    (hrec : HasDivisionAffineLogitRecovery χ (divisionObserved s.table)
      (divisionLogitTable eps (divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0))) :
    let w := divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0
    let e := CapriMini.Projected.embedding w 1
    let f := CapriMini.Projected.embedding w 96
    CapriNano.rms eps e * CapriNano.rms eps f < (32 / 49) * l2 (fun i => e i - f i) ^ 2 :=
  divisionSeed_rms_product_lt_of_affineLogitRecovery hseed (divisionAdamWRun_split hs) χ hχ hfive _ heps hrec

/-- If the two raw answer rows are too close even after normalization
at epsilon zero, every positive effective epsilon on that exact ray
fails the signed certificate. -/
theorem divisionSeed_largeRate_not_affineLogitRecovery_of_rms
    {seed : UInt32} (hseed : seed = 11 ∨ seed = 17)
    {s : DivisionAdamWState} (hs : divisionAdamWRun 2000 seed = some s)
    (χ : MulChar (ZMod 97) ℂ) (hχ : Function.Injective χ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    {eps : ℝ} (heps : 0 < eps)
    (hclose : let w := divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0
      let e := CapriMini.Projected.embedding w 1
      let f := CapriMini.Projected.embedding w 96
      (32 / 49) * l2 (fun i => e i - f i) ^ 2 ≤ CapriNano.rms 0 e * CapriNano.rms 0 f) :
    ¬ HasDivisionAffineLogitRecovery χ (divisionObserved s.table)
      (divisionLogitTable eps (divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0)) := by
  intro hrec
  let w := divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0
  let e := CapriMini.Projected.embedding w 1
  let f := CapriMini.Projected.embedding w 96
  have hle (v : Channel 8 → ℝ) : CapriNano.rms 0 v ≤ CapriNano.rms eps v := by
    unfold CapriNano.rms
    exact Real.sqrt_le_sqrt (add_le_add heps.le le_rfl)
  have hm : CapriNano.rms 0 e * CapriNano.rms 0 f ≤ CapriNano.rms eps e * CapriNano.rms eps f :=
    mul_le_mul (hle e) (hle f) (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
  exact (not_lt_of_ge (hclose.trans hm)) (divisionSeed_largeRate_rms_product_lt hseed hs χ hχ hfive heps hrec)

example {s : DivisionAdamWState} (hs : divisionAdamWRun 2000 17 = some s)
    (χ : MulChar (ZMod 97) ℂ) (hχ : Function.Injective χ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (hrec : HasDivisionAffineLogitRecovery χ (divisionObserved s.table)
      (divisionLogitTable 1 (divisionReciprocalRateWeights s.weights (divisionNativeDirection s 0) 0))) :=
  divisionSeed_largeRate_rms_product_lt (Or.inr rfl) hs χ hχ hfive zero_lt_one hrec

end Transformer.Rotate90.CapriMicro
