module

public import Transformer.Rotate90.CapriMicro.DivisionCenteredNuclear
public import Transformer.Rotate90.CapriMicro.DivisionProbeHull

/-!
# Spectral budgets from relative division logits

Source: `review/flat_spectrum.md`, *Signed recovery in relative logits*.
Weighting each wrong exponential by its phase distance gives a
row-specific bound on the character error. The same bounds control the
training error and the nuclear excess through the observed matching.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Matrix Grokking.FlatSpectrum
open CapriMini (softmaxValue)
open Landscape.Neural (sum_exp_pos)

/-- The wrong exponentials weighted by their distances from the correct
phase. Neighboring phases contribute less than opposite phases. -/
noncomputable def divisionPhaseExponentialError (χ : MulChar (ZMod 97) ℂ)
    (w : Weights 8 16 4) (cell : Token × Fin 96) : ℝ :=
  let z := CapriNorm.logits w cell.1 (divisionDenominator cell.2)
  let y := division97Label cell.1 (divisionDenominator cell.2)
  ∑ q ∈ univ.erase y, ‖(divisionProbeCode χ q).1 - (divisionProbeCode χ y).1‖ *
    Real.exp (z q - z y)

/-- The relative exponential bound controls the native phase error for
every row, including zero labels. Source: `review/flat_spectrum.md`,
*Signed recovery in relative logits*. -/
theorem divisionFeature_error_le_phaseExponential (χ : MulChar (ZMod 97) ℂ)
    (w : Weights 8 16 4) (cell : Token × Fin 96) :
    ‖divisionFeature χ w cell.1 cell.2 - divisionTargetFeature χ cell.1 cell.2‖ ≤
      divisionPhaseExponentialError χ w cell := by
  let z := CapriNorm.logits w cell.1 (divisionDenominator cell.2)
  let y := division97Label cell.1 (divisionDenominator cell.2)
  let p := softmaxValue z
  let code (q : Token) := (divisionProbeCode χ q).1
  have hp (q : Token) : 0 < p q := div_pos (Real.exp_pos _) (sum_exp_pos z q)
  have hsum : ∑ q, p q = 1 := by
    simp only [p, softmaxValue, ← sum_div, div_self (sum_exp_pos z y).ne']
  have hp₁ : p y ≤ 1 := by
    rw [← hsum]
    exact single_le_sum (fun q _ => (hp q).le) (mem_univ y)
  have hrel (q : Token) : p q ≤ Real.exp (z q - z y) := by
    have he : p y * Real.exp (z q - z y) = p q := by
      dsimp only [p, softmaxValue]
      rw [Real.exp_sub]
      field_simp [Real.exp_ne_zero (z y)]
    rw [← he]
    exact mul_le_of_le_one_left (Real.exp_pos _).le hp₁
  have hphase : divisionFeature χ w cell.1 cell.2 = ∑ q, p q • code q := by
    have he := congrArg Prod.fst (divisionProbePair_eq_sum χ w cell)
    rw [Prod.fst_sum] at he
    exact he
  change ‖divisionFeature χ w cell.1 cell.2 - code y‖ ≤ divisionPhaseExponentialError χ w cell
  rw [hphase]
  have hdiff : (∑ q, p q • code q) - code y = ∑ q ∈ univ.erase y, p q • (code q - code y) := by
    have hfull : (∑ q, p q • code q) - code y = ∑ q, p q • (code q - code y) := by
      simp only [smul_sub, sum_sub_distrib, ← sum_smul, hsum, one_smul]
    rw [hfull, ← sum_erase_add _ _ (mem_univ y), sub_self, smul_zero, add_zero]
  rw [hdiff]
  refine (norm_sum_le _ _).trans (sum_le_sum fun q _ => ?_)
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos (hp q), mul_comm]
  exact mul_le_mul_of_nonneg_left (hrel q) (norm_nonneg _)

/-- The scalar spectral bound uses the squared phase bounds on the
whole table and the phase bounds along one observed matching. -/
noncomputable def divisionExponentialSpectralBound (χ : MulChar (ZMod 97) ℂ)
    (r : Fin 96 ↪ Token) (w : Weights 8 16 4) : ℝ :=
  √(96 * ∑ cell : Token × Fin 96, divisionPhaseExponentialError χ w cell ^ 2) +
    ∑ b, divisionPhaseExponentialError χ w (r b, b)

/-- Both strict spectral budgets follow from the weighted relative
exponentials in `review/flat_spectrum.md`, *Signed recovery in relative
logits*. The same completion estimate holds for every completion of the
actual observed features. -/
theorem divisionStrictSpectralBounds_of_phaseExponential
    (χ : MulChar (ZMod 97) ℂ) (observed : Finset (Token × Fin 96)) (r : Fin 96 ↪ Token)
    (hrow : ∀ b, r b ≠ 0) (hseen : ∀ b, (r b, b) ∈ observed)
    (w : Weights 8 16 4) (hsmall : divisionExponentialSpectralBound χ r w < 1) :
    w ∈ divisionStrictSpectralBounds observed χ := by
  let X := divisionFeature χ w
  let K := divisionTargetFeature χ
  let E := divisionPhaseExponentialError χ w
  let total : ℝ := ∑ c : Token × Fin 96, E c ^ 2
  let matched : ℝ := ∑ b, E (r b, b)
  have hE (c : Token × Fin 96) : ‖X c.1 c.2 - K c.1 c.2‖ ≤ E c :=
    divisionFeature_error_le_phaseExponential χ w c
  have hsq (c : Token × Fin 96) : ‖X c.1 c.2 - K c.1 c.2‖ ^ 2 ≤ E c ^ 2 :=
    pow_le_pow_left₀ (norm_nonneg _) (hE c) 2
  have hmatch : 0 ≤ matched := sum_nonneg fun b _ => (norm_nonneg _).trans (hE (r b, b))
  change √(96 * total) + matched < 1 at hsmall
  have hsqrt : √(96 * total) < 1 := by linarith only [hsmall, hmatch]
  have htotal : total < 1 := by
    have h := (Real.sqrt_lt' zero_lt_one).mp hsqrt
    linarith only [h]
  have hcode : (∑ c ∈ observed, ‖X c.1 c.2 - K c.1 c.2‖ ^ 2) < 1 :=
    ((sum_le_sum fun c _ => hsq c).trans
      (sum_le_sum_of_subset_of_nonneg (subset_univ _) fun c _ _ => sq_nonneg (E c))).trans_lt htotal
  refine ⟨hcode, ⟨_, hsmall, ?_⟩⟩
  intro Y hY
  have hF : frobeniusSq (X - K) ≤ total := by
    simp only [frobeniusSq, Matrix.sub_apply]
    rw [← Fintype.sum_prod_type (fun c : Token × Fin 96 => ‖X c.1 c.2 - K c.1 c.2‖ ^ 2)]
    exact sum_le_sum fun c _ => hsq c
  have hupper := nuclearNorm_add_le K (X - K)
  rw [add_sub_cancel, nuclearNorm_divisionTargetFeature] at hupper
  have hres := (division_nuclearNorm_le_sqrt_frobenius (X - K)).trans
    (Real.sqrt_le_sqrt (mul_le_mul_of_nonneg_left hF (by norm_num)))
  have hlow (b : Fin 96) : 1 - E (r b, b) ≤ ‖Y (r b) b‖ := by
    rw [hY (r b, b) (hseen b)]
    have hh := norm_sub_norm_le (K (r b) b) (X (r b) b)
    rw [divisionTargetFeature_norm χ (hrow b) b, norm_sub_rev] at hh
    linarith only [hh, hE (r b, b)]
  have hsum := sum_le_sum (s := univ) fun b _ => hlow b
  simp only [sum_sub_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul,
    Nat.cast_ofNat, mul_one] at hsum
  have hlower := hsum.trans (matched_norm_sum_le_nuclearNorm r Y)
  change nuclearNorm X ≤ nuclearNorm Y + (√(96 * total) + matched)
  linarith only [hupper, hres, hlower]

/-- A uniform bound on relative-logit increases on the complete table
gives one multiplicative bound on the spectral estimate. Source:
`review/flat_spectrum.md`, *Signed recovery in relative logits*. -/
theorem divisionExponentialSpectralBound_le_exp_mul (χ : MulChar (ZMod 97) ℂ)
    (r : Fin 96 ↪ Token) {w next : Weights 8 16 4} {increase : ℝ}
    (hgap : ∀ cell : Token × Fin 96,
      let y := division97Label cell.1 (divisionDenominator cell.2)
      let z := CapriNorm.logits w cell.1 (divisionDenominator cell.2)
      let z' := CapriNorm.logits next cell.1 (divisionDenominator cell.2)
      ∀ q ≠ y, z' q - z' y ≤ z q - z y + increase) :
    divisionExponentialSpectralBound χ r next ≤
      Real.exp increase * divisionExponentialSpectralBound χ r w := by
  let e := Real.exp increase
  let E := divisionPhaseExponentialError χ w
  let E' := divisionPhaseExponentialError χ next
  have he : 0 < e := Real.exp_pos _
  have hg (cell : Token × Fin 96) : E' cell ≤ e * E cell := by
    change divisionPhaseExponentialError χ next cell ≤ e * divisionPhaseExponentialError χ w cell
    unfold divisionPhaseExponentialError
    rw [mul_sum]
    apply sum_le_sum
    intro q hq
    have h := Real.exp_le_exp.mpr (hgap cell q (mem_erase.mp hq).1)
    rw [Real.exp_add] at h
    exact (mul_le_mul_of_nonneg_left h (norm_nonneg _)).trans_eq (by dsimp only [e]; ring)
  have hmass : (∑ c, E' c ^ 2) ≤ e ^ 2 * ∑ c, E c ^ 2 := by
    rw [mul_sum]
    apply sum_le_sum fun c _ => ?_
    rw [← mul_pow]
    have hnonneg : 0 ≤ E' c := (norm_nonneg _).trans
      (divisionFeature_error_le_phaseExponential χ next c)
    exact pow_le_pow_left₀ hnonneg (hg c) 2
  have hnorm : √(96 * ∑ c, E' c ^ 2) ≤ e * √(96 * ∑ c, E c ^ 2) := by
    have h := mul_le_mul_of_nonneg_left hmass (by norm_num : (0 : ℝ) ≤ 96)
    rw [mul_left_comm 96 (e ^ 2)] at h
    have hroot := Real.sqrt_le_sqrt h
    rwa [Real.sqrt_mul (sq_nonneg e), Real.sqrt_sq he.le] at hroot
  have hmatch : (∑ b, E' (r b, b)) ≤ e * ∑ b, E (r b, b) := by
    rw [mul_sum]
    exact sum_le_sum fun b _ => hg (r b, b)
  simpa only [divisionExponentialSpectralBound, E, E', e, mul_add] using add_le_add hnorm hmatch

example (χ : MulChar (ZMod 97) ℂ) (w : Weights 8 16 4) :=
  divisionFeature_error_le_phaseExponential χ w (0, 0)

example (χ : MulChar (ZMod 97) ℂ) (observed : Finset (Token × Fin 96)) (w : Weights 8 16 4)
    (hseen : ∀ b : Fin 96, (b.succ, b) ∈ observed)
    (h : divisionExponentialSpectralBound χ (Fin.succEmb 96) w < 1) :
    w ∈ divisionStrictSpectralBounds observed χ := by
  apply divisionStrictSpectralBounds_of_phaseExponential χ observed (Fin.succEmb 96) _ _ w h
  · simpa only [Fin.coe_succEmb] using (Fin.succ_ne_zero (n := 96))
  · simpa only [Fin.coe_succEmb] using hseen

example (χ : MulChar (ZMod 97) ℂ) (r : Fin 96 ↪ Token) (w : Weights 8 16 4) :=
  divisionExponentialSpectralBound_le_exp_mul χ r (w := w) (next := w)
    (increase := 0) (fun _ _ _ => by simp)

end Transformer.Rotate90.CapriMicro
