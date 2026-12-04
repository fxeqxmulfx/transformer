module

public import Transformer.Grokking.AdamW.NormalizedDerivative

/-!
# Perturbing the derivative of the AdamW normalization

Source: `review/flat_spectrum.md`, *A finite-history bound for the cycle Jacobian*.
Multiplying the variance part by its root recovers half the variance
derivative. This identity, together with the square bound on the first
moment, controls the difference even at zero variance.
-/

@[expose] public section

namespace Transformer.Grokking.AdamW

variable {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F]

/-- Derivative formula expressed in terms of the RMS root `s`. At
zero root the reciprocal is zero and the first-moment term remains. -/
noncomputable def normalizedMomentDerivative (epsilon m s : ℝ) (M V : F) : F :=
  (s + epsilon)⁻¹ • M - ((s + epsilon)⁻¹) ^ 2 • (m • (s⁻¹ • ((1 / 2 : ℝ) • V)))

/-- The factored formula has the usual variance correction. -/
theorem normalizedMomentDerivative_eq_formula (epsilon m s : ℝ) (M V : F) :
    normalizedMomentDerivative epsilon m s M V =
      (s + epsilon)⁻¹ • M - (m / (2 * s * (s + epsilon) ^ 2)) • V := by
  simp only [normalizedMomentDerivative, smul_smul]
  congr 1
  congr 1
  simp only [div_eq_mul_inv, mul_inv, inv_pow]
  ring

private theorem varianceRoot_smul {s L : ℝ} (hs : 0 ≤ s) {V : F}
    (hV : ‖V‖ ≤ 2 * s * L) : s • (s⁻¹ • ((1 / 2 : ℝ) • V)) = (1 / 2 : ℝ) • V := by
  rcases hs.eq_or_lt with hzero | hpos
  · rw [← hzero] at hV ⊢
    have hz : V = 0 := norm_le_zero_iff.mp (by simpa only [mul_zero, zero_mul] using hV)
    simp only [hz, smul_zero]
  · rw [smul_smul, mul_inv_cancel₀ hpos.ne', one_smul]

private theorem norm_varianceRoot_le {s L : ℝ} (hs : 0 ≤ s) (hL : 0 ≤ L) {V : F}
    (hV : ‖V‖ ≤ 2 * s * L) : ‖s⁻¹ • ((1 / 2 : ℝ) • V)‖ ≤ L := by
  rcases hs.eq_or_lt with hzero | hpos
  · simpa only [← hzero, inv_zero, zero_smul, norm_zero] using hL
  · rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
      abs_of_nonneg (inv_nonneg.mpr hpos.le), abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 1 / 2)]
    calc
      _ ≤ s⁻¹ * (1 / 2 * (2 * s * L)) := by gcongr
      _ = L := by
        rw [show (1 / 2 : ℝ) * (2 * s * L) = s * L by ring,
          ← mul_assoc, inv_mul_cancel₀ hpos.ne', one_mul]

private theorem norm_momentVarianceProduct_sub_le
    {m m' s t C L : ℝ} {V W : F} (ht : 0 ≤ t) (hst : t ≤ s) (hL : 0 ≤ L) (hC : 0 ≤ C)
    (hV : ‖V‖ ≤ 2 * s * L) (hW : ‖W‖ ≤ 2 * t * L) (hm' : |m'| ≤ C * t) :
    ‖m • (s⁻¹ • ((1 / 2 : ℝ) • V)) - m' • (t⁻¹ • ((1 / 2 : ℝ) • W))‖ ≤
      |m - m'| * L + C * (‖V - W‖ / 2 + (s - t) * L) := by
  let P := s⁻¹ • ((1 / 2 : ℝ) • V)
  let Q := t⁻¹ • ((1 / 2 : ℝ) • W)
  have hP : ‖P‖ ≤ L := norm_varianceRoot_le (ht.trans hst) hL hV
  have he : t • (P - Q) = (1 / 2 : ℝ) • (V - W) - (s - t) • P := by
    calc
      _ = (s • P - t • Q) - (s - t) • P := by module
      _ = _ := by rw [varianceRoot_smul (ht.trans hst) hV, varianceRoot_smul ht hW, ← smul_sub]
  have hd : t * ‖P - Q‖ ≤ ‖V - W‖ / 2 + (s - t) * L := by
    calc
      _ = ‖t • (P - Q)‖ := by rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg ht]
      _ ≤ ‖(1 / 2 : ℝ) • (V - W)‖ + ‖(s - t) • P‖ := by rw [he]; exact norm_sub_le _ _
      _ ≤ _ := by
        rw [norm_smul (1 / 2 : ℝ) (V - W), norm_smul (s - t) P, Real.norm_eq_abs, Real.norm_eq_abs,
          abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 1 / 2), abs_of_nonneg (sub_nonneg.mpr hst),
          one_div, inv_mul_eq_div]
        exact add_le_add le_rfl (mul_le_mul_of_nonneg_left hP (sub_nonneg.mpr hst))
  change ‖m • P - m' • Q‖ ≤ _
  rw [show m • P - m' • Q = (m - m') • P + m' • (P - Q) by module]
  refine (norm_add_le _ _).trans ?_
  rw [norm_smul (m - m') P, norm_smul m' (P - Q), Real.norm_eq_abs, Real.norm_eq_abs]
  refine add_le_add (mul_le_mul_of_nonneg_left hP (abs_nonneg _)) ?_
  exact (mul_le_mul_of_nonneg_right hm' (norm_nonneg _)).trans
    (by rw [mul_assoc]; exact mul_le_mul_of_nonneg_left hd hC)

private theorem reciprocal_history_errors {s t epsilon C m' : ℝ} (he : 0 < epsilon)
    (ht : 0 ≤ t) (hst : t ≤ s) (hC : 0 ≤ C) (hm' : |m'| ≤ C * t) :
    let x := (s + epsilon)⁻¹
    let y := (t + epsilon)⁻¹
    |x - y| ≤ epsilon⁻¹ ^ 2 * (s - t) ∧
      |x ^ 2 - y ^ 2| * |m'| ≤ 2 * C * epsilon⁻¹ ^ 2 * (s - t) := by
  let z := s + epsilon
  let u := t + epsilon
  let x := z⁻¹
  let y := u⁻¹
  let e := epsilon⁻¹
  have hz : 0 < z := by dsimp only [z]; linarith only [he, ht, hst]
  have hu : 0 < u := by dsimp only [u]; linarith only [he, ht]
  have hx : 0 ≤ x := inv_nonneg.mpr hz.le
  have hy : 0 ≤ y := inv_nonneg.mpr hu.le
  have hxe : x ≤ e := (inv_le_inv₀ hz he).mpr (by dsimp only [z]; linarith only [ht, hst])
  have hye : y ≤ e := (inv_le_inv₀ hu he).mpr (by dsimp only [u]; linarith only [ht])
  have hxy : x ≤ y := (inv_le_inv₀ hz hu).mpr (by dsimp only [u, z]; linarith only [hst])
  have hgap : y - x = (s - t) * x * y := by
    change u⁻¹ - z⁻¹ = (s - t) * z⁻¹ * u⁻¹
    field_simp [hu.ne', hz.ne']
    dsimp only [u, z]
    ring
  have hgapU : u * (y - x) = (s - t) * x := by
    rw [hgap, show u * ((s - t) * x * y) = (s - t) * x * (u * y) by ring,
      show u * y = 1 from mul_inv_cancel₀ hu.ne', mul_one]
  have hdist : 0 ≤ s - t := sub_nonneg.mpr hst
  change |x - y| ≤ e ^ 2 * (s - t) ∧ |x ^ 2 - y ^ 2| * |m'| ≤ 2 * C * e ^ 2 * (s - t)
  constructor
  · rw [abs_of_nonpos (sub_nonpos.mpr hxy), neg_sub, hgap]
    calc
      _ ≤ (s - t) * e * e := by gcongr
      _ = _ := by ring
  · have hsq : x ^ 2 ≤ y ^ 2 := pow_le_pow_left₀ hx hxy _
    have hm : |m'| ≤ C * u :=
      hm'.trans (mul_le_mul_of_nonneg_left (by dsimp only [u]; linarith only [he]) hC)
    rw [abs_of_nonpos (sub_nonpos.mpr hsq), neg_sub,
      show y ^ 2 - x ^ 2 = (y - x) * (x + y) by ring]
    calc
      _ ≤ (y - x) * (x + y) * (C * u) :=
        mul_le_mul_of_nonneg_left hm (mul_nonneg (sub_nonneg.mpr hxy) (add_nonneg hx hy))
      _ = C * ((u * (y - x)) * (x + y)) := by ring
      _ ≤ C * (((s - t) * e) * (2 * e)) := by
        rw [hgapU]
        gcongr
        linarith only [hxe, hye]
      _ = _ := by ring

/-- The error in the normalized derivative has a bound with no
inverse of either RMS root. `t ≤ s` holds when the window omits
a nonnegative old variance. -/
theorem norm_normalizedMomentDerivative_sub_le
    {epsilon m m' s t L C : ℝ} {M M' V W : F}
    (he : 0 < epsilon) (ht : 0 ≤ t) (hst : t ≤ s) (hL : 0 ≤ L) (hC : 0 ≤ C)
    (hM' : ‖M'‖ ≤ L) (hV : ‖V‖ ≤ 2 * s * L) (hW : ‖W‖ ≤ 2 * t * L) (hm' : |m'| ≤ C * t) :
    ‖normalizedMomentDerivative epsilon m s M V - normalizedMomentDerivative epsilon m' t M' W‖ ≤
      epsilon⁻¹ * ‖M - M'‖ + epsilon⁻¹ ^ 2 *
        (|m - m'| * L + C * (‖V - W‖ / 2) + (1 + 3 * C) * L * (s - t)) := by
  let x := (s + epsilon)⁻¹
  let y := (t + epsilon)⁻¹
  let P := s⁻¹ • ((1 / 2 : ℝ) • V)
  let Q := t⁻¹ • ((1 / 2 : ℝ) • W)
  let e := epsilon⁻¹
  have hs := ht.trans hst
  have hx : 0 ≤ x := inv_nonneg.mpr (add_nonneg hs he.le)
  have hxe : x ≤ e := (inv_le_inv₀ (add_pos_of_nonneg_of_pos hs he) he).mpr
    (le_add_of_nonneg_left hs)
  have hQ : ‖Q‖ ≤ L := norm_varianceRoot_le ht hL hW
  have ⟨hgap, hsqgap⟩ := reciprocal_history_errors he ht hst hC hm'
  have hprod := norm_momentVarianceProduct_sub_le (m := m) ht hst hL hC hV hW hm'
  change ‖(x • M - x ^ 2 • (m • P)) - (y • M' - y ^ 2 • (m' • Q))‖ ≤ _
  rw [show (x • M - x ^ 2 • (m • P)) - (y • M' - y ^ 2 • (m' • Q)) =
    (x • (M - M') + (x - y) • M') -
      (x ^ 2 • (m • P - m' • Q) + (x ^ 2 - y ^ 2) • (m' • Q)) by module]
  refine ((norm_sub_le _ _).trans (add_le_add (norm_add_le _ _) (norm_add_le _ _))).trans ?_
  have hfirst : ‖x • (M - M')‖ + ‖(x - y) • M'‖ ≤
      e * ‖M - M'‖ + (e ^ 2 * (s - t)) * L := by
    rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg hx]
    gcongr
  have hsecond : ‖x ^ 2 • (m • P - m' • Q)‖ + ‖(x ^ 2 - y ^ 2) • (m' • Q)‖ ≤
      e ^ 2 * (|m - m'| * L + C * (‖V - W‖ / 2 + (s - t) * L)) +
        (2 * C * e ^ 2 * (s - t)) * L := by
    rw [norm_smul (x ^ 2), norm_smul (x ^ 2 - y ^ 2), norm_smul m' Q,
      Real.norm_eq_abs, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg (sq_nonneg x)]
    rw [← mul_assoc (|x ^ 2 - y ^ 2|)]
    exact add_le_add
      (mul_le_mul (pow_le_pow_left₀ hx hxe _) hprod (norm_nonneg _) (sq_nonneg _))
      (mul_le_mul hsqgap hQ (norm_nonneg _) (by positivity))
  exact (add_le_add hfirst hsecond).trans_eq (by change _ = e * ‖M - M'‖ + _; ring)

end Transformer.Grokking.AdamW
