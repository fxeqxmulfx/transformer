module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.Readout
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Analysis.Real.Pi.Bounds

/-!
# An explicit cutoff for prime quotient frequencies

Lee, arXiv:2301.13457, Corollary 1.1, Table 1 at `log x₀ = 10`,
gives a pointwise prime-count bound. This file proves the normalization and
numerical comparison that turns that input into an eight-percent error at
every cutoff from `10^12` onwards.
-/

public section

open Filter Set
open TauCeti.Real (logIntegral)

namespace Transformer.Grokking.FiniteRecovery

local instance : Fact (Nat.Prime 97) := ⟨by decide⟩

local notation "Units97" => (ZMod 97)ˣ
local notation "Weights97" => EuclideanSpace ℂ (MulChar (ZMod 97) ℂ)

private theorem log_ten_bounds : 1 ≤ Real.log 10 ∧ Real.log 10 ≤ 7 / 3 := by
  rw [Real.log_ten_eq]
  constructor
  · linarith [Real.log_nonneg (show (1 : ℝ) ≤ 2 by norm_num), Real.log_five_gt_d9]
  · linarith [Real.log_two_lt_d9, Real.log_five_lt_d9]

private theorem log_mul_div_sqrt_le {x : ℝ} (hx : 10 ^ 12 ≤ x) :
    Real.log x * (Real.log x / 24 + 13) / Real.sqrt x ≤
      (28 : ℝ) * (28 / 24 + 13) / 10 ^ 6 := by
  let x₀ : ℝ := 10 ^ 12
  let g (t : ℝ) := t * (t / 24 + 13) * Real.exp (-t / 2)
  have hg (t : ℝ) : HasDerivAt g
      ((2 * t / 24 + 13 - t * (t / 24 + 13) / 2) * Real.exp (-t / 2)) t := by
    have hd := hasDerivAt_id t
    have hu := hd.mul ((hd.div_const 24).add_const 13)
    have hv := (hd.neg.div_const 2).exp
    convert hu.mul hv using 1
    · funext s
      simp only [g, id, Pi.mul_apply, Pi.neg_apply]
    · simp only [id, Pi.mul_apply, Pi.neg_apply]
      ring
  have hmono : AntitoneOn g (Ici 4) := by
    refine antitoneOn_of_deriv_nonpos (convex_Ici _) (fun t _ => (hg t).continuousAt.continuousWithinAt)
      (fun t _ => (hg t).differentiableAt.differentiableWithinAt) (fun t ht => ?_)
    have ht₄ : 4 ≤ t := interior_subset ht
    rw [(hg t).deriv]
    apply mul_nonpos_of_nonpos_of_nonneg _ (Real.exp_pos _).le
    nlinarith [sq_nonneg t]
  have hx₀ : 0 < x₀ := by dsimp [x₀]; positivity
  have hxpos : 0 < x := hx₀.trans_le hx
  have hl₀ : 4 ≤ Real.log x₀ := by
    dsimp [x₀]
    rw [Real.log_pow]
    norm_num
    linarith [log_ten_bounds.1]
  have hlog : Real.log x₀ ≤ Real.log x := Real.log_le_log hx₀ hx
  have hlmax : Real.log x₀ ≤ 28 := by
    dsimp [x₀]
    rw [Real.log_pow]
    norm_num
    linarith [log_ten_bounds.2]
  have he (y : ℝ) (hy : 0 < y) :
      g (Real.log y) = Real.log y * (Real.log y / 24 + 13) / Real.sqrt y := by
    dsimp [g]
    rw [show -Real.log y / 2 = -(Real.log y * (1 / 2)) by ring,
      Real.exp_neg, Real.sqrt_eq_rpow, Real.rpow_def_of_pos hy]
    simp only [div_eq_mul_inv]
  rw [← he x hxpos]
  refine (hmono hl₀ (hl₀.trans hlog) hlog).trans ?_
  rw [he x₀ hx₀, show Real.sqrt x₀ = 10 ^ 6 by dsimp [x₀]; norm_num]
  gcongr

private theorem scaled_count_error_lt_logIntegral {x : ℝ} (hx : 10 ^ 12 ≤ x) :
    26 * 96 * (Real.sqrt x * (Real.log x / 24 + 13)) < logIntegral x := by
  have hx₂ : 2 ≤ x := by linarith
  have hxpos : 0 < x := by linarith
  have hlog : 0 < Real.log x := Real.log_pos (by linarith)
  have hroot : 0 < Real.sqrt x := Real.sqrt_pos.2 hxpos
  have hb := log_mul_div_sqrt_le hx
  have hrat : 26 * 96 * (Real.log x * (Real.log x / 24 + 13) / Real.sqrt x) < 999 / 1000 := by
    linarith only [hb]
  have he : (Real.log x * (Real.log x / 24 + 13) / Real.sqrt x) * x =
      Real.sqrt x * (Real.log x / 24 + 13) * Real.log x := by
    calc
      _ = (Real.log x * (Real.log x / 24 + 13) / Real.sqrt x) * Real.sqrt x ^ 2 :=
        congrArg (_ * ·) (Real.sq_sqrt hxpos.le).symm
      _ = _ := by field_simp
  have hmul := mul_lt_mul_of_pos_right hrat hxpos
  rw [mul_assoc (26 * 96), he] at hmul
  refine lt_of_lt_of_le ((lt_div_iff₀ hlog).mpr ?_) (TauCeti.Real.le_logIntegral hx₂)
  linarith only [hmul, hx]

/-- The cutoff from the explicit count bound `√x (log x / 24 + 13)`.
The bound is the rounded-up specialization of Lee, Corollary 1.1, Table 1. -/
theorem primeDivisionRelativeError97_lt_eight_percent_of_count_bound (b : Units97)
    {x : ℝ} (hx : 10 ^ 12 ≤ x)
    (hcount : ∀ q : Units97, |(primeDivisionCount b q x : ℝ) - logIntegral x / 96| ≤
      Real.sqrt x * (Real.log x / 24 + 13)) :
    primeDivisionRelativeError97 b x < 2 / 25 := by
  let B := Real.sqrt x * (Real.log x / 24 + 13)
  have hB : 0 ≤ B := (abs_nonneg _).trans (hcount 1)
  have hlarge : 26 * 96 * B < logIntegral x := scaled_count_error_lt_logIntegral hx
  have hL : 96 * B < logIntegral x := by linarith
  refine (primeDivisionRelativeError97_le_of_count_bound b (by linarith) hcount hL).trans_lt ?_
  apply (div_lt_iff₀ (sub_pos.mpr hL)).2
  change 192 * B < (2 / 25) * (logIntegral x - 96 * B)
  linarith only [hlarge]

/-- Lee's published coefficients at modulus 97 imply the eight-percent
relative error at every cutoff from `10^12` onwards. The analytic
prime-count estimate in Corollary 1.1 is the input. -/
theorem primeDivisionRelativeError97_lt_eight_percent_of_lee (b : Units97)
    {x : ℝ} (hx : 10 ^ 12 ≤ x)
    (hLee : ∀ q : Units97, |(primeDivisionCount b q x : ℝ) - logIntegral x / 96| ≤
      (Real.log x / (8 * Real.pi) + 1.27146 * Real.log 97 / (2 * Real.pi) + 11.85396) *
        Real.sqrt x - 11989.9) :
    primeDivisionRelativeError97 b x < 2 / 25 := by
  apply primeDivisionRelativeError97_lt_eight_percent_of_count_bound b hx
  intro q
  have hp : 3 < Real.pi := Real.pi_gt_three
  have hlogx : 0 ≤ Real.log x := Real.log_nonneg (by linarith)
  have hlog97 : Real.log 97 ≤ 5 := by
    refine (Real.log_le_log (by norm_num) (show (97 : ℝ) ≤ 10 ^ 2 by norm_num)).trans ?_
    rw [Real.log_pow]
    norm_num
    linarith [log_ten_bounds.2]
  have hfirst : Real.log x / (8 * Real.pi) ≤ Real.log x / 24 :=
    div_le_div_of_nonneg_left hlogx (by norm_num) (by linarith)
  have hsecond : 1.27146 * Real.log 97 / (2 * Real.pi) ≤ (1.27146 : ℝ) * 5 / 6 := by
    calc
      _ ≤ 1.27146 * 5 / (2 * Real.pi) :=
        div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hlog97 (by norm_num)) (by positivity)
      _ ≤ _ := div_le_div_of_nonneg_left (by norm_num) (by norm_num) (by linarith)
  refine (hLee q).trans ?_
  rw [mul_comm (Real.sqrt x)]
  apply (sub_le_self _ (by norm_num)).trans
  exact mul_le_mul_of_nonneg_right (by linarith only [hfirst, hsecond]) (Real.sqrt_nonneg x)

/-- Lee's explicit prime-count bound gives an error factor of at most `0.08`
per gradient step at a cutoff of at least `10^12`. -/
theorem norm_primeDivisionReadout97_iterate_sub_le_of_lee (b : Units97)
    {x : ℝ} (hx : 10 ^ 12 ≤ x)
    (hLee : ∀ q : Units97, |(primeDivisionCount b q x : ℝ) - logIntegral x / 96| ≤
      (Real.log x / (8 * Real.pi) + 1.27146 * Real.log 97 / (2 * Real.pi) + 11.85396) *
        Real.sqrt x - 11989.9)
    (wStar w₀ : Weights97) (t : ℕ) :
    ‖(primeDivisionReadoutStep97 b x wStar)^[t] w₀ - wStar‖ ≤ (2 / 25 : ℝ) ^ t * ‖w₀ - wStar‖ := by
  have hε : 0 ≤ primeDivisionRelativeError97 b x :=
    (abs_nonneg _).trans (abs_primeDivisionFrequency97_le b 1 x)
  have h := primeDivisionRelativeError97_lt_eight_percent_of_lee b hx hLee
  exact (norm_primeDivisionReadout97_iterate_sub_le b x wStar w₀ t).trans
    (mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hε h.le _) (norm_nonneg _))

/-- GRH gives the same eight-percent factor eventually, uniformly in the
denominator, using the qualitative prime-count estimate. -/
theorem eventually_norm_primeDivisionReadout97_iterate_sub_le_eight_percent_of_grh
    (grh : DirichletLZerosOnLine) :
    ∀ᶠ x : ℝ in atTop, ∀ (b : Units97) (wStar w₀ : Weights97) (t : ℕ),
      ‖(primeDivisionReadoutStep97 b x wStar)^[t] w₀ - wStar‖ ≤ (2 / 25 : ℝ) ^ t * ‖w₀ - wStar‖ := by
  refine (eventually_primeDivisionRelativeError97_lt_of_grh grh (δ := 2 / 25) (by norm_num)).mono
    fun x hx b wStar w₀ t => ?_
  have hε : 0 ≤ primeDivisionRelativeError97 b x :=
    (abs_nonneg _).trans (abs_primeDivisionFrequency97_le b 1 x)
  exact (norm_primeDivisionReadout97_iterate_sub_le b x wStar w₀ t).trans
    (mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hε (hx b).le _) (norm_nonneg _))

end Transformer.Grokking.FiniteRecovery
