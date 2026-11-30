import CapriNanoGrid.CoherentGrowth
import Mathlib.Analysis.InnerProductSpace.PiL2
import Transformer.Grokking.AdamW.ScalarDenominator

/-!
# Transfer from an independently initialized discovery forecast

An approximate logit trajectory predicts discovery once its gap between
coherent amplitude and residual amplitude exceeds their combined error.
Estimating that error requires tracking the optimizer trajectory as well
as the model's local logit approximation. The scalar comparison keeps
the signed cancellation between error in the first moment and error
in the adaptive denominator.
-/

namespace Transformer.Grokking.FiniteRecovery.CapriNano

open scoped BigOperators
open Transformer.Grokking.AdamW

noncomputable section

variable {X C : Type*} [Fintype X]

private theorem quotientMean_sub (z w : X → C → ℝ) (c : C) :
    quotientMean (fun x c => z x c - w x c) c = quotientMean z c - quotientMean w c := by
  simp only [quotientMean, Finset.sum_sub_distrib, sub_div]

variable [Fintype C]

/-- Forecast error in the coherent amplitude is bounded by the coherent
amplitude of the error table. -/
theorem coherentAmplitude_error (z w : X → C → ℝ) :
    |Real.sqrt (coherentEnergy z) - Real.sqrt (coherentEnergy w)| ≤
      Real.sqrt (coherentEnergy (fun x c => z x c - w x c)) := by
  have h := abs_norm_sub_norm_le
    (WithLp.toLp 2 (quotientMean z) : EuclideanSpace ℝ C)
    (WithLp.toLp 2 (quotientMean w) : EuclideanSpace ℝ C)
  rw [← WithLp.toLp_sub] at h
  simpa only [EuclideanSpace.norm_eq, WithLp.ofLp_toLp, Real.norm_eq_abs, sq_abs, Pi.sub_apply,
    coherentEnergy, quotientMean_sub] using h

/-- The residual amplitude obeys the same perturbation bound with the
row-mean component of the forecast error removed. -/
theorem residualAmplitude_error (z w : X → C → ℝ) :
    |Real.sqrt (residualEnergy z) - Real.sqrt (residualEnergy w)| ≤
      Real.sqrt (residualEnergy (fun x c => z x c - w x c)) := by
  let residual (q : X → C → ℝ) (j : X × C) := q j.1 j.2 - quotientMean q j.2
  have hd : residual z - residual w = residual (fun x c => z x c - w x c) := by
    funext j
    dsimp [residual]
    rw [quotientMean_sub]
    ring
  have h := abs_norm_sub_norm_le
    (WithLp.toLp 2 (residual z) : EuclideanSpace ℝ (X × C))
    (WithLp.toLp 2 (residual w) : EuclideanSpace ℝ (X × C))
  rw [← WithLp.toLp_sub, hd] at h
  simp only [EuclideanSpace.norm_eq, Real.norm_eq_abs, sq_abs,
    Fintype.sum_prod_type, residual] at h
  unfold residualEnergy
  simp_rw [Real.sqrt_div (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _),
    ← sub_div, abs_div, abs_of_nonneg (Real.sqrt_nonneg (Fintype.card X))]
  exact div_le_div_of_nonneg_right h (Real.sqrt_nonneg _)

/-- A strict forecast gap survives any perturbation below the
amplitude budget. For an exact training state (z), the two error
terms must cover deviations from the independently forecast state. -/
theorem discovered_of_forecast_gap (z forecast : X → C → ℝ) {ec er : ℝ}
    (hc : Real.sqrt (coherentEnergy (fun x c => z x c - forecast x c)) ≤ ec)
    (hr : Real.sqrt (residualEnergy (fun x c => z x c - forecast x c)) ≤ er)
    (hgap : ec + er < Real.sqrt (coherentEnergy forecast) - Real.sqrt (residualEnergy forecast)) :
    Discovered z := by
  have hcoh := (abs_le.mp ((coherentAmplitude_error z forecast).trans hc)).1
  have hres := (abs_le.mp ((residualAmplitude_error z forecast).trans hr)).2
  have h := show Real.sqrt (residualEnergy z) < Real.sqrt (coherentEnergy z) from
    by linarith only [hcoh, hres, hgap]
  have hR : 0 ≤ residualEnergy z :=
    div_nonneg (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _) (by positivity)
  have hlt := (Real.sqrt_lt_sqrt_iff hR).mp h
  exact ⟨hR.trans_lt hlt, hlt.le⟩

example : Discovered (fun _ _ : Fin 1 => (2 : ℝ)) := by
  apply discovered_of_forecast_gap _ (fun _ _ => 2) (ec := 0) (er := 0)
  all_goals norm_num [coherentEnergy, residualEnergy, quotientMean]

private theorem sqrt_two_sq_error (x y u v : ℝ) :
    (Real.sqrt (x ^ 2 + y ^ 2) - Real.sqrt (u ^ 2 + v ^ 2)) ^ 2 ≤
      (x - u) ^ 2 + (y - v) ^ 2 := by
  let p : Fin 2 → ℝ := Fin.cases x (fun _ => y)
  let q : Fin 2 → ℝ := Fin.cases u (fun _ => v)
  have h := abs_norm_sub_norm_le
    (WithLp.toLp 2 p : EuclideanSpace ℝ (Fin 2))
    (WithLp.toLp 2 q : EuclideanSpace ℝ (Fin 2))
  rw [← WithLp.toLp_sub] at h
  have hsq := sq_le_sq.mpr (h.trans (le_abs_self _))
  have hp₀ : p 0 = x := rfl
  have hp₁ : p 1 = y := rfl
  have hq₀ : q 0 = u := rfl
  have hq₁ : q 1 = v := rfl
  simp only [EuclideanSpace.norm_eq, Real.norm_eq_abs, sq_abs,
    Fin.sum_univ_two, Pi.sub_apply, hp₀, hp₁, hq₀, hq₁] at hsq
  rwa [Real.sq_sqrt (by positivity)] at hsq

/-- Compare root variances directly. Their error contracts with the
retained variance weight when the current gradient is shared. -/
theorem nextVarianceRoot_error {β v vref : ℝ} (g gref : ℝ)
    (hb : 0 ≤ β) (h₁ : β ≤ 1) (hv : 0 ≤ v) (hvr : 0 ≤ vref) :
    (Real.sqrt (β * v + (1 - β) * g ^ 2) -
        Real.sqrt (β * vref + (1 - β) * gref ^ 2)) ^ 2 ≤
      β * (Real.sqrt v - Real.sqrt vref) ^ 2 + (1 - β) * (g - gref) ^ 2 := by
  have hβ : 0 ≤ 1 - β := sub_nonneg.mpr h₁
  have h := sqrt_two_sq_error
    (Real.sqrt β * Real.sqrt v) (Real.sqrt (1 - β) * g)
    (Real.sqrt β * Real.sqrt vref) (Real.sqrt (1 - β) * gref)
  rwa [← mul_sub, ← mul_sub, mul_pow, mul_pow, mul_pow, mul_pow, mul_pow, mul_pow,
    Real.sq_sqrt hb, Real.sq_sqrt hβ, Real.sq_sqrt hv, Real.sq_sqrt hvr] at h

example :
    (Real.sqrt ((1 / 2 : ℝ) * 4 + (1 - 1 / 2) * 1 ^ 2) -
        Real.sqrt ((1 / 2 : ℝ) * 1 + (1 - 1 / 2) * 2 ^ 2)) ^ 2 ≤
      (1 / 2 : ℝ) * (Real.sqrt 4 - Real.sqrt 1) ^ 2 + (1 - 1 / 2) * (1 - 2) ^ 2 :=
  nextVarianceRoot_error 1 2 (by norm_num) (by norm_num) (by norm_num) (by norm_num)

/-- One-step error against an approximate AdamW coordinate. The
adaptive term is controlled by a signed combination of numerator
and denominator errors, evaluated against the reference direction. -/
theorem scalar_adamw_surrogate_error (b₁ b₂ eps decay rate : ℝ)
    (s ref : ScalarState) (g gref E : ℝ)
    (hb : 0 ≤ b₁) (h₁ : b₁ < 1) (he : 0 < eps) :
    let d := nextBufferDenominator b₁ b₂ eps s.variance g s.clock
    let dref := nextBufferDenominator b₁ b₂ eps ref.variance gref ref.clock
    let mref := b₁ * ref.moment + (1 - b₁) * gref
    |b₁ * (s.moment - ref.moment) + (1 - b₁) * (g - gref) - (mref / dref) * (d - dref)| ≤ E →
    |(scalarNativeStep b₁ b₂ eps decay rate s g).parameter -
      (scalarNativeStep b₁ b₂ eps decay rate ref gref).parameter| ≤
      |1 - rate * decay| * |s.parameter - ref.parameter| + |rate| * E / d := by
  intro d dref mref herr
  have hd : 0 < d := next_buffer_denominator_pos _ _ _ _ _ _ hb h₁ he
  have hdr : 0 < dref := next_buffer_denominator_pos _ _ _ _ _ _ hb h₁ he
  let m := b₁ * s.moment + (1 - b₁) * g
  have hn : m - mref = b₁ * (s.moment - ref.moment) + (1 - b₁) * (g - gref) := by
    dsimp [m, mref]
    ring
  rw [← hn] at herr
  have hratio : m / d - mref / dref = (m - mref - (mref / dref) * (d - dref)) / d := by
    field_simp [hd.ne', hdr.ne']
    ring
  have hupdate :
      (scalarNativeStep b₁ b₂ eps decay rate s g).parameter -
          (scalarNativeStep b₁ b₂ eps decay rate ref gref).parameter =
        (1 - rate * decay) * (s.parameter - ref.parameter) - rate * (m / d - mref / dref) := by
    unfold scalarNativeStep
    rw [next_buffer_direction_denominator, next_buffer_direction_denominator]
    change (1 - rate * decay) * s.parameter - rate * (m / d) -
      ((1 - rate * decay) * ref.parameter - rate * (mref / dref)) = _
    ring
  rw [hupdate, hratio, mul_div_assoc]
  refine (abs_sub _ _).trans ?_
  simp only [abs_mul, abs_div, abs_of_pos hd]
  exact add_le_add le_rfl (mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right herr hd.le) (abs_nonneg _))

example :
    |(scalarNativeStep 0 0 1 0 1 (seededScalarState 0) 1).parameter -
        (scalarNativeStep 0 0 1 0 1 (seededScalarState 0) 0).parameter| ≤
      |1 - 1 * 0| * |(seededScalarState 0).parameter - (seededScalarState 0).parameter| +
        |1| * 1 / nextBufferDenominator 0 0 1 0 1 0 := by
  apply scalar_adamw_surrogate_error 0 0 1 0 1 _ _ 1 0 1 (by norm_num) (by norm_num) (by norm_num)
  norm_num [seededScalarState, nextBufferDenominator]

/-- Use a signed coherent projection onto the forecast's mean. This
allows changes in the remaining coherent directions when the projected
amplitude alone dominates an independently bounded residual. -/
theorem discovered_of_signed_projection (z forecast : X → C → ℝ) {lower upper : ℝ}
    (hpos : 0 < lower) (href : 0 < coherentEnergy forecast)
    (hproj : lower * Real.sqrt (coherentEnergy forecast) ≤ coherentOverlap forecast z)
    (hres : residualEnergy z ≤ upper) (hcross : upper ≤ lower ^ 2) :
    Discovered z := by
  have hs := pow_le_pow_left₀ (mul_nonneg hpos.le (Real.sqrt_nonneg _)) hproj 2
  rw [mul_pow, Real.sq_sqrt href.le] at hs
  have hc : coherentOverlap forecast z ^ 2 ≤ coherentEnergy forecast * coherentEnergy z :=
    Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (quotientMean forecast) (quotientMean z)
  have hlow : lower ^ 2 ≤ coherentEnergy z := by
    apply (mul_le_mul_iff_right₀ href).mp
    simpa only [mul_comm] using hs.trans hc
  exact ⟨(show 0 < lower ^ 2 by positivity).trans_le hlow, hres.trans (hcross.trans hlow)⟩

example : Discovered (fun _ _ : Fin 1 => (2 : ℝ)) := by
  apply discovered_of_signed_projection _ (fun _ _ => 1) (lower := 1) (upper := 0)
  all_goals norm_num [coherentEnergy, coherentOverlap, residualEnergy, quotientMean]

end

end Transformer.Grokking.FiniteRecovery.CapriNano
