module

public import Mathlib.Analysis.Calculus.DerivativeTest
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersCurvature
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersSecondOrder

/-!
# The slope and the second-order form of a loss from bounds along a line

Source: `review/flat_spectrum.md`, items WD13 and WD17, for the second-order form. The statements are
not there.

For a network the second derivative of the loss is long to write down, and a bound along a line is
often at hand: the cross-entropy lies below a quadratic. This is enough.

* `sum_lossField_mul_eq`: a loss that is `value + time · slope` up to `room · time²` along a line has
  the slope `slope` there, and that is the sum of the gradient against the direction.
* `sum_fderiv_lossField_mul_le`: a loss that is at most
  `value + time · slope + time² · bend + room · |time|³` along a line has a second derivative of at
  most `2 · bend` there.
* `slope_eq_and_form_eq`: two losses, perhaps of different weights, that agree up to the third order
  along two lines have the same slope and the same second derivative there.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits

open Filter Topology
open Transformer.Grokking.Protocol.AdamConvergence

variable {ι : Type*} [Fintype ι] {loss : EuclideanSpace ℝ ι → ℝ}

/-- The derivative of a loss along a line, by the gradient field. -/
theorem hasDerivAt_loss_line (smooth : Differentiable ℝ loss) (point direction : ι → ℝ) (time : ℝ) :
    HasDerivAt (fun time : ℝ => loss (WithLp.toLp 2 (point + time • direction)))
      (∑ place, lossField loss (point + time • direction) place * direction place) time := by
  have line : HasDerivAt (fun time : ℝ => point + time • direction) direction time := by
    simpa using ((hasDerivAt_id time).smul_const direction).const_add point
  have lifted : HasDerivAt (fun time : ℝ => WithLp.toLp 2 (point + time • direction))
      (WithLp.toLp 2 direction : EuclideanSpace ℝ ι) time :=
    (PiLp.continuousLinearEquiv 2 ℝ fun _ : ι => ℝ).symm.toContinuousLinearMap.hasFDerivAt
      |>.comp_hasDerivAt time line
  refine ((smooth (WithLp.toLp 2 (point + time •
    direction))).hasGradientAt.hasFDerivAt.comp_hasDerivAt time lifted).congr_deriv ?_
  rw [InnerProductSpace.toDual_apply_apply, PiLp.inner_apply]
  simp [lossField, mul_comm]

/-- The derivative of the slope along a line, by the derivative of the gradient field. -/
theorem hasDerivAt_slope_line (smooth : ContDiff ℝ 1 (lossField loss)) (point direction : ι → ℝ) :
    HasDerivAt (fun time : ℝ =>
        ∑ place, lossField loss (point + time • direction) place * direction place)
      (∑ place, fderiv ℝ (lossField loss) point direction place * direction place) 0 := by
  have line : HasDerivAt (fun time : ℝ => point + time • direction) direction 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const direction).const_add point
  have derivative : HasFDerivAt (lossField loss) (fderiv ℝ (lossField loss) point)
      (point + (0 : ℝ) • direction) := by
    rw [zero_smul, add_zero]
    exact (smooth.differentiable one_ne_zero point).hasFDerivAt
  exact HasDerivAt.fun_sum fun place _ =>
    ((hasDerivAt_pi.1 (derivative.comp_hasDerivAt 0 line)) place).mul_const _

/-- **The gradient against a direction, from a bound along the line.** -/
theorem sum_lossField_mul_eq (smooth : Differentiable ℝ loss) (point direction : ι → ℝ)
    {slope room : ℝ} (bound : ∀ time : ℝ, |time| ≤ 1 →
      |loss (WithLp.toLp 2 (point + time • direction)) - loss (WithLp.toLp 2 point) - time * slope| ≤
        room * time ^ 2) :
    ∑ place, lossField loss point place * direction place = slope := by
  have first := hasDerivAt_loss_line smooth point direction 0
  have second : HasDerivAt (fun time : ℝ => loss (WithLp.toLp 2 (point + time • direction))) slope
      0 := by
    rw [hasDerivAt_iff_isLittleO]
    have quadratic : (fun time : ℝ => loss (WithLp.toLp 2 (point + time • direction)) -
        loss (WithLp.toLp 2 (point + (0 : ℝ) • direction)) - (time - 0) • slope) =O[𝓝 0]
          fun time => time ^ 2 := by
      refine Asymptotics.IsBigO.of_bound room ?_
      filter_upwards [Metric.ball_mem_nhds (0 : ℝ) one_pos] with time near
      rw [zero_smul, add_zero, sub_zero, smul_eq_mul, Real.norm_eq_abs, Real.norm_eq_abs, abs_sq]
      exact bound time (by simpa using (mem_ball_zero_iff.1 near).le)
    refine quadratic.trans_isLittleO ?_
    simpa using Asymptotics.isLittleO_pow_id (𝕜 := ℝ) one_lt_two
  rw [zero_smul, add_zero] at first
  exact first.unique second

/-- **A second derivative is at most twice a bound on the bending.** -/
theorem second_le_of_bound {value slope : ℝ → ℝ} {curvature bend room : ℝ}
    (first : ∀ time, HasDerivAt value (slope time) time) (second : HasDerivAt slope curvature 0)
    (bound : ∀ time : ℝ, |time| ≤ 1 →
      value time ≤ value 0 + time * slope 0 + time ^ 2 * bend + room * |time| ^ 3) :
    curvature ≤ 2 * bend := by
  by_contra! steeper
  obtain ⟨between, above, below⟩ := exists_between steeper
  set excess : ℝ → ℝ := fun time =>
    value time - value 0 - time * slope 0 - time ^ 2 * (between / 2) with excess_def
  have along (time : ℝ) : HasDerivAt excess (slope time - slope 0 - time * between) time := by
    refine ((((first time).sub_const _).sub ((hasDerivAt_id time).mul_const (slope 0))).sub
      (((hasDerivAt_id time).pow 2).mul_const (between / 2))).congr_deriv ?_
    simp only [id, Nat.cast_ofNat]
    ring
  have derivative : deriv excess = fun time => slope time - slope 0 - time * between :=
    funext fun time => (along time).deriv
  have twice : HasDerivAt (deriv excess) (curvature - between) 0 := by
    rw [derivative]
    refine ((second.sub_const _).sub ((hasDerivAt_id (0 : ℝ)).mul_const between)).congr_deriv ?_
    ring
  have least : IsLocalMin excess 0 := by
    refine isLocalMin_of_deriv_deriv_pos ?_ ?_ (along 0).continuousAt
    · rw [twice.deriv]
      linarith
    · rw [derivative]
      simp
  have start : excess 0 = 0 := by simp [excess_def]
  have limit : Tendsto (fun time : ℝ => room * time) (𝓝[>] 0) (𝓝 0) := by
    have continuous : Continuous fun time : ℝ => room * time := by fun_prop
    have near := (continuous.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Set.Ioi 0))
    simpa using near
  have inside : ∀ᶠ time : ℝ in 𝓝[>] 0, time < 1 :=
    nhdsWithin_le_nhds (eventually_lt_nhds one_pos)
  obtain ⟨time, ⟨⟨small, positive⟩, upper⟩, lower⟩ :=
    (((limit.eventually_lt_const (by linarith : (0 : ℝ) < between / 2 - bend)).and
      self_mem_nhdsWithin).and inside).and (nhdsWithin_le_nhds least) |>.exists
  have positive' : 0 < time := positive
  have most := bound time (by rw [abs_of_pos positive']; exact upper.le)
  rw [abs_of_pos positive'] at most
  replace lower : excess 0 ≤ excess time := lower
  rw [start] at lower
  have nonneg : 0 ≤ time ^ 2 * (bend + room * time - between / 2) := by
    simp only [excess_def] at lower
    nlinarith
  have negative : time ^ 2 * (bend + room * time - between / 2) < 0 :=
    mul_neg_of_pos_of_neg (by positivity) (by linarith)
  linarith

/-- **The second-order form of a loss, from a bound along the line.** -/
theorem sum_fderiv_lossField_mul_le (analytic : ∀ point, AnalyticAt ℝ loss point)
    (point direction : ι → ℝ) {bend room : ℝ} (bound : ∀ time : ℝ, |time| ≤ 1 →
      loss (WithLp.toLp 2 (point + time • direction)) ≤ loss (WithLp.toLp 2 point) +
        time * ∑ place, lossField loss point place * direction place + time ^ 2 * bend +
          room * |time| ^ 3) :
    ∑ place, fderiv ℝ (lossField loss) point direction place * direction place ≤ 2 * bend :=
  second_le_of_bound (room := room) (hasDerivAt_loss_line (fun other =>
    (analytic other).differentiableAt) point direction)
      (hasDerivAt_slope_line (contDiff_lossField analytic) point direction) fun time time_le => by
        simpa using bound time time_le

/-- **Two losses that agree up to the third order along two lines have one slope and one second-order
form there.** The losses may have different weights. -/
theorem slope_eq_and_form_eq {κ : Type*} [Fintype κ] {other : EuclideanSpace ℝ κ → ℝ}
    (analytic : ∀ point, AnalyticAt ℝ loss point) (analytic' : ∀ point, AnalyticAt ℝ other point)
    (point direction : ι → ℝ) (point' direction' : κ → ℝ) {room : ℝ}
    (close : ∀ time : ℝ, |time| ≤ 1 → |loss (WithLp.toLp 2 (point + time • direction)) -
      other (WithLp.toLp 2 (point' + time • direction'))| ≤ room * |time| ^ 3) :
    ∑ place, lossField loss point place * direction place =
        ∑ place, lossField other point' place * direction' place ∧
      ∑ place, fderiv ℝ (lossField loss) point direction place * direction place =
        ∑ place, fderiv ℝ (lossField other) point' direction' place * direction' place := by
  have first (time : ℝ) := (hasDerivAt_loss_line (fun other =>
    (analytic other).differentiableAt) point direction time).sub (hasDerivAt_loss_line (fun other =>
      (analytic' other).differentiableAt) point' direction' time)
  have second := (hasDerivAt_slope_line (contDiff_lossField analytic) point direction).sub
    (hasDerivAt_slope_line (contDiff_lossField analytic') point' direction')
  have start : loss (WithLp.toLp 2 (point + (0 : ℝ) • direction)) -
      other (WithLp.toLp 2 (point' + (0 : ℝ) • direction')) = 0 := by
    have := close 0 (by simp)
    simpa using this
  have flat := (first 0).unique (show HasDerivAt _ (0 : ℝ) 0 by
    rw [hasDerivAt_iff_isLittleO]
    have cubic : (fun time : ℝ => ((fun time : ℝ => loss (WithLp.toLp 2 (point + time • direction))) -
        fun time : ℝ => other (WithLp.toLp 2 (point' + time • direction'))) time -
          ((fun time : ℝ => loss (WithLp.toLp 2 (point + time • direction))) -
            fun time : ℝ => other (WithLp.toLp 2 (point' + time • direction'))) 0 -
              (time - 0) • (0 : ℝ)) =O[𝓝 0] fun time => time ^ 3 := by
      refine Asymptotics.IsBigO.of_bound room ?_
      filter_upwards [Metric.ball_mem_nhds (0 : ℝ) one_pos] with time near
      simp only [Pi.sub_apply, start, smul_zero, sub_zero, Real.norm_eq_abs, abs_pow]
      exact close time (by simpa using (mem_ball_zero_iff.1 near).le)
    refine cubic.trans_isLittleO ?_
    simpa using Asymptotics.isLittleO_pow_id (𝕜 := ℝ) (by norm_num : 1 < 3))
  refine ⟨by simpa [sub_eq_zero] using flat, le_antisymm ?_ ?_⟩
  · have upper := second_le_of_bound (bend := 0) (room := room) first second fun time time_le => by
      simp only [Pi.sub_apply, start, flat]
      have := (abs_le.1 (close time time_le)).2
      linarith
    linarith
  · have upper := second_le_of_bound (bend := 0) (room := room) (fun time => (first time).neg)
      second.neg fun time time_le => by
        simp only [Pi.neg_apply, Pi.sub_apply, start, flat]
        have := (abs_le.1 (close time time_le)).1
        linarith
    linarith

/-- The loss `(x₀ x₁ - 1)²` against itself, and its slope at `(1, 2)` along the first weight. -/
example := slope_eq_and_form_eq (room := 0) analyticAt_product_loss analyticAt_product_loss ![1, 2]
  ![1, 0] ![1, 2] ![1, 0] fun time _ => by simp

end Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits
