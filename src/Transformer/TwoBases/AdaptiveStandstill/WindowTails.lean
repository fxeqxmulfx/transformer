module

public import Transformer.TwoBases.AdaptiveStandstill.Windows

/-!
# How seldom the sum of some windows is large

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *The model*. For the
`rowSum` of `Windows`, and a number that the windows before it have fixed, times

* its fourth power: the mean is at most `4 * count ^ 2 + 3 * bound ^ 2 * count` times that of the
  number (`setIntegral_mul_rowSum_fourth_le`). For normal draws the factor is `3 * count ^ 2`,
* an exponential of it: at most `exp (count * (slope * tail) ^ 2 / 2)`, where `tail` is that of one
  window (`setIntegral_mul_exp_rowSum_le`).
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

open MeasureTheory

variable {Ω : Type*} {space : MeasurableSpace Ω} {μ : Measure Ω} {seen : Filtration ℕ space}
  {bound : ℝ} {draw : ℕ → Ω → ℝ} {first count : ℕ} {event : Set Ω} {factor : Ω → ℝ} {most : ℝ}

namespace IsFreshNoise

variable [IsProbabilityMeasure μ] (fresh : IsFreshNoise μ seen bound draw)

include fresh

/-- **The mean of its fourth power** is not much more than for normal draws. -/
lemma setIntegral_mul_rowSum_fourth_le (decided : MeasurableSet[seen first] event)
    (fixed : StronglyMeasurable[seen first] factor) (small : ∀ ω ∈ event, |factor ω| ≤ most)
    (nonneg : ∀ ω, 0 ≤ factor ω) (count : ℕ) :
    ∫ ω in event, factor ω * rowSum draw first count ω ^ 4 ∂μ ≤
      (4 * count ^ 2 + 3 * bound ^ 2 * count) * ∫ ω in event, factor ω ∂μ := by
  induction count with
  | zero => simp [rowSum]
  | succ count previous =>
    have later := seen.mono (show first ≤ first + count by omega) _ decided
    have old := fresh.integrableOn_mul_rowSum_pow decided fixed small count 4
    have cross := fresh.integrableOn_mul_rowSum_pow_mul decided fixed small count 3 1
    have square := fresh.integrableOn_mul_rowSum_pow_mul decided fixed small count 2 2
    have new := fresh.integrableOn_mul_rowSum_pow_mul decided fixed small count 0 2
    have mean := fresh.setIntegral_mul later (fresh.mul_rowSum_pow_known fixed count 3)
      (fresh.abs_mul_rowSum_pow_le small count 3)
    have mean_square := fresh.setIntegral_mul_sq (time := first + count) later
      (fixed.mono (seen.mono (by omega))) small
    have mean_both := fresh.setIntegral_mul_sq later (fresh.mul_rowSum_pow_known fixed count 2)
      (fresh.abs_mul_rowSum_pow_le small count 2)
    rw [fresh.setIntegral_mul_rowSum_sq decided fixed small count] at mean_both
    simp only [pow_one, pow_zero, mul_one] at cross new
    have two : IntegrableOn (fun ω => factor ω * rowSum draw first count ω ^ 4 +
        4 * (factor ω * rowSum draw first count ω ^ 3 * draw (first + count) ω)) event μ :=
      old.add (cross.const_mul 4)
    have three : IntegrableOn (fun ω => factor ω * rowSum draw first count ω ^ 4 +
        4 * (factor ω * rowSum draw first count ω ^ 3 * draw (first + count) ω) +
          8 * (factor ω * rowSum draw first count ω ^ 2 * draw (first + count) ω ^ 2)) event μ :=
      two.add (square.const_mul 8)
    calc ∫ ω in event, factor ω * rowSum draw first (count + 1) ω ^ 4 ∂μ
        ≤ ∫ ω in event, (factor ω * rowSum draw first count ω ^ 4 +
            4 * (factor ω * rowSum draw first count ω ^ 3 * draw (first + count) ω) +
              8 * (factor ω * rowSum draw first count ω ^ 2 * draw (first + count) ω ^ 2) +
                3 * bound ^ 2 * (factor ω * draw (first + count) ω ^ 2)) ∂μ := by
          refine integral_mono_of_nonneg (.of_forall fun ω => mul_nonneg (nonneg ω)
            (by positivity)) (three.add (new.const_mul _)) (.of_forall fun ω => ?_)
          have limited := mul_le_mul_of_nonneg_right (fresh.sq_le (first + count) ω)
            (sq_nonneg (draw (first + count) ω))
          have parabola : rowSum draw first (count + 1) ω ^ 4 ≤ rowSum draw first count ω ^ 4 +
              4 * (rowSum draw first count ω ^ 3 * draw (first + count) ω) +
                8 * (rowSum draw first count ω ^ 2 * draw (first + count) ω ^ 2) +
                  3 * bound ^ 2 * draw (first + count) ω ^ 2 := by
            rw [rowSum_succ]
            nlinarith [mul_nonneg (sq_nonneg (draw (first + count) ω))
              (sq_nonneg (rowSum draw first count ω - draw (first + count) ω))]
          have scaled := mul_le_mul_of_nonneg_left parabola (nonneg ω)
          dsimp only
          linarith
      _ = ∫ ω in event, factor ω * rowSum draw first count ω ^ 4 ∂μ +
            (8 * count + 3 * bound ^ 2) * ∫ ω in event, factor ω ∂μ := by
          rw [integral_add three (new.const_mul _), integral_add two (square.const_mul 8),
            integral_add old (cross.const_mul 4), integral_const_mul, integral_const_mul,
            integral_const_mul, mean, mean_square, mean_both]
          ring
      _ ≤ _ := by
          have whole : 0 ≤ ∫ ω in event, factor ω ∂μ := integral_nonneg nonneg
          push_cast
          nlinarith

omit [IsProbabilityMeasure μ] in
/-- **The mean of an exponential of it**: if each window has the tail `tail`, that of a normal draw of
the variance `count * tail ^ 2` at most. -/
lemma setIntegral_mul_exp_rowSum_le {slope : Ω → ℝ} {limit tail : ℝ}
    (tails : HasTail μ seen limit tail draw)
    (decided : MeasurableSet[seen first] event) (fixed : StronglyMeasurable[seen first] factor)
    (small : ∀ ω ∈ event, |factor ω| ≤ most) (nonneg : ∀ ω, 0 ≤ factor ω)
    (slope_fixed : StronglyMeasurable[seen first] slope)
    (slope_small : ∀ ω ∈ event, |slope ω| ≤ limit) (count : ℕ) :
    ∫ ω in event, factor ω * Real.exp (slope ω * rowSum draw first count ω) ∂μ ≤
      ∫ ω in event, factor ω * Real.exp (count * ((slope ω * tail) ^ 2 / 2)) ∂μ := by
  induction count generalizing factor most with
  | zero => simp [rowSum]
  | succ count previous =>
    have later := seen.mono (show first ≤ first + count by omega) _ decided
    have slope_later := slope_fixed.mono (seen.mono (show first ≤ first + count by omega))
    -- The sum of the first `count` windows goes into the factor of the next one.
    have exponential : StronglyMeasurable[seen (first + count)]
        fun ω => factor ω * Real.exp (slope ω * rowSum draw first count ω) :=
      (fixed.mono (seen.mono (by omega))).mul (Real.continuous_exp.comp_stronglyMeasurable
        (slope_later.mul (fresh.rowSum_known first count)))
    have exponential_le : ∀ ω ∈ event,
        |factor ω * Real.exp (slope ω * rowSum draw first count ω)| ≤
          most * Real.exp (limit * (count * bound)) := fun ω member => by
      rw [abs_mul, Real.abs_exp]
      refine mul_le_mul (small ω member) (Real.exp_le_exp.2 ((le_abs_self _).trans ?_))
        (Real.exp_pos _).le ((abs_nonneg _).trans (small ω member))
      rw [abs_mul]
      exact mul_le_mul (slope_small ω member) (fresh.abs_rowSum_le first count ω) (abs_nonneg _)
        ((abs_nonneg _).trans (slope_small ω member))
    have next := tails (first + count) _ _ _ _ later exponential
      (fun ω => mul_nonneg (nonneg ω) (Real.exp_pos _).le) exponential_le slope_later slope_small
    have grown : StronglyMeasurable[seen first]
        fun ω => factor ω * Real.exp ((slope ω * tail) ^ 2 / 2) :=
      fixed.mul ((Real.continuous_exp.comp ((continuous_pow 2).div_const 2)
        ).comp_stronglyMeasurable (slope_fixed.mul_const tail))
    have rest := previous grown (most := most * Real.exp ((limit * |tail|) ^ 2 / 2))
      (fun ω member => by
        rw [abs_mul, Real.abs_exp]
        refine mul_le_mul (small ω member) (Real.exp_le_exp.2 ?_) (Real.exp_pos _).le
          ((abs_nonneg _).trans (small ω member))
        rw [← sq_abs, abs_mul]
        have limited := slope_small ω member
        gcongr) fun ω => mul_nonneg (nonneg ω) (Real.exp_pos _).le
    calc ∫ ω in event, factor ω * Real.exp (slope ω * rowSum draw first (count + 1) ω) ∂μ
        = ∫ ω in event, factor ω * Real.exp (slope ω * rowSum draw first count ω) *
            Real.exp (slope ω * draw (first + count) ω) ∂μ := by
          congr 1
          funext ω
          rw [rowSum_succ, mul_add, Real.exp_add, mul_assoc]
      _ ≤ _ := next
      _ = ∫ ω in event, factor ω * Real.exp ((slope ω * tail) ^ 2 / 2) *
            Real.exp (slope ω * rowSum draw first count ω) ∂μ := by
          congr 1
          funext ω
          ring
      _ ≤ _ := rest
      _ = _ := by
          congr 1
          funext ω
          rw [mul_assoc, ← Real.exp_add]
          congr 2
          push_cast
          ring

end IsFreshNoise

end Transformer.TwoBases.AdaptiveStandstill
