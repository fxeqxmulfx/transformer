module

public import Transformer.TwoBases.AdaptiveStandstill.Tails

/-!
# The sum of the draws of some windows in a row

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *The model*. The windows of
a batch are drawn one after another, and the draw of each is a fresh noise given all windows before
it. `rowSum draw first count` adds `count` of them up, from the window `first` on. For a number that
the windows before `first` have fixed, times

* the sum: the mean is `0` (`setIntegral_mul_rowSum`),
* its square: `count` times the mean of the number (`setIntegral_mul_rowSum_sq`).

`WindowTails` has the fourth power and the exponential.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

open MeasureTheory

variable {Ω : Type*} {space : MeasurableSpace Ω}

/-- The sum of the draws of `count` windows, from the window `first` on. -/
def rowSum (draw : ℕ → Ω → ℝ) (first count : ℕ) (ω : Ω) : ℝ :=
  ∑ window ∈ Finset.range count, draw (first + window) ω

omit space in
lemma rowSum_succ (draw : ℕ → Ω → ℝ) (first count : ℕ) (ω : Ω) :
    rowSum draw first (count + 1) ω = rowSum draw first count ω + draw (first + count) ω :=
  Finset.sum_range_succ _ _

variable {μ : Measure Ω} {seen : Filtration ℕ space} {bound : ℝ} {draw : ℕ → Ω → ℝ}
  {first count : ℕ} {event : Set Ω} {factor : Ω → ℝ} {most : ℝ}

namespace IsFreshNoise

variable (fresh : IsFreshNoise μ seen bound draw)

include fresh

lemma rowSum_known (first count : ℕ) :
    StronglyMeasurable[seen (first + count)] (rowSum draw first count) := by
  induction count with
  | zero =>
    have zero : rowSum draw first 0 = fun _ => 0 := funext fun ω => by simp [rowSum]
    rw [zero]
    exact stronglyMeasurable_const
  | succ count known =>
    rw [funext (rowSum_succ draw first count)]
    exact (known.mono (seen.mono (by omega))).add (fresh.known (first + count))

lemma rowSum_measurable (first count : ℕ) : StronglyMeasurable (rowSum draw first count) :=
  (fresh.rowSum_known first count).mono (seen.le _)

lemma abs_rowSum_le (first count : ℕ) (ω : Ω) : |rowSum draw first count ω| ≤ count * bound := by
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  refine (Finset.sum_le_card_nsmul _ _ bound fun window _ => fresh.abs_le _ ω).trans_eq ?_
  rw [Finset.card_range, nsmul_eq_mul]

/-- Such a product is itself fixed by the windows before `first + count`, and small. -/
lemma mul_rowSum_pow_known (fixed : StronglyMeasurable[seen first] factor) (count power : ℕ) :
    StronglyMeasurable[seen (first + count)]
      fun ω => factor ω * rowSum draw first count ω ^ power :=
  (fixed.mono (seen.mono (by omega))).mul ((fresh.rowSum_known first count).pow power)

lemma abs_mul_rowSum_pow_le (small : ∀ ω ∈ event, |factor ω| ≤ most) (count power : ℕ) :
    ∀ ω ∈ event, |factor ω * rowSum draw first count ω ^ power| ≤ most * (count * bound) ^ power :=
  fun ω member => by
    rw [abs_mul, abs_pow]
    exact mul_le_mul (small ω member) (pow_le_pow_left₀ (abs_nonneg _)
      (fresh.abs_rowSum_le first count ω) power) (by positivity)
        ((abs_nonneg _).trans (small ω member))

variable [IsProbabilityMeasure μ]

/-- A number that is fixed by the windows before `first`, times a power of the sum, is integrable. -/
lemma integrableOn_mul_rowSum_pow (decided : MeasurableSet[seen first] event)
    (fixed : StronglyMeasurable[seen first] factor) (small : ∀ ω ∈ event, |factor ω| ≤ most)
    (count power : ℕ) :
    IntegrableOn (fun ω => factor ω * rowSum draw first count ω ^ power) event μ :=
  integrableOn_of_abs_le ((fixed.mono (seen.le _)).mul
    ((fresh.rowSum_measurable first count).pow power)) (seen.le _ _ decided)
      (most := most * (count * bound) ^ power) fun ω member => by
        rw [abs_mul, abs_pow]
        exact mul_le_mul (small ω member) (pow_le_pow_left₀ (abs_nonneg _)
          (fresh.abs_rowSum_le first count ω) power) (by positivity)
            ((abs_nonneg _).trans (small ω member))

/-- The same with a power of the next draw. -/
lemma integrableOn_mul_rowSum_pow_mul (decided : MeasurableSet[seen first] event)
    (fixed : StronglyMeasurable[seen first] factor) (small : ∀ ω ∈ event, |factor ω| ≤ most)
    (count power other : ℕ) :
    IntegrableOn (fun ω => factor ω * rowSum draw first count ω ^ power *
      draw (first + count) ω ^ other) event μ :=
  integrableOn_of_abs_le (((fixed.mono (seen.le _)).mul
    ((fresh.rowSum_measurable first count).pow power)).mul
      ((fresh.measurable (first + count)).pow other)) (seen.le _ _ decided)
      (most := most * (count * bound) ^ power * bound ^ other) fun ω member => by
        rw [abs_mul, abs_pow (draw (first + count) ω)]
        have limited := fresh.abs_mul_rowSum_pow_le (first := first) small count power ω member
        exact mul_le_mul limited (pow_le_pow_left₀ (abs_nonneg _) (fresh.abs_le _ ω) other)
          (by positivity) ((abs_nonneg _).trans limited)

/-- **The sum has no mean.** -/
lemma setIntegral_mul_rowSum (decided : MeasurableSet[seen first] event)
    (fixed : StronglyMeasurable[seen first] factor) (small : ∀ ω ∈ event, |factor ω| ≤ most)
    (count : ℕ) : ∫ ω in event, factor ω * rowSum draw first count ω ∂μ = 0 := by
  induction count with
  | zero => simp [rowSum]
  | succ count previous =>
    have old := fresh.integrableOn_mul_rowSum_pow decided fixed small count 1
    have new := fresh.integrableOn_mul_rowSum_pow_mul decided fixed small count 0 1
    have mean := fresh.setIntegral_mul (time := first + count) (seen.mono (by omega) _ decided)
      (fixed.mono (seen.mono (by omega))) small
    simp only [pow_one, pow_zero, mul_one] at old new
    simp only [rowSum_succ, mul_add]
    rw [integral_add old new, previous, mean, add_zero]

/-- **The mean of its square is the number of the windows.** -/
lemma setIntegral_mul_rowSum_sq (decided : MeasurableSet[seen first] event)
    (fixed : StronglyMeasurable[seen first] factor) (small : ∀ ω ∈ event, |factor ω| ≤ most)
    (count : ℕ) : ∫ ω in event, factor ω * rowSum draw first count ω ^ 2 ∂μ =
      count * ∫ ω in event, factor ω ∂μ := by
  induction count with
  | zero => simp [rowSum]
  | succ count previous =>
    have later := seen.mono (show first ≤ first + count by omega) _ decided
    have old := fresh.integrableOn_mul_rowSum_pow decided fixed small count 2
    have cross := fresh.integrableOn_mul_rowSum_pow_mul decided fixed small count 1 1
    have new := fresh.integrableOn_mul_rowSum_pow_mul decided fixed small count 0 2
    have mean := fresh.setIntegral_mul later (fresh.mul_rowSum_pow_known fixed count 1)
      (fresh.abs_mul_rowSum_pow_le small count 1)
    have mean_square := fresh.setIntegral_mul_sq (time := first + count) later
      (fixed.mono (seen.mono (by omega))) small
    simp only [pow_one, pow_zero, mul_one] at cross new mean
    have both : IntegrableOn (fun ω => factor ω * rowSum draw first count ω ^ 2 +
        2 * (factor ω * rowSum draw first count ω * draw (first + count) ω)) event μ :=
      old.add (cross.const_mul 2)
    have form : (fun ω => factor ω * rowSum draw first (count + 1) ω ^ 2) = fun ω =>
        factor ω * rowSum draw first count ω ^ 2 +
          2 * (factor ω * rowSum draw first count ω * draw (first + count) ω) +
            factor ω * draw (first + count) ω ^ 2 := funext fun ω => by
      rw [rowSum_succ]
      ring
    rw [form, integral_add both new, integral_add old (cross.const_mul 2), integral_const_mul,
      previous, mean, mean_square]
    push_cast
    ring

end IsFreshNoise

end Transformer.TwoBases.AdaptiveStandstill
