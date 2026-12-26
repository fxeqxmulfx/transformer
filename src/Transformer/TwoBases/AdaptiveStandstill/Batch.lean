module

public import Transformer.TwoBases.AdaptiveStandstill.WindowTails

/-!
# The noise of a batch

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *The model*. A batch takes
the mean of the gradients of its windows. If each window adds `spread` times a draw, that mean has
the noise `spread / √batch` times `batchNoise`, the sum of the draws over `√batch`
(`mean_eq_batchNoise`).

* `isFreshNoise_batchNoise`: with windows drawn one after another, each with a draw that is fresh
  given all windows before it, `batchNoise` is a fresh noise given all batches before it.
* `hasFlatness_batchNoise`: its flatness is at most `4 + 3 * bound ^ 2 / batch`.
* `hasTail_batchNoise`: for slopes of at most `limit` its tail is `√(1 + limit * bound / (2 * √batch))`,
  nearly that of a normal draw when the batch is large. `HasTail.of_windows` hands on any other tail of a
  window. For all slopes at once the tail of a window does not get better with the batch.

That the draws are fresh is a hypothesis. Windows drawn without replacement, or a fixed cycle of
batches, are not fresh in this sense.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

open MeasureTheory

variable {Ω : Type*} {space : MeasurableSpace Ω}

/-- What has been seen before each batch, when the windows are seen one after another. -/
def everyBatch (seen : Filtration ℕ space) (batch : ℕ) : Filtration ℕ space where
  seq time := seen (time * batch)
  mono' _ _ order := seen.mono (Nat.mul_le_mul_right batch order)
  le' time := seen.le (time * batch)

/-- The sum of the draws of the windows of a batch, over the root of their number. -/
noncomputable def batchNoise (draw : ℕ → Ω → ℝ) (batch time : ℕ) (ω : Ω) : ℝ :=
  rowSum draw (time * batch) batch ω / √batch

omit space in
/-- **The mean over the batch** of `spread` times the draws is `spread / √batch` times its noise. -/
lemma mean_eq_batchNoise (draw : ℕ → Ω → ℝ) {batch : ℕ} (batch_pos : 0 < batch) (spread : ℝ)
    (time : ℕ) (ω : Ω) :
    (∑ window ∈ Finset.range batch, spread * draw (time * batch + window) ω) / batch =
      spread / √batch * batchNoise draw batch time ω := by
  have root : √(batch : ℝ) * √batch = batch := Real.mul_self_sqrt (Nat.cast_nonneg _)
  have root_pos : 0 < √(batch : ℝ) := Real.sqrt_pos.2 (Nat.cast_pos.2 batch_pos)
  rw [← Finset.mul_sum, batchNoise, rowSum, div_mul_div_comm, root]

variable {μ : Measure Ω} [IsProbabilityMeasure μ] {seen : Filtration ℕ space} {bound : ℝ}
  {draw : ℕ → Ω → ℝ} {batch : ℕ}

/-- A function whose mean over every event of the past is `value` has this mean given the past. -/
lemma condExp_eq_of_setIntegral {past : MeasurableSpace Ω} (within : past ≤ space)
    {function : Ω → ℝ} {value : ℝ} (integrable : Integrable function μ)
    (mean : ∀ event, MeasurableSet[past] event →
      ∫ ω in event, function ω ∂μ = value * μ.real event) :
    μ[function | past] =ᵐ[μ] fun _ => value := by
  refine (ae_eq_condExp_of_forall_setIntegral_eq within integrable
    (fun event _ _ => integrableOn_const (measure_ne_top μ event)) (fun event decided _ => ?_)
      aestronglyMeasurable_const).symm
  rw [mean event decided, setIntegral_const, smul_eq_mul, mul_comm]

/-- **The noise of the batches is fresh**, with the mean square `1`, if that of the windows is. -/
theorem isFreshNoise_batchNoise (fresh : IsFreshNoise μ seen bound draw) (batch_pos : 0 < batch) :
    IsFreshNoise μ (everyBatch seen batch) (√batch * bound) (batchNoise draw batch) := by
  have root_pos : 0 < √(batch : ℝ) := Real.sqrt_pos.2 (Nat.cast_pos.2 batch_pos)
  have root_sq : √(batch : ℝ) ^ 2 = batch := Real.sq_sqrt (Nat.cast_nonneg _)
  have abs_le : ∀ time ω, |batchNoise draw batch time ω| ≤ √batch * bound := fun time ω => by
    rw [batchNoise, abs_div, abs_of_pos root_pos, div_le_iff₀ root_pos]
    refine (fresh.abs_rowSum_le _ _ ω).trans_eq ?_
    rw [mul_right_comm, ← sq, root_sq]
  have measurable : ∀ time, StronglyMeasurable (batchNoise draw batch time) := fun time => by
    exact (fresh.rowSum_measurable (time * batch) batch).mul_const (√batch : ℝ)⁻¹
  have one_le : ∀ event : Set Ω, ∀ ω ∈ event, |(1 : ℝ)| ≤ 1 := fun _ _ _ => abs_one.le
  refine ⟨fun time => ?_, abs_le, fun time => ?_, fun time => ?_⟩
  · have known := (fresh.rowSum_known (time * batch) batch).mul_const (√batch : ℝ)⁻¹
    have later : (everyBatch seen batch) (time + 1) = seen (time * batch + batch) :=
      congrArg seen (Nat.add_one_mul time batch)
    rw [later]
    exact known
  · refine condExp_eq_of_setIntegral (value := 0) (seen.le _) (Integrable.of_bound
      (measurable time).aestronglyMeasurable _ (.of_forall (abs_le time))) fun event decided => ?_
    have mean := fresh.setIntegral_mul_rowSum decided stronglyMeasurable_const (one_le event) batch
    simp only [one_mul] at mean
    simp only [batchNoise]
    rw [integral_div, mean, zero_div, zero_mul]
  · refine condExp_eq_of_setIntegral (value := 1) (seen.le _) (Integrable.of_bound
      ((measurable time).pow 2).aestronglyMeasurable ((√batch * bound) ^ 2)
        (.of_forall fun ω => ?_)) fun event decided => ?_
    · rw [norm_pow]
      exact pow_le_pow_left₀ (norm_nonneg _) (abs_le time ω) 2
    · have mean := fresh.setIntegral_mul_rowSum_sq decided stronglyMeasurable_const (one_le event)
        batch
      simp only [one_mul, setIntegral_const, smul_eq_mul, mul_one] at mean
      simp only [batchNoise, div_pow]
      rw [integral_div, mean, root_sq, one_mul, mul_div_cancel_left₀ _
        (Nat.cast_pos.2 batch_pos).ne']

/-- **The flatness of a batch**: at most `4`, and what the windows leave of theirs. -/
theorem hasFlatness_batchNoise (fresh : IsFreshNoise μ seen bound draw) (batch_pos : 0 < batch) :
    HasFlatness μ (everyBatch seen batch) (4 + 3 * bound ^ 2 / batch) (batchNoise draw batch) := by
  intro time event factor most decided fixed nonneg small
  have count_pos : (0 : ℝ) < batch := Nat.cast_pos.2 batch_pos
  have root_fourth : √(batch : ℝ) ^ 4 = batch ^ 2 := by
    rw [show 4 = 2 * 2 from rfl, pow_mul, Real.sq_sqrt count_pos.le]
  have mean := fresh.setIntegral_mul_rowSum_fourth_le decided fixed small nonneg batch
  simp only [batchNoise, div_pow, ← mul_div_assoc]
  rw [integral_div, root_fourth, div_le_iff₀ (by positivity)]
  refine mean.trans_eq ?_
  field_simp

omit [IsProbabilityMeasure μ] in
/-- **The tail of a batch is that of its windows, for slopes that are larger by `√batch`.** -/
theorem HasTail.of_windows {limit tail : ℝ} (tails : HasTail μ seen (limit / √batch) tail draw)
    (fresh : IsFreshNoise μ seen bound draw) (batch_pos : 0 < batch) :
    HasTail μ (everyBatch seen batch) limit tail (batchNoise draw batch) := by
  intro time event factor slope most decided fixed nonneg small slope_fixed slope_small
  have count_pos : (0 : ℝ) < batch := Nat.cast_pos.2 batch_pos
  have root_pos : 0 < √(batch : ℝ) := Real.sqrt_pos.2 count_pos
  have root_sq : √(batch : ℝ) ^ 2 = batch := Real.sq_sqrt count_pos.le
  have mean := fresh.setIntegral_mul_exp_rowSum_le (slope := fun ω => slope ω * (√batch)⁻¹) tails
    decided fixed small nonneg (slope_fixed.mul_const _) (fun ω member => by
      rw [abs_mul, abs_of_pos (inv_pos.2 root_pos), div_eq_mul_inv]
      exact mul_le_mul_of_nonneg_right (slope_small ω member) (inv_pos.2 root_pos).le) batch
  have left : ∀ ω, slope ω * (√batch)⁻¹ * rowSum draw (time * batch) batch ω =
      slope ω * batchNoise draw batch time ω := fun ω => by
    rw [batchNoise, div_eq_mul_inv]
    ring
  have right : ∀ ω, (batch : ℝ) * ((slope ω * (√batch)⁻¹ * tail) ^ 2 / 2) =
      (slope ω * tail) ^ 2 / 2 := fun ω => by
    rw [mul_pow, mul_pow, inv_pow, root_sq]
    field_simp
  simp only [left, right] at mean
  exact mean

/-- **The noise of a large batch has nearly the tail of a normal draw**, for slopes of at most
`√batch / bound`, however far one window reaches. -/
theorem hasTail_batchNoise (fresh : IsFreshNoise μ seen bound draw) (batch_pos : 0 < batch)
    {limit : ℝ} (limit_nonneg : 0 ≤ limit) (small : limit * bound ≤ √batch) :
    HasTail μ (everyBatch seen batch) limit √(1 + limit * bound / (2 * √batch))
      (batchNoise draw batch) := by
  have root_pos : 0 < √(batch : ℝ) := Real.sqrt_pos.2 (Nat.cast_pos.2 batch_pos)
  have form : 1 + limit * bound / (2 * √batch) = 1 + limit / √batch * bound / 2 := by field_simp
  rw [form]
  refine (fresh.hasTail_of_small ?_ (by positivity)).of_windows fresh batch_pos
  rw [div_mul_eq_mul_div]
  exact (div_le_one root_pos).2 small

end Transformer.TwoBases.AdaptiveStandstill
