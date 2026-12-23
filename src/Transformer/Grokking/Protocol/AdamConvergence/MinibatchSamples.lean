module

public import Transformer.Grokking.Protocol.AdamConvergence.MinibatchDraws

/-!
# AdamW on batches of independent samples: at a limit every sample has the same gradient

Source: `experiments/capri_milli_v2/capri_milli_v2.cu`, `triple_windows` (an update draws `size`
windows with replacement), `finish_backward` (the gradient of the LeRoPE offsets is divided by the
larger of `1` and its norm) and `Layout` (the offsets are not decayed); `partialAdamW_converges`,
target T7.

The gradient of a batch is the mean of the gradients `slopes question` of its samples, with this cap
on the coordinates in `offsets` (`batchField`). The draws of all windows are independent with one
law `ν`, a model of the program's generator. A batch may consist of one question `size` times, so
`MinibatchDraws` applies to every question by itself. For almost every sequence of draws, and for
all constants of T7, all rates that tend to a rate other than `0`, all decays and all starts at
once, if the run converges then at its limit

* every question of positive probability solves the limit equation of AdamW alone
  (`ae_sample_balance`), so all of them have the same gradient, and the gradient of every one is `0`
  in every coordinate without decay (`ae_sample_slopes_eq`).

This is far more than T7 asks of its limit, and most losses have no such point: `MinibatchFullBatch`
has two parabolas on which the run diverges almost surely, and `MinibatchReadout` the consequence
for a classifier. Nothing here says that a run converges.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology MeasureTheory

variable {ι sample : Type*} [Fintype ι]

/-- The gradient that Capri-Milli's program hands to AdamW: the coordinates in `offsets` are divided
by the larger of `1` and their common Euclidean norm. -/
noncomputable def cappedSlope (offsets : ι → Bool) (slope : ι → ℝ) (coordinate : ι) : ℝ :=
  if offsets coordinate then
    slope coordinate / max 1 √(∑ other, if offsets other then slope other ^ 2 else 0)
  else slope coordinate

/-- The field of a batch: the mean of the gradients of its samples, capped on `offsets`. -/
noncomputable def batchField {size : ℕ} (offsets : ι → Bool) (slopes : sample → (ι → ℝ) → ι → ℝ)
    (draw : Fin size → sample) (point : ι → ℝ) : ι → ℝ :=
  cappedSlope offsets fun coordinate => (∑ slot, slopes (draw slot) point coordinate) / size

/-- A batch that repeats one question has the capped gradient of this question. -/
lemma batchField_const {size : ℕ} (size_pos : 0 < size) (offsets : ι → Bool)
    (slopes : sample → (ι → ℝ) → ι → ℝ) (question : sample) (point : ι → ℝ) :
    batchField offsets slopes (fun _ : Fin size => question) point =
      cappedSlope offsets (slopes question point) := by
  have size_ne : (size : ℝ) ≠ 0 := Nat.cast_ne_zero.2 size_pos.ne'
  refine congrArg (cappedSlope offsets) (funext fun coordinate => ?_)
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
    mul_div_cancel_left₀ _ size_ne]

/-- The field of a batch is continuous where the gradients of the samples are. -/
lemma continuousAt_batchField {size : ℕ} {offsets : ι → Bool} {slopes : sample → (ι → ℝ) → ι → ℝ}
    {limit : ι → ℝ} (continuous : ∀ question coordinate,
      ContinuousAt (fun point => slopes question point coordinate) limit)
    (draw : Fin size → sample) (coordinate : ι) :
    ContinuousAt (fun point => batchField offsets slopes draw point coordinate) limit := by
  have mean : ∀ coordinate, ContinuousAt (fun point =>
      (∑ slot, slopes (draw slot) point coordinate) / size) limit := fun coordinate =>
    (tendsto_finsetSum _ fun slot _ => continuous (draw slot) coordinate).div_const _
  simp only [batchField, cappedSlope]
  split_ifs with offset
  · refine (mean coordinate).div (continuousAt_const.max (Real.continuous_sqrt.continuousAt.comp
      (tendsto_finsetSum _ fun other _ => ?_))) (lt_max_of_lt_left one_pos).ne'
    rcases member : offsets other with _ | _
    · simp only [Bool.false_eq_true, ite_false]
      exact tendsto_const_nhds
    · simp only [ite_true]
      exact (mean other).tendsto.pow 2
  · exact mean coordinate

variable [Fintype sample] [MeasurableSpace sample] [MeasurableSingletonClass sample]

/-- **Independent samples: a limit is stationary for every question by itself**, for almost every
sequence of draws and all constants, rates, decays and starts at once. -/
theorem ae_sample_balance (law : Measure sample) [IsProbabilityMeasure law] {size : ℕ}
    (size_pos : 0 < size) (offsets : ι → Bool) (slopes : sample → (ι → ℝ) → ι → ℝ) :
    ∀ᵐ draws ∂Measure.infinitePi fun _ : ℕ => Measure.pi fun _ : Fin size => law,
      ∀ (hyper : Hyper) (rates : ℕ → ℝ) (decays : ι → ℝ) (path : ℕ → ι → ℝ) (limit : ι → ℝ),
      hyper.Regular → Tendsto rates atTop (𝓝 hyper.rate) →
      (∀ coordinate, offsets coordinate → decays coordinate = 0) →
      IsMinibatchPath rates decays hyper.beta1 hyper.beta2 hyper.eps
        (fun update => batchField offsets slopes (draws update)) path →
      Tendsto path atTop (𝓝 limit) →
      (∀ question coordinate, ContinuousAt (fun point => slopes question point coordinate) limit) →
      ∀ question, law {question} ≠ 0 → ∀ coordinate, decays coordinate * limit coordinate =
        -(slopes question limit coordinate / (|slopes question limit coordinate| + hyper.eps)) := by
  filter_upwards [ae_decay_mul_eq_of_tendsto (Measure.pi fun _ : Fin size => law)
    (batchField offsets slopes)] with draws balance hyper rates decays path limit regular
    rates_tendsto undecayed run converges continuous question possible coordinate
  have repeated : (Measure.pi fun _ : Fin size => law) {fun _ => question} ≠ 0 := by
    rw [Measure.pi_singleton]
    exact Finset.prod_ne_zero_iff.2 fun _ _ => possible
  have equation := balance hyper rates decays path limit regular rates_tendsto run converges
    (continuousAt_batchField continuous) _ repeated coordinate
  rw [batchField_const size_pos] at equation
  by_cases offset : offsets coordinate
  · have positive := regular.2.2.2.2.2
    rw [undecayed coordinate offset, zero_mul, eq_comm, neg_eq_zero, cappedSlope, ite_eq_left
      offset, div_eq_zero_iff, div_eq_zero_iff] at equation
    have zero := (equation.resolve_right (add_pos_of_nonneg_of_pos (abs_nonneg _) positive).ne'
      ).resolve_right (lt_max_of_lt_left one_pos).ne'
    rw [undecayed coordinate offset, zero, zero_mul, zero_div, neg_zero]
  · rwa [cappedSlope, ite_eq_right offset] at equation

/-- **Independent samples: at a limit all questions have the same gradient**, and it is `0` in the
coordinates without decay. -/
theorem ae_sample_slopes_eq (law : Measure sample) [IsProbabilityMeasure law] {size : ℕ}
    (size_pos : 0 < size) (offsets : ι → Bool) (slopes : sample → (ι → ℝ) → ι → ℝ) :
    ∀ᵐ draws ∂Measure.infinitePi fun _ : ℕ => Measure.pi fun _ : Fin size => law,
      ∀ (hyper : Hyper) (rates : ℕ → ℝ) (decays : ι → ℝ) (path : ℕ → ι → ℝ) (limit : ι → ℝ),
      hyper.Regular → Tendsto rates atTop (𝓝 hyper.rate) →
      (∀ coordinate, offsets coordinate → decays coordinate = 0) →
      IsMinibatchPath rates decays hyper.beta1 hyper.beta2 hyper.eps
        (fun update => batchField offsets slopes (draws update)) path →
      Tendsto path atTop (𝓝 limit) →
      (∀ question coordinate, ContinuousAt (fun point => slopes question point coordinate) limit) →
      (∀ first second, law {first} ≠ 0 → law {second} ≠ 0 →
        slopes first limit = slopes second limit) ∧
      ∀ question, law {question} ≠ 0 → ∀ coordinate, decays coordinate = 0 →
        slopes question limit coordinate = 0 := by
  filter_upwards [ae_sample_balance law size_pos offsets slopes] with draws balance hyper rates
    decays path limit regular rates_tendsto undecayed run converges continuous
  have equations := balance hyper rates decays path limit regular rates_tendsto undecayed run
    converges continuous
  have positive := regular.2.2.2.2.2
  refine ⟨fun first second first_possible second_possible => funext fun coordinate =>
    eq_of_quotient_eq positive (neg_injective
      ((equations first first_possible coordinate).symm.trans
      (equations second second_possible coordinate))), fun question possible coordinate zero => ?_⟩
  have equation := equations question possible coordinate
  rw [zero, zero_mul, eq_comm, neg_eq_zero, div_eq_zero_iff] at equation
  exact equation.resolve_right (add_pos_of_nonneg_of_pos (abs_nonneg _) positive).ne'

/-! The witnesses: two questions with the gradients `x` and `2 x` in two coordinates, of which the
first is an offset, drawn in batches of three by a fair coin. -/

example (point : Fin 2 → ℝ) := batchField_const (size := 3) (by norm_num) (fun index => index = 0)
  (fun (question : Bool) point => if question then point else (2 : ℝ) • point) true point

example := continuousAt_batchField (offsets := fun index : Fin 2 => index = 0) (limit := 0)
  (slopes := fun (_ : Bool) point => point) (fun _ _ => (continuous_apply _).continuousAt)
  (fun _ : Fin 3 => true) 0

example := ae_sample_balance (uniformPerm 2) (size := 3) (by norm_num)
  (fun index : Fin 2 => index = 0) fun question point =>
    if question = 1 then point else (2 : ℝ) • point

example := ae_sample_slopes_eq (uniformPerm 2) (size := 3) (by norm_num)
  (fun index : Fin 2 => index = 0) fun question point =>
    if question = 1 then point else (2 : ℝ) • point

end Transformer.Grokking.Protocol.AdamConvergence
