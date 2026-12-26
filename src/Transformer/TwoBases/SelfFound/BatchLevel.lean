module

public import Transformer.TwoBases.SelfFound.BatchRun
public import Transformer.TwoBases.SelfFound.BatchStep

/-!
# How likely a loss is to rise above a level when batches are drawn

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself; `experiments/capri_milli_v2/capri_milli_v2.cu`, `triple_windows`. This file is about any
loss and any finite set of questions.

* `drawsLaw name count`: one batch after another, each of `count` names drawn with replacement.
* `IsSteady loss sharp cost here next`: a step from `here` whose end `next batch` depends on the
  batch. The exponential of `sharp` times the change of the loss is in the mean at most that of
  `sharp * cost`. `isSteady_of_bend` gets this from `expect_exp_batch_le`.
* `leaves_level_le`: when all steps from a loss of at most `level` are steady, the loss rises above
  the level within `last` steps with probability at most
  `exp (-sharp * (level - loss start - the sum of the costs))`.
* `leaves_level_ever_le`: at any step at all, if the costs of all steps together are at most
  `budget`.

The rate of a step may depend on where the run is, but not on the batch that is about to be drawn.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset MeasureTheory ProbabilityTheory
open scoped BigOperators ENNReal

section Law

variable (name : Type*) [Fintype name] [Nonempty name] [MeasurableSpace name]
  [MeasurableSingletonClass name] (count : ℕ)

/-- **A batch of `count` names, drawn with replacement**: all of them are equally likely. -/
noncomputable def batchLaw : Measure (Fin count → name) := uniformOn Set.univ

instance : IsProbabilityMeasure (batchLaw name count) :=
  isProbabilityMeasure_uniformOn Set.finite_univ Set.univ_nonempty

/-- **One batch after another**, independent of each other. -/
noncomputable def drawsLaw : Measure (ℕ → Fin count → name) :=
  Measure.infinitePi fun _ => batchLaw name count

instance : IsProbabilityMeasure (drawsLaw name count) := by
  unfold drawsLaw
  infer_instance

end Law

variable {name : Type*} [Fintype name] [Nonempty name] {E : Type*} {count : ℕ}

/-- **A step that hardly raises the loss**, in the mean of the exponential over the batches. -/
def IsSteady (loss : E → ℝ) (sharp cost : ℝ) (here : E) (next : (Fin count → name) → E) : Prop :=
  𝔼 batch, Real.exp (sharp * (loss (next batch) - loss here)) ≤ Real.exp (sharp * cost)

/-- **A step against the mean of a batch is steady** when the loss bends little on its way and the
rate is small beside the bend, the noise and the largest gap of a window. -/
theorem isSteady_of_bend [NormedAddCommGroup E] [InnerProductSpace ℝ E] {loss : E → ℝ} {here : E}
    {whole : E} {gap : name → E}
    (balanced : ∀ direction, ∑ one, inner ℝ (gap one) direction = 0) (count_pos : 0 < count)
    {rate bend sharp noise reach : ℝ} (rate_nonneg : 0 ≤ rate) (bend_nonneg : 0 ≤ bend)
    (sharp_nonneg : 0 ≤ sharp) (gaps : ∀ one, ‖gap one‖ ≤ reach)
    (noisy : 𝔼 one, ‖gap one‖ ^ 2 ≤ noise) (short : rate * bend ≤ 1)
    (quiet : 4 * sharp * rate * noise ≤ count) (near : 2 * sharp * rate * ‖whole‖ * reach ≤ count)
    (low : sharp * bend * rate ^ 2 * reach ^ 2 ≤ 1) {next : (Fin count → name) → E}
    (falls : ∀ batch, loss (next batch) ≤ loss here -
      rate * inner ℝ whole (batchMeanOf whole gap batch) +
        bend * rate ^ 2 / 2 * ‖batchMeanOf whole gap batch‖ ^ 2) :
    IsSteady loss sharp (bend * rate ^ 2 * noise / count) here next :=
  (expect_le_expect fun batch _ => Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left
    (by linarith [falls batch]) sharp_nonneg)).trans (expect_exp_batch_le balanced count_pos
      rate_nonneg bend_nonneg sharp_nonneg gaps noisy short quiet near low)

variable [MeasurableSpace name] [MeasurableSingletonClass name] {loss : E → ℝ} {sharp level : ℝ}
  {cost : ℕ → ℝ} {step : ℕ → E → (Fin count → name) → E}

/-- **How likely the loss is to rise above a level within a number of steps** that are steady
wherever it is at most the level. -/
theorem leaves_level_le {last : ℕ} (start : E) (sharp_nonneg : 0 ≤ sharp)
    (cost_nonneg : ∀ time < last, 0 ≤ cost time)
    (steady : ∀ time < last, ∀ here, loss here ≤ level →
      IsSteady loss sharp (cost time) here (step time here)) :
    drawsLaw name count (LeavesBy step start {here | loss here ≤ level} last) ≤
      ENNReal.ofReal (Real.exp
        (-(sharp * (level - loss start - ∑ time ∈ range last, cost time)))) := by
  let price (time : ℕ) (here : E) : ℝ≥0∞ := ENNReal.ofReal
    (Real.exp (sharp * (loss here - level + ∑ later ∈ Ico time last, cost later)))
  have h := leaves_le (batchLaw name count) (good := {here | loss here ≤ level}) (step := step)
    (price := price) (last := last) start (fun time early here outside => by
      have high : level < loss here := not_le.mp outside
      have costs : 0 ≤ ∑ later ∈ Ico time last, cost later :=
        sum_nonneg fun later member => cost_nonneg later (mem_Ico.mp member).2
      simp only [price, ENNReal.one_le_ofReal, Real.one_le_exp_iff]
      exact mul_nonneg sharp_nonneg (by linarith)) (fun time early here inside => by
      simp only [price, batchLaw]
      rw [lintegral_uniform fun _ => (Real.exp_pos _).le]
      refine ENNReal.ofReal_le_ofReal ?_
      have split (batch : Fin count → name) : Real.exp (sharp * (loss (step time here batch) -
          level + ∑ later ∈ Ico (time + 1) last, cost later)) =
          Real.exp (sharp * (loss (step time here batch) - loss here)) *
            Real.exp (sharp * (loss here - level + ∑ later ∈ Ico (time + 1) last, cost later)) := by
        rw [← Real.exp_add]
        ring_nf
      simp only [split]
      have whole : Real.exp (sharp * (loss here - level + ∑ later ∈ Ico time last, cost later)) =
          Real.exp (sharp * cost time) *
            Real.exp (sharp * (loss here - level + ∑ later ∈ Ico (time + 1) last, cost later)) := by
        rw [← Real.exp_add, sum_eq_sum_Ico_succ_bot early]
        ring_nf
      rw [← expect_mul, whole]
      exact mul_le_mul_of_nonneg_right (steady time early here inside) (Real.exp_pos _).le)
  refine h.trans_eq ?_
  simp only [price, range_eq_Ico]
  ring_nf

/-- **How likely the loss is ever to rise above a level**, when all steps are steady wherever it is
at most the level and the costs of any number of them add up to at most `budget`. -/
theorem leaves_level_ever_le {budget : ℝ} (start : E) (sharp_nonneg : 0 ≤ sharp)
    (cost_nonneg : ∀ time, 0 ≤ cost time) (costs : ∀ last, ∑ time ∈ range last, cost time ≤ budget)
    (steady : ∀ time, ∀ here, loss here ≤ level →
      IsSteady loss sharp (cost time) here (step time here)) :
    drawsLaw name count {draws | ∃ time, level < loss (drawnRun step start draws time)} ≤
      ENNReal.ofReal (Real.exp (-(sharp * (level - loss start - budget)))) := by
  have union : {draws : ℕ → Fin count → name |
      ∃ time, level < loss (drawnRun step start draws time)} =
      ⋃ last, LeavesBy step start {here | loss here ≤ level} last := by
    ext draws
    simp only [LeavesBy, Set.mem_ofPred_eq, Set.mem_iUnion, not_le]
    exact ⟨fun ⟨time, left⟩ => ⟨time, time, le_rfl, left⟩, fun ⟨_, time, _, left⟩ => ⟨time, left⟩⟩
  have grows : Monotone fun last => LeavesBy step start {here | loss here ≤ level} last :=
    fun first second order draws ⟨time, early, left⟩ => ⟨time, early.trans order, left⟩
  rw [union]
  refine le_of_tendsto' (tendsto_measure_iUnion_atTop grows) fun last => ?_
  refine (leaves_level_le start sharp_nonneg (fun time _ => cost_nonneg time)
    fun time _ => steady time).trans (ENNReal.ofReal_le_ofReal (Real.exp_le_exp.mpr ?_))
  have := mul_le_mul_of_nonneg_left (costs last) sharp_nonneg
  linarith

/-- `leaves_ever_le` for a player who has one coin and doubles what he has or loses all, each with
probability `1 / 2`: he has `8` coins at some time with probability at most `1 / 8`. This is the
exact probability. -/
example : Measure.infinitePi (fun _ : ℕ => (uniformOn Set.univ : Measure Bool)) {draws | ∃ time,
    drawnRun (fun _ here (heads : Bool) => if heads then 2 * here else 0) 1 draws time ∉
      {here : ℕ | here < 8}} ≤ ENNReal.ofReal (1 / 8) := by
  have : IsProbabilityMeasure (uniformOn Set.univ : Measure Bool) :=
    isProbabilityMeasure_uniformOn Set.finite_univ Set.univ_nonempty
  have start : ENNReal.ofReal ((1 : ℕ) / 8) = ENNReal.ofReal (1 / 8) := by norm_num
  rw [← start]
  refine leaves_ever_le (uniformOn Set.univ : Measure Bool)
    (price := fun _ (here : ℕ) => ENNReal.ofReal (here / 8)) (1 : ℕ) (fun _ here outside => ?_)
      fun _ here _ => ?_
  · rw [ENNReal.one_le_ofReal, one_le_div (by norm_num)]
    exact_mod_cast not_lt.mp outside
  · rw [lintegral_uniform fun _ => by positivity]
    refine ENNReal.ofReal_le_ofReal (le_of_eq ?_)
    rw [Fintype.expect_eq_sum_div_card, Fintype.sum_bool]
    push_cast
    simp
    ring

/-- The loss `x² / 2` on the line, whose slope is seen with the noise `1` or `-1` by each of four
windows. From `0` the loss stays at most `1` for a hundred steps with the rate `1 / 100`. -/
example : drawsLaw Bool 4 (LeavesBy (fun _ here (batch : Fin 4 → Bool) => here - 1 / 100 *
    batchMeanOf here (fun one : Bool => if one then (1 : ℝ) else -1) batch) 0
      {here : ℝ | here ^ 2 / 2 ≤ 1} 100) ≤ ENNReal.ofReal (Real.exp (-9)) := by
  refine (leaves_level_le (loss := fun here : ℝ => here ^ 2 / 2) (sharp := 10) (level := 1)
    (cost := fun _ => 1 * (1 / 100) ^ 2 * 1 / (4 : ℕ)) (last := 100) 0 (by norm_num)
    (fun _ _ => by positivity) fun time _ here low => ?_).trans
      (ENNReal.ofReal_le_ofReal (Real.exp_le_exp.mpr (by norm_num)))
  have size : ‖here‖ ≤ 2 := by
    rw [Real.norm_eq_abs]
    exact abs_le_of_sq_le_sq (by linarith) (by norm_num)
  refine isSteady_of_bend (whole := here) (gap := fun one : Bool => if one then (1 : ℝ) else -1)
    (rate := 1 / 100) (bend := 1) (noise := 1) (reach := 1) (by simp) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (fun one => by split_ifs <;> simp) ?_ (by norm_num) (by norm_num)
    (by
      push_cast
      linarith) (by norm_num) fun batch => le_of_eq ?_
  · rw [Fintype.expect_eq_sum_div_card, Fintype.sum_bool]
    norm_num
  · rw [RCLike.inner_apply, conj_trivial, Real.norm_eq_abs, sq_abs]
    ring

end Transformer.TwoBases.SelfFound
