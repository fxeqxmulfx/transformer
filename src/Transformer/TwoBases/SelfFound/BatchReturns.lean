module

public import Transformer.Grokking.Protocol.AdamConvergence.MinibatchDraws
public import Transformer.TwoBases.SelfFound.BatchStaysLow
public import Transformer.TwoBases.SelfFound.BatchUnread

/-!
# With drawn batches and a constant rate the loss comes back again and again

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`; `triple_windows` of
`experiments/capri_milli_v2/capri_milli_v2.cu` for the batches, which are drawn with replacement.

`drawn_run_stays_right` is about a number of steps, or about rates whose squares have a finite sum.
At a constant rate nothing like it holds for all steps together. Sooner or later one question fills
all windows of as many batches in a row as one likes (`ae_frequently_block`). Then the weight decay
takes away what this question does not read.

* `ae_drawn_run_returns`: with a constant rate whose product with the weight decay is below `2`, and
  batches of any size, almost every sequence of batches brings the loss above every level below
  `903263 / 2` again and again, from every start. The loss of the network without weights is
  `903264 / 2`.

So no certificate by `rightLevel`, which is far below `903263 / 2`, holds for ever at such a rate.

**What this does not say.** Anything about a level of `903263 / 2` or more, and usual random starts
have such a loss. Anything about rates that fall while their squares have no finite sum. How long it
takes, which is long beyond any training: one batch of `2048` windows with a single question has the
probability `903264 ^ (-2047)`. Nor that answers become wrong.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter MeasureTheory Topology
open Transformer.Grokking.FlatSpectrum.DivisionSum
open Transformer.Grokking.Protocol.AdamConvergence (ae_frequently_block)

variable {k l : Type*} [Fintype k] [Fintype l] {count : ℕ} {decay rate level : ℝ}

/-- After some batches in a row that have only one question, the weights that it does not read are
multiplied by a power. -/
lemma drawnRun_unread {question : Question} (start : AllWeights k l)
    {draws : ℕ → Fin count → Question} {first length : ℕ}
    (same : ∀ past < length, draws (first + past) = fun _ => question) {place : Place k l}
    (unread : Unread question place) :
    drawnRun (batchStep decay fun _ => rate) start draws (first + length) place =
      ((1 - rate * decay : ℝ) : ℂ) ^ length *
        drawnRun (batchStep decay fun _ => rate) start draws first place := by
  induction length with
  | zero => simp
  | succ length previous =>
    rw [← add_assoc, drawnRun, same length length.lt_succ_self, batchStep_unread _ _ _ _ unread,
      previous fun past before => same past (before.trans length.lt_succ_self)]
    ring

/-- A loss bounds all weights. -/
lemma norm_le_of_jointLoss_le (decay_pos : 0 < decay) {weights : AllWeights k l}
    (low : jointLoss decay weights ≤ level) : ‖weights‖ ≤ √(2 * level / decay) := by
  refine Real.le_sqrt_of_sq_le ?_
  have low' : jointError weights + decay / 2 * ‖weights‖ ^ 2 ≤ level := low
  rw [le_div_iff₀ decay_pos]
  linarith [jointError_nonneg weights]

/-- **After enough batches with only one question the loss is high**, wherever the run was at a loss
of at most `level` before. -/
lemma exists_length_of_block (decay_pos : 0 < decay) (shrinks : |1 - rate * decay| < 1)
    (below : level < 903263 / 2) (question : Question) :
    ∃ length : ℕ, ∀ (start : AllWeights k l) (draws : ℕ → Fin count → Question) (first : ℕ),
      (∀ past < length, draws (first + past) = fun _ => question) →
        jointLoss decay (drawnRun (batchStep decay fun _ => rate) start draws first) ≤ level →
          level < jointLoss decay
            (drawnRun (batchStep decay fun _ => rate) start draws (first + length)) := by
  set large := √(2 * level / decay)
  set paths : ℝ := (Fintype.card (k × ZMod 97 × l) : ℝ)
  have fades : Tendsto (fun length : ℕ => 903263 / 2 *
      (1 - paths * (|1 - rate * decay| ^ length * large * large ^ 5)) ^ 2) atTop
        (𝓝 (903263 / 2 * (1 - paths * (0 * large * large ^ 5)) ^ 2)) :=
    ((((((tendsto_pow_atTop_nhds_zero_of_lt_one (abs_nonneg _) shrinks).mul_const large).mul_const
      (large ^ 5)).const_mul paths).const_sub 1).pow 2).const_mul _
  have small : Tendsto (fun length : ℕ => paths * (|1 - rate * decay| ^ length * large *
      large ^ 5)) atTop (𝓝 (paths * (0 * large * large ^ 5))) :=
    (((tendsto_pow_atTop_nhds_zero_of_lt_one (abs_nonneg _) shrinks).mul_const large).mul_const
      (large ^ 5)).const_mul paths
  simp only [zero_mul, mul_zero, sub_zero, one_pow, mul_one] at fades small
  obtain ⟨length, high, faint⟩ :=
    ((fades.eventually_const_lt below).and (small.eventually_le_const zero_lt_one)).exists
  refine ⟨length, fun start draws first same low => ?_⟩
  by_contra stays
  have before := norm_le_of_jointLoss_le decay_pos low
  have after := norm_le_of_jointLoss_le decay_pos (not_lt.mp stays)
  have large_nonneg : 0 ≤ large := Real.sqrt_nonneg _
  have error := le_jointError_of_scores (question := question) (weights :=
    drawnRun (batchStep decay fun _ => rate) start draws (first + length)) faint
      fun other differs candidate => norm_jointScores_le differs (by positivity)
        (fun place => (PiLp.norm_apply_le _ place).trans after) (fun place unread => by
          rw [drawnRun_unread start same unread, norm_mul, norm_pow, Complex.norm_real,
            Real.norm_eq_abs]
          gcongr
          exact (PiLp.norm_apply_le _ place).trans before) candidate
  have whole : jointError (drawnRun (batchStep decay fun _ => rate) start draws (first + length)) ≤
      jointLoss decay (drawnRun (batchStep decay fun _ => rate) start draws (first + length)) :=
    le_add_of_nonneg_right (by positivity)
  linarith

/-- **With a constant rate and drawn batches the loss comes back above every level below
`903263 / 2` again and again**, for almost every sequence of batches and from every start. The rate
times the weight decay is between `0` and `2`, as in every run that does not blow up.

**What it does not say**: anything about higher levels, how long it takes, which is long beyond any
training, or that answers are wrong then. -/
theorem ae_drawn_run_returns (decay_pos : 0 < decay) (rate_pos : 0 < rate)
    (stable : rate * decay < 2) (count : ℕ) (start : AllWeights k l) :
    ∀ᵐ draws ∂drawsLaw Question count, ∀ level < (903263 / 2 : ℝ), ∃ᶠ time in atTop,
      level < jointLoss decay (drawnRun (batchStep decay fun _ => rate) start draws time) := by
  have shrinks : |1 - rate * decay| < 1 :=
    abs_lt.mpr ⟨by linarith, by linarith [mul_pos rate_pos decay_pos]⟩
  let question : Question := ((0, 1), 0)
  have possible : batchLaw Question count {fun _ => question} ≠ 0 := by
    rw [batchLaw, Ne, ProbabilityTheory.uniformOn_eq_zero_iff Set.finite_univ, Set.univ_inter]
    exact (Set.singleton_nonempty _).ne_empty
  filter_upwards [ae_frequently_block (batchLaw Question count) possible] with draws blocks
  intro level below
  by_contra rarely
  obtain ⟨moment, low⟩ := eventually_atTop.mp (not_frequently.mp rarely)
  obtain ⟨length, high⟩ := exists_length_of_block (k := k) (l := l) (count := count) decay_pos
    shrinks below question
  obtain ⟨first, late, same⟩ := frequently_atTop.mp (blocks length) moment
  exact low (first + length) (by omega) (high start draws first same (not_lt.mp (low first late)))

/-- Batches of `2048` windows, the rate `1 / 100` and the weight decay `1 / 100`, from the network
whose weights are all `1`. -/
example := ae_drawn_run_returns (k := Fin 97) (l := Fin 97) (decay := 1 / 100) (rate := 1 / 100)
  (by norm_num) (by norm_num) (by norm_num) 2048 (WithLp.toLp 2 fun _ => 1)

/-- So at the rate and the weight decay of the recorded runs almost no run of gradient descent on
batches of `2048` windows stays below `rightLevel` for ever, wherever it starts. -/
example (start : AllWeights (Fin 97) (Fin 97)) : ∀ᵐ draws ∂drawsLaw Question 2048,
    ¬ ∀ time, jointLoss (1 / 100) (drawnRun (batchStep (1 / 100) fun _ => 1 / 100) start draws
      time) < rightLevel (1 / 100) := by
  filter_upwards [ae_drawn_run_returns (decay := 1 / 100) (rate := 1 / 100) (by norm_num)
    (by norm_num) (by norm_num) 2048 start] with draws returns stays
  obtain ⟨time, high⟩ := (returns (rightLevel (1 / 100)) (by
    unfold rightLevel
    linarith [cheapestSquare_mem.2])).exists
  exact (stays time).not_gt high

end Transformer.TwoBases.SelfFound
