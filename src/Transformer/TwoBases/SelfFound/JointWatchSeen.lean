module

public import Transformer.TwoBases.SelfFound.JointRateSeen
public import Transformer.TwoBases.SelfFound.JointWatch

/-!
# A certificate for a run whose weights are seen

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

`JointWatch` asks for the loss of a run only, and pays for it with small rates. Here the watcher
computes at every step, besides the loss, the size of the gradient and six numbers of the six tables
(`seenSize`). These give the rate `seenRate decay weights`:

* `falls_at_seenRate`: a step with a rate of at most `seenRate decay weights` lowers the loss, by at
  least half of the rate times the squared gradient if the rate is at most half of this.
* `seen_run_stays_right`: if every later rate is at most `seenRate` of the weights at its step, the
  loss never rises from then on, and once it is below `rightLevel decay` all `903264` answers are
  right at every later step.

**How large it is.** In the runs of
`experiments/capri_milli_convergence/tracks/joint-certificate.md` it is about `10 ^ (-4)` at the
start and `3 * 10 ^ (-5)` at the end. The formula `largestRate` in the loss alone is there below
`10 ^ (-36)` and below `10 ^ (-13)`. The largest constant rate that is stable is about `0.3` at the
start and `1.7 * 10 ^ (-4)` at the end. While the loss
falls most, `seenRate` is about `10 ^ (-6)`, and a run that takes it alone is very slow there. These
are measurements.

**What this does not say.** Steps are taken with exact numbers here, and with the gradient of the
loss on all questions. Nothing is said about rounding, about batches of questions or about another
rule for the steps. And the watcher has to look at every step.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Set
open Transformer.Landscape.SaddleAvoidance
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [Fintype k] [Fintype l] [DecidableEq k] [DecidableEq l]

/-- How much the loss can bend on the way of one step that changes the weights by at most `1 / 20`.
The number `1 / 20` is a choice: a larger one allows longer steps where the gradient is large, and
smaller rates elsewhere. -/
noncomputable def seenBend (decay : ℝ) (weights : AllWeights k l) : ℝ :=
  bendOf ((seenSize weights + 1 / 20) ^ 2 / 6) (jointLoss decay weights) decay

/-- The largest rate for one step from weights that are seen. The first number keeps the step
shorter than `1 / 20`. -/
noncomputable def seenRate (decay : ℝ) (weights : AllWeights k l) : ℝ :=
  min (1 / (1 + 20 * ‖gradient (jointLoss decay) weights‖)) (2 / seenBend decay weights)

lemma seenBend_pos {decay : ℝ} (decay_pos : 0 < decay) (weights : AllWeights k l) :
    0 < seenBend decay weights := by
  unfold seenBend bendOf
  positivity

lemma seenRate_pos {decay : ℝ} (decay_pos : 0 < decay) (weights : AllWeights k l) :
    0 < seenRate decay weights :=
  lt_min (by positivity) (div_pos two_pos (seenBend_pos decay_pos weights))

/-- **One step with a rate that the weights allow lowers the loss.** -/
theorem falls_at_seenRate {decay rate : ℝ} (decay_pos : 0 < decay) (weights : AllWeights k l)
    (rate_nonneg : 0 ≤ rate) (rate_le : rate ≤ seenRate decay weights) :
    jointLoss decay (gradientStep (jointLoss decay) rate weights) ≤ jointLoss decay weights -
      rate * (1 - rate * seenBend decay weights / 2) *
        ‖gradient (jointLoss decay) weights‖ ^ 2 := by
  refine gradientStep_le_of_ray (analyticOnNhd_jointLoss decay).contDiff rate_nonneg
    ((le_div_iff₀ (seenBend_pos decay_pos weights)).mp (rate_le.trans (min_le_right _ _))) le_rfl
    fun time inside low => ?_
  have bent := bend_le_seen decay (gradientStep (jointLoss decay) time weights)
    (-gradient (jointLoss decay) weights)
  rw [norm_neg] at bent
  refine bent.trans (mul_le_mul_of_nonneg_right (bendOf_mono (by positivity) ?_ ?_) (sq_nonneg _))
  · have near : seenSize (gradientStep (jointLoss decay) time weights) ≤
        seenSize weights + 1 / 20 := by
      rw [gradientStep, sub_eq_add_neg]
      refine (seenSize_add_le _ _).trans (add_le_add le_rfl ?_)
      rw [norm_neg, norm_smul, Real.norm_of_nonneg inside.1]
      have short := (inside.2.trans rate_le).trans (min_le_left _ _)
      rw [le_div_iff₀ (by positivity)] at short
      linarith [inside.1]
    have := pow_le_pow_left₀ (seenSize_nonneg _) near 2
    linarith
  · have : 0 ≤ decay / 2 * ‖gradientStep (jointLoss decay) time weights‖ ^ 2 := by positivity
    have low' : jointError (gradientStep (jointLoss decay) time weights) + _ ≤ _ := low
    linarith

/-- **The certificate of a run whose weights are seen.** From the step `moment` on, let every rate
be at most `seenRate` of the weights at its step. Then the loss is at every later step at most its
value at `moment`. If this is below `rightLevel decay`, all `903264` answers are right at every
later step. At any loss, at most four times its value at `moment` many are wrong.

**What it does not say**: that a run gets below `rightLevel`. -/
theorem seen_run_stays_right {decay : ℝ} {rates : ℕ → ℝ} {run : ℕ → AllWeights k l} {moment : ℕ}
    (decay_pos : 0 < decay) (decay_le : decay ≤ 3 / 4)
    (rates_mem : ∀ step ≥ moment, 0 ≤ rates step ∧ rates step ≤ seenRate decay (run step))
    (steps : ∀ step ≥ moment, run (step + 1) =
      gradientStep (jointLoss decay) (rates step) (run step)) {step : ℕ} (later : moment ≤ step) :
    jointLoss decay (run step) ≤ jointLoss decay (run moment) ∧
      (jointLoss decay (run moment) < rightLevel decay →
        ∀ question, PicksFirst (run step) question (answer question)) ∧
      ({question | ¬ PicksFirst (run step) question (answer question)}.ncard : ℝ) ≤
        4 * jointLoss decay (run moment) := by
  have falls : jointLoss decay (run step) ≤ jointLoss decay (run moment) := by
    induction step, later using Nat.le_induction with
    | base => exact le_rfl
    | succ step later previous =>
      obtain ⟨rate_nonneg, rate_le⟩ := rates_mem step later
      rw [steps step later]
      refine (falls_at_seenRate decay_pos (run step) rate_nonneg rate_le).trans
        (le_trans (sub_le_self _ (mul_nonneg (mul_nonneg rate_nonneg ?_) (sq_nonneg _))) previous)
      have := (le_div_iff₀ (seenBend_pos decay_pos (run step))).mp
        (rate_le.trans (min_le_right _ _))
      linarith
  exact ⟨falls, fun low => picksFirst_of_lt_rightLevel decay_pos.le decay_le (falls.trans_lt low),
    by linarith [ncard_wrong_le decay_pos.le (run step)]⟩

/-- A run that takes at every step the rate that its weights allow, from a network with a loss close
to the least one. All its answers are right for ever. -/
example : ∃ start : AllWeights (Fin 97) (Fin 97), ∀ step question,
    PicksFirst ((fun weights => gradientStep (jointLoss (1 / 100)) (seenRate (1 / 100) weights)
      weights)^[step] start) question (answer question) := by
  obtain ⟨start, low⟩ := exists_low_start
  let run : ℕ → AllWeights (Fin 97) (Fin 97) := fun step => (fun weights =>
    gradientStep (jointLoss (1 / 100)) (seenRate (1 / 100) weights) weights)^[step] start
  exact ⟨start, fun step => (seen_run_stays_right (moment := 0) (run := run)
    (rates := fun step => seenRate (1 / 100) (run step)) (by norm_num) (by norm_num)
    (fun step _ => ⟨(seenRate_pos (by norm_num) (run step)).le, le_rfl⟩)
    (fun _ _ => Function.iterate_succ_apply' _ _ _) (Nat.zero_le step)).2.1
      (low.trans_lt below_rightLevel)⟩

/-- One step from the network whose weights are all `1`. -/
example := falls_at_seenRate (k := Fin 97) (l := Fin 97) (decay := 1 / 100) (by norm_num)
  (WithLp.toLp 2 fun _ => 1) (seenRate_pos (by norm_num) _).le le_rfl

end Transformer.TwoBases.SelfFound
