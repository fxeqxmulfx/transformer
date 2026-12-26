module

public import Transformer.TwoBases.SelfFound.BatchStaysFew

/-!
# How far the loss rises with drawn batches, from any start

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`;
`experiments/capri_milli_v2/capri_milli_v2.cu`, `triple_windows`, for the batches.

* `drawnRate count decay loss rise`: a rate for batches of `count` questions, from the loss at the
  start, the weight decay and how far the loss may rise.
* `drawn_run_rises_little`: with rates of at most this one the loss is at each of the first
  `4 * count ^ 2` steps at most `rise` above that of the start, with probability at least
  `1 - exp (-count / 2)`. At most four times that loss many answers are wrong at these steps.

**How small this rate is.** It comes from the loss alone, like `largestRate`, and is at most
`largestRate / (2 * count)`. In the runs of
`experiments/capri_milli_convergence/tracks/joint-certificate.md` `largestRate` is `10 ^ 33` times
or more below the first rate that a run takes. Near `lossFloor` the rates of `BatchStaysRight` are
larger.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset MeasureTheory
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [Fintype k] [Fintype l] {count : ℕ} {decay rise : ℝ}

/-- **A rate for batches of `count` questions**, from the loss at the start, the weight decay and
how far the loss may rise. -/
noncomputable def drawnRate (count : ℕ) (decay loss rise : ℝ) : ℝ :=
  batchRate count (startBend decay (loss + 2 * rise)) (steepest decay
    ((loss + 2 * rise) / (3 * decay)) (loss + 2 * rise) (loss + 2 * rise)) rise

lemma drawnRate_pos {loss : ℝ} (count_pos : 0 < count) (decay_pos : 0 < decay)
    (loss_nonneg : 0 ≤ loss) (rise_pos : 0 < rise) : 0 < drawnRate count decay loss rise :=
  batchRate_pos count_pos (startBend_pos decay_pos (by linarith))
    (steepest_pos decay_pos (by linarith)) rise_pos

/-- It is at most `largestRate` over twice the size of the batches. -/
lemma drawnRate_le {loss : ℝ} (count_pos : 0 < count) (decay_pos : 0 < decay)
    (loss_nonneg : 0 ≤ loss) (rise_pos : 0 < rise) :
    drawnRate count decay loss rise ≤ largestRate decay loss / (2 * count) := by
  have count_pos' : (0 : ℝ) < count := Nat.cast_pos.mpr count_pos
  have bend_pos := startBend_pos decay_pos loss_nonneg
  have more : startBend decay loss ≤ startBend decay (loss + 2 * rise) :=
    bendOf_mono (by positivity) (by gcongr; linarith) (by linarith)
  refine (min_le_left _ _).trans ?_
  calc _ ≤ 1 / (startBend decay loss * count) := by gcongr
    _ = _ := by
        unfold largestRate
        field_simp

/-- **With drawn batches and small rates the loss rises little**, from any start. With rates of at
most `drawnRate` it is at each of the first `4 * count ^ 2` steps at most `rise` above its value at
the start, with probability at least `1 - exp (-count / 2)`.

**What it does not say**: that the loss falls, or that such rates are of any use in a training. The
part on the answers says nothing for a loss above `225816`, a quarter of the number of questions. -/
theorem drawn_run_rises_little (count_pos : 0 < count) (decay_pos : 0 < decay) (rise_pos : 0 < rise)
    (start : AllWeights k l) {rates : ℕ → ℝ} {last : ℕ} (last_le : last ≤ 4 * count ^ 2)
    (rates_mem : ∀ time < last,
      0 ≤ rates time ∧ rates time ≤ drawnRate count decay (jointLoss decay start) rise) :
    1 - ENNReal.ofReal (Real.exp (-(count / 2))) ≤ drawsLaw Question count {draws | ∀ time ≤ last,
      jointLoss decay (drawnRun (batchStep decay rates) start draws time) ≤
          jointLoss decay start + rise ∧
        ({question | ¬ PicksFirst (drawnRun (batchStep decay rates) start draws time) question
          (answer question)}.ncard : ℝ) ≤ 4 * (jointLoss decay start + rise)} := by
  classical
  have start_nonneg := jointLoss_nonneg decay_pos.le start
  have upper_pos : 0 < jointLoss decay start + 2 * rise := by linarith
  refine (drawn_run_few_steps decay_pos count_pos upper_pos (bendsAtMost_startBend decay_pos _)
    (startBend_pos decay_pos upper_pos.le) (fun weights low => ⟨(le_add_of_nonneg_right
      (by positivity)).trans low, inferInstance, inferInstance, ?_⟩) rise_pos le_rfl last_le
        rates_mem).trans (measure_mono fun draws low time early => ⟨low time early, ?_⟩)
  · have error_nonneg := jointError_nonneg weights
    have squares_nonneg := mul_nonneg decay_pos.le (sq_nonneg ‖weights‖)
    have low' : jointError weights + decay / 2 * ‖weights‖ ^ 2 ≤ _ := low
    have stretches := sum_stretches_sq_le weights
    rw [meanStretch, div_le_div_iff₀ (by norm_num) (by positivity)]
    nlinarith
  · linarith [ncard_wrong_le decay_pos.le (drawnRun (batchStep decay rates) start draws time),
      low time early]

/-- Batches of `2048` questions and the weight decay `1 / 100`, from the network whose weights are
all `1`, for `16777216` steps. -/
example := drawn_run_rises_little (k := Fin 97) (l := Fin 97) (count := 2048) (decay := 1 / 100)
  (rise := 1) (by norm_num) (by norm_num) one_pos (WithLp.toLp 2 fun _ => 1) (last := 16777216)
    (by norm_num) fun _ _ => ⟨(drawnRate_pos (by norm_num) (by norm_num)
      (jointLoss_nonneg (by norm_num) _) one_pos).le, le_rfl⟩

end Transformer.TwoBases.SelfFound
