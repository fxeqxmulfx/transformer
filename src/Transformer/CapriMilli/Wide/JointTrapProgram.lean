module

public import Transformer.CapriMilli.Wide.JointTrapLaw
public import Transformer.CapriMilli.Wide.JointTrapRuns
public import Transformer.CapriMilli.V3.ExistsTraining

/-!
# A much wider Capri-Milli, all weights trained together: the trap of the program's AdamW

The trap of `JointTrapLaw.lean` exists for the program's own optimizer on the full table
(`program_fails_with_positive_probability`). For every shape, so for every width, every decay,
every `ε > 0`, every `β₁ < 1` and every warmup there is an open set of starts of positive
probability under the program's initialization, and from each of them, at every peak rate up to
`1 / decay`, the run converges to weights at which every logit is `0`, every loss is `log 97` and
no question is answered. Meanwhile no weight moves further than `tolerance` from the center of the
trap, so no offset and no gain escapes.

At the trained shape a run that ends at right answers, or lets an offset or a gain pass a bound, has
positive probability too, for small decays, `ε` and rates: the start decides. This is proved here
for the warmup `(t - 1) / warmup` of openai/grok, which `CapriMilli.V3.ExistsTraining` has
(`trained_shape_start_decides`), and in `JointTrapStart.lean` for the program's `t / warmup`.

What this does not say. The trap uses that each update sees the full table: over it the products of
two rows of the table cancel. For a batch or a set of seen questions in which the pairs of an answer
and a `c` are not equally frequent that is not claimed. The size of the trap is not computed. The
activation is the bounded SiLU; `JointTrapSilu.lean` has the trap for SiLU.

Source: `initial`, `finish_backward` and `adamw` of `experiments/capri_milli_v2/capri_milli_v2.cu`,
`train_division` of `experiments/capri_milli_v3/capri_milli_v3.cu`; real arithmetic, no cooldown.
-/

@[expose] public section

open Filter Topology MeasureTheory
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question)
open Transformer.Grokking.Protocol (AdamState Hyper)
open Transformer.Grokking.Protocol.AdamConvergence

namespace Transformer.CapriMilli.Wide

variable {shape : Shape}

/-- What a run in the trap does: every weight stays within `tolerance` of the center of the trap,
and the weights converge to some at which no question is answered. -/
def Trapped (activationBound tolerance : ℝ) (path : ℕ → Weights (divisionShape shape)) : Prop :=
  (∀ step coordinate, |path step coordinate - silentStart (divisionShape shape) coordinate| <
      tolerance) ∧
    ∃ limit : Weights (divisionShape shape), Tendsto path atTop (𝓝 limit) ∧
      ∀ question : Question, questionLogits activationBound limit question = 0 ∧
        questionLoss activationBound limit question = Real.log 97 ∧
          ¬ LargestLogit activationBound limit question

/-- **The trap of AdamW**, for any rates that settle at a value up to `1 / decay`. -/
theorem exists_trapped_starts (activationBound : ℝ) {beta1 beta2 eps decay tolerance : ℝ}
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (tolerance_pos : 0 < tolerance) (warm : ℕ)
    {variance : Coordinate (divisionShape shape) → NNReal}
    (variance_pos : ∀ coordinate, decays coordinate → 0 < variance coordinate) :
    ∃ starts : Set (Weights (divisionShape shape)), IsOpen starts ∧
      0 < initialLaw decays variance (undecayedStart (divisionShape shape)) starts ∧
      ∀ rate, 0 < rate → rate * decay ≤ 1 → ∀ rates : ℕ → ℝ, (∀ step, 0 ≤ rates step) →
        (∀ step, rates step ≤ rate) → (∀ step, warm ≤ step → rates step = rate) →
        ∀ state : ℕ → AdamState (Coordinate (divisionShape shape)),
          MomentRun decays beta1 beta2 eps decay (programField activationBound Finset.univ) rates
            state → (state 0).params ∈ starts →
              Trapped activationBound tolerance fun step => (state step).params := by
  have flat (other : EuclideanSpace ℝ (Coordinate (divisionShape shape)))
      (zero : decayedPart decays other = 0) :=
    hessian_eq_zero_of_isLittleO (contDiff_meanLoss activationBound)
      (Silent.meanLoss_isLittleO ((decayedPart_eq_zero_iff other).1 zero) activationBound)
  have center_zero : decayedPart decays (silentStart (divisionShape shape)) = 0 :=
    (decayedPart_eq_zero_iff _).2 (silent_silentStart _)
  obtain ⟨radius, radius_pos, basin⟩ := exists_moment_basin (beta2 := beta2)
    (contDiff_meanLoss (shape := shape) activationBound) (fun other zero => (flat other zero).1)
    center_zero (flat _ center_zero).2 beta1_nonneg beta1_lt eps_pos decay_pos warm tolerance_pos
    (norm_programField_le activationBound Finset.univ)
  have continuous : Continuous fun start : Weights (divisionShape shape) =>
      (WithLp.toLp 2 start : EuclideanSpace ℝ (Coordinate (divisionShape shape))) :=
    PiLp.continuous_toLp 2 _
  refine ⟨(fun start => WithLp.toLp 2 start) ⁻¹' Metric.ball (silentStart (divisionShape shape))
    radius, Metric.isOpen_ball.preimage continuous, ?_, fun rate rate_pos small rates rates_nonneg
      rates_le settled state run member => ?_⟩
  · refine initialLaw_pos_of_mem_nhds decays variance_pos
      (witness := WithLp.ofLp (silentStart (divisionShape shape)))
      (fun coordinate free => ite_eq_right free) ?_
    exact continuous.continuousAt.preimage_mem_nhds (Metric.ball_mem_nhds _ radius_pos)
  · obtain ⟨stays, limit, zero, converges⟩ := basin rate rate_pos small rates rates_nonneg rates_le
      settled state run member
    have silent := (decayedPart_eq_zero_iff limit).1 zero
    refine ⟨fun step coordinate => ?_, WithLp.ofLp limit,
      ((PiLp.continuous_ofLp 2 _).tendsto limit).comp converges, fun question =>
        ⟨Silent.questionLogits_eq silent activationBound question,
          questionLoss_of_table_eq_zero activationBound
            (fun token channel => silent (.table token channel) rfl) question,
          Silent.not_largestLogit silent activationBound question⟩⟩
    exact (PiLp.norm_apply_le (WithLp.toLp 2 (state step).params - silentStart
      (divisionShape shape)) coordinate).trans_lt (mem_ball_iff_norm.1 (stays step))

/-- **The program's AdamW fails with positive probability, at every width**, if it sees the full
table at each update. -/
theorem program_fails_with_positive_probability (activationBound : ℝ)
    {beta1 beta2 eps decay tolerance : ℝ} (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1)
    (eps_pos : 0 < eps) (decay_pos : 0 < decay) (tolerance_pos : 0 < tolerance) (warmup : ℕ)
    {variance : Coordinate (divisionShape shape) → NNReal}
    (variance_pos : ∀ coordinate, decays coordinate → 0 < variance coordinate) :
    ∃ starts : Set (Weights (divisionShape shape)), IsOpen starts ∧
      0 < initialLaw decays variance (undecayedStart (divisionShape shape)) starts ∧
      ∀ rate, 0 < rate → rate * decay ≤ 1 → ∀ start ∈ starts,
        Trapped activationBound tolerance fun step =>
          (programRun ⟨rate, warmup, beta1, beta2, eps, decay⟩ activationBound Finset.univ start
            step).params := by
  obtain ⟨starts, isOpen, positive, trapped⟩ := exists_trapped_starts (shape := shape)
    (beta2 := beta2) activationBound beta1_nonneg beta1_lt eps_pos decay_pos tolerance_pos warmup
      variance_pos
  refine ⟨starts, isOpen, positive, fun rate rate_pos small start member => ?_⟩
  exact trapped rate rate_pos small _ (fun step => programRate_nonneg rate_pos.le _ _)
    (fun step => programRate_le rate_pos.le _ _)
    (fun step late => ite_eq_right (not_lt.2 (late.trans (Nat.le_succ step)))) _
    (momentRun_programRun ⟨rate, warmup, beta1, beta2, eps, decay⟩ activationBound Finset.univ
      start) member

/-- **A trapped run neither ends at right answers nor lets an offset or a gain escape.** -/
theorem Trapped.not_endsRightOrEscapes {activationBound bound : ℝ}
    {path : ℕ → Weights (divisionShape shape)}
    (trapped : Trapped activationBound (bound - 1) path) :
    ¬ EndsRightOrEscapes activationBound Finset.univ bound path := by
  obtain ⟨near, limit, converges, wrong⟩ := trapped
  rintro (⟨step, coordinate, free, reached⟩ | ⟨-, other, converges_other, right⟩)
  · have center : |silentStart (divisionShape shape) coordinate| ≤ 1 := by
      change |if decays coordinate then 0 else undecayedStart (divisionShape shape) coordinate| ≤ 1
      rw [ite_eq_right free]
      cases coordinate <;> simp [undecayedStart]
    have moved := near step coordinate
    have triangle := abs_sub_abs_le_abs_sub (path step coordinate)
      (silentStart (divisionShape shape) coordinate)
    linarith
  · rw [tendsto_nhds_unique converges_other converges] at right
    obtain ⟨question⟩ : Nonempty Question := ⟨((0, 1), 0)⟩
    have answered := right question (by simp only [Finset.mem_univ])
    exact (wrong question).2.2 answered

/-- **At the trained shape the start decides.** For small decays, `ε` and rates the full-batch AdamW
with the warmup `(t - 1) / warmup`, on the full table, ends at right answers or lets an offset or a
gain reach `bound` with positive probability; with positive probability it is trapped instead. -/
theorem trained_shape_start_decides {activationBound : ℝ} (bound_pos : 0 < activationBound)
    {variance : Coordinate trainedShape → NNReal}
    (variance_pos : ∀ coordinate, decays coordinate → 0 < variance coordinate) (warmup : ℕ)
    {beta1 beta2 : ℝ} (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) {bound : ℝ} (bound_gt : 1 < bound) :
    ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound → ∃ epsBound > 0,
      ∀ eps, 0 < eps → eps < epsBound → ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
        let path := fullBatchPath (shape := trainedShape) activationBound Finset.univ
          ⟨rate, warmup, beta1, beta2, eps, decay⟩
        0 < initialLaw decays variance (undecayedStart trainedShape)
            {start | EndsRightOrEscapes (shape := trainedShape) activationBound Finset.univ bound
              (path start)} ∧
          0 < initialLaw decays variance (undecayedStart trainedShape)
            {start | ¬ EndsRightOrEscapes (shape := trainedShape) activationBound Finset.univ bound
              (path start) ∧
                Trapped (shape := trainedShape) activationBound (bound - 1) (path start)} := by
  obtain ⟨decayBound, decayBound_pos, exists_eps⟩ := initialLaw_trained_endsRightOrEscapes_pos
    bound_pos variance_pos warmup beta1_nonneg beta1_lt beta2_nonneg beta2_lt bound
  refine ⟨decayBound, decayBound_pos, fun decay decay_pos decay_lt => ?_⟩
  obtain ⟨epsBound, epsBound_pos, exists_rate⟩ := exists_eps decay decay_pos decay_lt
  refine ⟨epsBound, epsBound_pos, fun eps eps_pos eps_lt => ?_⟩
  obtain ⟨rateBound, rateBound_pos, right⟩ :=
    exists_rate eps eps_pos eps_lt Finset.univ Finset.univ_nonempty
  obtain ⟨starts, -, positive, trapped⟩ := exists_trapped_starts (shape := trainedShape)
    (beta2 := beta2) activationBound beta1_nonneg beta1_lt eps_pos decay_pos
      (sub_pos.2 bound_gt) (warmup + 1) variance_pos
  refine ⟨min rateBound (1 / decay), by positivity, fun rate rate_pos rate_lt => ?_⟩
  have small : rate * decay ≤ 1 :=
    ((lt_div_iff₀ decay_pos).1 (rate_lt.trans_le (min_le_right _ _))).le
  refine ⟨right rate rate_pos (rate_lt.trans_le (min_le_left _ _)),
    positive.trans_le (measure_mono fun start member => ?_)⟩
  have held := trapped rate rate_pos small _ (fun step => Hyper.rateAt_nonneg rate_pos.le _)
    (fun step => Hyper.rateAt_le rate_pos.le _)
    (fun step late => Hyper.rateAt_of_lt (h := ⟨rate, warmup, beta1, beta2, eps, decay⟩) (by
      change warmup < step + 1 - 1
      omega)) _
    (momentRun_partialAdamRun ⟨rate, warmup, beta1, beta2, eps, decay⟩ decays
      (programField activationBound Finset.univ) start) member
  exact ⟨held.not_endsRightOrEscapes, held⟩

/-! The witnesses, with the constants of the runs. -/

example := program_fails_with_positive_probability (shape := trainedShape) 6 (beta1 := 9 / 10)
  (beta2 := 49 / 50) (eps := 1 / 10 ^ 8) (decay := 1 / 100) (tolerance := 1) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) one_pos 1000 (variance := 1) fun _ _ => one_pos

example := trained_shape_start_decides (activationBound := 6) (by norm_num) (variance := 1)
  (fun _ _ => one_pos) 1000 (beta1 := 9 / 10) (beta2 := 49 / 50) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) (bound := 2) (by norm_num)

example := exists_trapped_starts (shape := trainedShape) 6 (beta1 := 9 / 10) (beta2 := 49 / 50)
  (eps := 1 / 10 ^ 8) (decay := 1 / 100) (tolerance := 1) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) one_pos 1000 (variance := 1) fun _ _ => one_pos

end Transformer.CapriMilli.Wide
