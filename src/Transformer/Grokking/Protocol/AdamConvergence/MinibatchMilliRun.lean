module

public import Transformer.Grokking.Protocol.AdamConvergence.MinibatchFullBatch
public import Transformer.Grokking.Protocol.AdamConvergence.MinibatchMilli
public import Transformer.Grokking.Protocol.AdamConvergence.MinibatchMilliUpdate

/-!
# Capri-Milli v3 on batches of drawn windows: a limit of the run has learned nothing

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `train_division`, with `triple_windows` of
`experiments/capri_milli_v2/capri_milli_v2.cu`. The run is `drawnRun` of `MinibatchMilliUpdate`, the
program's in real arithmetic without the cooldown. The windows of all updates are drawn
independently and uniformly from the seen triples: `2048` an update from `451632` in the recorded
runs, which the program picks by a hash.

**For every shape, number of passes and activation bound, almost surely, for all constants of T7 and
all starts at once: if the run converges, then at its limit all 97 classes have the logit `0` on
every seen triple, and the training loss is `log 97`, that of a uniform guess**
(`ae_logits_eq_zero_of_tendsto`). So a run whose training loss is again and again below a level
under `log 97` does not converge (`ae_not_tendsto_of_loss_lt`). T7, for the gradient of the full
batch, does not carry over to the program's batches: at a constant rate a run that has learned
something keeps moving.

The proof is exact and uses no size of anything. At a limit all seen triples have one gradient
(`MinibatchSamples`), and a checkpoint where they do has learned nothing (`MinibatchMilli`).
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology MeasureTheory Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer)

variable {shape : Shape}

/-- Every set of triples is an event. -/
instance : DiscreteMeasurableSpace (ZMod 97)ˣ :=
  ⟨fun names => ⟨Units.val '' names, trivial, Set.preimage_image_eq names Units.val_injective⟩⟩

/-- **At a limit of the drawn run all seen triples have one gradient**, almost surely, for all
constants of T7, all starts and all limits at once. -/
theorem ae_questionSlopes_eq_of_tendsto (activationBound : ℝ) {seen : Finset Question}
    (nonempty : seen.Nonempty) {size : ℕ} (size_pos : 0 < size) :
    ∀ᵐ draws ∂Measure.infinitePi fun _ : ℕ => Measure.pi fun _ : Fin size =>
        Measure.uniformOfFinset seen,
      ∀ (hyper : Hyper) (start limit : Weights (divisionShape shape)), hyper.Regular →
        Tendsto (fun step => (drawnRun hyper activationBound draws start step).params) atTop
          (𝓝 limit) → ∀ first ∈ seen, ∀ second ∈ seen,
            questionSlopes activationBound first limit =
              questionSlopes activationBound second limit := by
  have := isProbabilityMeasure_uniformOfFinset nonempty
  filter_upwards [ae_sample_slopes_eq (Measure.uniformOfFinset seen) size_pos isOffset
    (questionSlopes (shape := shape) activationBound)] with draws same hyper start limit regular
      converges first first_seen second second_seen
  refine (same hyper _ _ _ limit regular (tendsto_programRate _ _) (fun coordinate offset => ?_)
    (isMinibatchPath_scheduledAdamRun _ _ _ _ _ _ start) converges fun question coordinate =>
      (continuous_questionSlopes activationBound question coordinate).continuousAt).1 first second
        (uniformOfFinset_singleton_ne_zero first_seen)
        (uniformOfFinset_singleton_ne_zero second_seen)
  cases coordinate <;> first | rfl | exact absurd offset Bool.false_ne_true

/-- **A limit of the drawn run has learned nothing**: almost surely, if the run converges, then at
the limit all 97 classes have the logit `0` on every seen triple, and the training loss is `log 97`.
-/
theorem ae_logits_eq_zero_of_tendsto (activationBound : ℝ) {seen : Finset Question}
    (many : 103015 ≤ seen.card) {size : ℕ} (size_pos : 0 < size) :
    ∀ᵐ draws ∂Measure.infinitePi fun _ : ℕ => Measure.pi fun _ : Fin size =>
        Measure.uniformOfFinset seen,
      ∀ (hyper : Hyper) (start limit : Weights (divisionShape shape)), hyper.Regular →
        Tendsto (fun step => (drawnRun hyper activationBound draws start step).params) atTop
          (𝓝 limit) → (∀ question ∈ seen, questionLogits activationBound limit question = 0) ∧
            meanLoss activationBound seen (WithLp.toLp 2 limit) = Real.log 97 := by
  filter_upwards [ae_questionSlopes_eq_of_tendsto (shape := shape) activationBound
    (Finset.card_pos.1 (by omega)) size_pos] with draws same hyper start limit regular converges
  have common := same hyper start limit regular converges
  exact ⟨fun question member => logits_eq_zero_of_common_slopes many common member,
    meanLoss_eq_log_of_common_slopes many common⟩

/-- **A run that has learned something does not converge**: almost surely, for all constants of T7
and all starts at once, a run whose training loss is below some `level < log 97` at infinitely many
updates has no limit. -/
theorem ae_not_tendsto_of_loss_lt (activationBound : ℝ) {seen : Finset Question}
    (many : 103015 ≤ seen.card) {size : ℕ} (size_pos : 0 < size) :
    ∀ᵐ draws ∂Measure.infinitePi fun _ : ℕ => Measure.pi fun _ : Fin size =>
        Measure.uniformOfFinset seen,
      ∀ (hyper : Hyper) (start : Weights (divisionShape shape)) (level : ℝ), hyper.Regular →
        level < Real.log 97 → (∃ᶠ step in atTop, meanLoss activationBound seen
          (WithLp.toLp 2 (drawnRun hyper activationBound draws start step).params) ≤ level) →
        ∀ limit, ¬ Tendsto (fun step => (drawnRun hyper activationBound draws start step).params)
          atTop (𝓝 limit) := by
  filter_upwards [ae_logits_eq_zero_of_tendsto (shape := shape) activationBound many size_pos]
    with draws unlearned hyper start level regular below often limit converges
  have loss := (unlearned hyper start limit regular converges).2
  have losses :=
    (analyticAt_meanLoss activationBound seen (WithLp.toLp 2 limit)).continuousAt.tendsto.comp
      ((PiLp.continuous_toLp 2 _).tendsto limit |>.comp converges)
  rw [loss] at losses
  obtain ⟨step, small, large⟩ :=
    (often.and_eventually (losses.eventually (lt_mem_nhds below))).exists
  exact absurd small (not_le.2 large)

/-! The witnesses, at the trained shape with the `2048` windows of an update and all triples seen,
or a single one for the first theorem. -/

example := ae_questionSlopes_eq_of_tendsto (shape := trainedShape) 6
  (Finset.singleton_nonempty ((0, 1), 0)) (size := 2048) (by norm_num)

example := ae_logits_eq_zero_of_tendsto (shape := trainedShape) 6 (seen := Finset.univ)
  (by rw [Finset.card_univ, Grokking.FlatSpectrum.DivisionSum.card_question]; norm_num)
  (size := 2048) (by norm_num)

example := ae_not_tendsto_of_loss_lt (shape := trainedShape) 6 (seen := Finset.univ)
  (by rw [Finset.card_univ, Grokking.FlatSpectrum.DivisionSum.card_question]; norm_num)
  (size := 2048) (by norm_num)

end Transformer.Grokking.Protocol.AdamConvergence
