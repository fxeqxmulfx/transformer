module

public import Transformer.CapriMilli.V3.AnalyticDamping
public import Transformer.Grokking.Protocol.AdamConvergence.RateBound
public import Transformer.Grokking.Protocol.AdamConvergence.RateLoss

/-!
# Where Capri-Milli v3 can come to rest at the rate of its runs

Source: `experiments/capri_milli_v3/capri_milli_v3.cu` and `experiments/capri_milli_v2`
(`finish_backward`, `adamw`); `experiments/capri_milli_v3/README.md`, *Division*. The network, its
mean loss and its update are the definitions of `Transformer.CapriMilli.V3`. The update after the
warmup is `partialAdamStep` on `programField`, so a run of the program continues as `adamTail`
(`programRun_add`).

For almost every state of the parameters and both moments at any update after the warmup, if the
run that the program continues from it on the full batch converges to a checkpoint, the second
derivative of the training loss there is, along every direction `d`, at most
`∑ allowedCurvature · d²` and at least `-∑ penaltyCurvature · d²` (`ae_milli_window`). At the rate
`0.003` of the runs of the network, along one offset of LeRoPE or one gain of SSMax it is at most
`19 / 150000 ≈ 1.27 · 10⁻⁴`, and along one weight `|x| ≤ 10` of the table or the matrices at most
`1.6 · 10⁻⁴` (`ae_milli_trained`).

What it does not say.

* It is a necessary condition for a rest point, right answers or not. A checkpoint that answers
  every question and is sharper than this in some direction is not where such a run ends; a flat
  one may answer wrongly, and nothing here says that the run converges.
* A run from the program's own start has a state in a null set, as every single run has. The
  statement covers a run whose state is perturbed at one update by a random vector with a density.
* The program draws 2048 windows for an update and lowers the rate to `0` over the last tenth of
  its updates. Here every update sees the full batch and the rate stays.
* The bound can be checked on given weights, with the diagonal or the largest eigenvalue of the
  Hessian. It has not been checked for the recorded checkpoints, and no checkpoint is shown here to
  satisfy or to violate it.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Filter Topology MeasureTheory Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question)

variable {shape : Shape} {hyper : Hyper}

/-- **After the warmup a run of the program continues as `adamTail`.** -/
theorem programRun_add (warmup_pos : 0 < hyper.warmup) (activationBound : ℝ)
    (seen : Finset Question) (initial : Weights (divisionShape shape)) {start : ℕ}
    (late : hyper.warmup ≤ start) (count : ℕ) :
    programRun hyper activationBound seen initial (start + count) =
      adamTail hyper decays (programField activationBound seen) start
        (programRun hyper activationBound seen initial start) count := by
  induction count with
  | zero => rfl
  | succ count previous =>
    rw [← add_assoc, programRun, previous, adamTail,
      programStep_eq_partialAdamStep (programRate_eq_rateAt warmup_pos (by omega))]

/-- Where the gradient of the offsets vanishes the cap is inactive nearby. -/
lemma eventually_offsetDamping_eq_one {loss : EuclideanSpace ℝ (Coordinate shape) → ℝ}
    (smooth : ContDiff ℝ 2 loss) {point : EuclideanSpace ℝ (Coordinate shape)}
    (critical : ∀ i, ¬ decays i → gradient loss point i = 0) :
    ∀ᶠ other in 𝓝 point, ∀ i, offsetDamping (WithLp.ofLp (gradient loss other)) i = 1 := by
  have entry (band : Capri.Band shape.toShape) :
      Continuous fun other => gradient loss other (.offset band) :=
    (EuclideanSpace.proj (Coordinate.offset band) :
      EuclideanSpace ℝ (Coordinate shape) →L[ℝ] ℝ).continuous.comp
        (Landscape.SaddleAvoidance.contDiff_gradient smooth).continuous
  have total : Continuous fun other => ∑ band, gradient loss other (.offset band) ^ 2 :=
    continuous_finsetSum _ fun band _ => (entry band).pow 2
  have zero : ∑ band, gradient loss point (.offset band) ^ 2 = 0 :=
    Finset.sum_eq_zero fun band _ => by
      rw [critical (.offset band) Bool.false_ne_true, sq, mul_zero]
  have small : ∀ᶠ other in 𝓝 point, ∑ band, gradient loss other (.offset band) ^ 2 < 1 :=
    (total.tendsto point).eventually_lt_const (by rw [zero]; exact one_pos)
  filter_upwards [small] with other below i
  exact offsetDamping_eq_one below.le i

/-- **The window for Capri-Milli v3**, at every shape, activation bound and set of seen triples. For
almost every state at any update `start`, if the run that `adamTail` continues from it on the full
batch converges to a checkpoint, the second derivative of the training loss there lies, along every
direction, between the two sums of the constants and the checkpoint. For `start ≥ warmup` this run
is the program's (`programRun_add`). For an earlier `start` the rest of its warmup is that of
openai/grok, `(t - 1) / warmup`, and not the program's `t / warmup`. -/
theorem ae_milli_window (steady : SteadyHyper hyper) (activationBound : ℝ) (seen : Finset Question)
    (start : ℕ) :
    ∀ᵐ triple : MomentSpace (Coordinate (divisionShape shape)), (∀ i, 0 ≤ triple.2.2 i) →
      ∀ limit : Weights (divisionShape shape),
      Tendsto (fun count => (adamTail hyper decays (programField activationBound seen) start
        (stateOf triple) count).params) atTop (𝓝 limit) →
      ∀ direction : Weights (divisionShape shape),
      -∑ i, penaltyCurvature hyper.eps (coordinateDecay hyper.decay decays i) (limit i) *
          direction i ^ 2 ≤
        deriv (deriv fun time : ℝ => meanLoss (shape := shape) activationBound seen
          (WithLp.toLp 2 (limit + time • direction))) 0 ∧
      deriv (deriv fun time : ℝ => meanLoss (shape := shape) activationBound seen
          (WithLp.toLp 2 (limit + time • direction))) 0 ≤
        ∑ i, allowedCurvature hyper (coordinateDecay hyper.decay decays i) (limit i) *
          direction i ^ 2 := by
  have smooth : ContDiff ℝ 2 (meanLoss (shape := shape) activationBound seen) :=
    contDiff_iff_contDiffAt.2 fun point =>
      (analyticAt_meanLoss activationBound seen point).contDiffAt
  exact ae_loss_window steady smooth decays (fun _ => offsetDamping_pos _)
    (fun i => (locallyLipschitz_meanLoss_damping activationBound seen i).continuous)
    (fun _ critical => eventually_offsetDamping_eq_one smooth critical) start

/-- **At the rate `0.003` of the runs of Capri-Milli v3** (4 blocks, width 128, one pass, `c = 6`,
`trainedHyper`): for almost every state at any update, if the run that continues from it on the full
batch converges to a checkpoint, the second derivative of the training loss there is at most
`19 / 150000` along every offset and every gain, and at most `16 / 10⁵` along every entry
`|x| ≤ 10` of the table and the matrices. From update `1000` on the run is the program's without
minibatches and cooldown; before, its warmup is that of openai/grok (`ae_milli_window`). -/
theorem ae_milli_trained (seen : Finset Question) (start : ℕ) :
    ∀ᵐ triple : MomentSpace (Coordinate trainedShape), (∀ i, 0 ≤ triple.2.2 i) →
      ∀ limit : Weights trainedShape,
      Tendsto (fun count => (adamTail (trainedHyper (3 / 1000)) decays
        (programField (shape := trainedShape) 6 seen) start (stateOf triple) count).params) atTop
          (𝓝 limit) →
      ∀ i, let bend := deriv (deriv fun time : ℝ => meanLoss (shape := trainedShape) 6 seen
          (WithLp.toLp 2 (limit + time • Pi.single i 1))) 0
        (¬ decays i → bend ≤ 19 / 150000) ∧ (decays i → |limit i| ≤ 10 → bend ≤ 16 / 10 ^ 5) := by
  have steady : SteadyHyper (trainedHyper (3 / 1000)) :=
    steadyHyper_recorded (rate := 3 / 1000) (by norm_num) (by norm_num)
  filter_upwards [ae_milli_window (shape := trainedShape) steady 6 seen start] with triple window
    nonneg limit tends i
  have upper := (window nonneg limit tends (Pi.single i 1)).2
  simp only [Pi.single_apply, ite_pow, one_pow, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true,
    zero_pow, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ite_true] at upper
  refine ⟨fun free => ?_, fun decayed small => ?_⟩
  · rw [coordinateDecay, ite_eq_right free] at upper
    exact upper.trans (allowedCurvature_slow _).le
  · rw [coordinateDecay, ite_eq_left decayed] at upper
    exact upper.trans (allowedCurvature_decayed_le small)

/-! The witnesses: the trained shape, the constants of the runs, and the start with the offsets `0`,
the gains `1` and a table and matrices of `1/8`; the loss `0` for the cap. -/

example (seen : Finset Question) := programRun_add (shape := trainedShape)
  (hyper := trainedHyper (3 / 1000)) (by norm_num [trainedHyper]) 6 seen
  (fun | .offset _ => 0 | .gain _ _ => 1 | _ => 1 / 8) (start := 1000) (by simp [trainedHyper]) 7

example := eventually_offsetDamping_eq_one (shape := trainedShape) (loss := fun _ => 0)
  contDiff_const (point := 0) fun i _ => by simp

example (seen : Finset Question) := ae_milli_window (shape := trainedShape) steadyHyper_source 6
  seen 1000

example (seen : Finset Question) := ae_milli_trained seen 1000

end Transformer.Grokking.Protocol.AdamConvergence
