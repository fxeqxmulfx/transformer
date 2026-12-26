module

public import Transformer.CapriMilli.V3.AnalyticDamping
public import Transformer.CapriMilli.V3.ConvergenceSchedule
public import Transformer.CapriMilli.V3.StaysRuns

/-!
# Convergence of the training of Capri-Milli v3 on (a / b + c) mod 97

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference` and `train_division`, and
`experiments/capri_milli_v2/capri_milli_v2.cu`, `wsd`, `finish_backward` and `adamw`, which v3
reuses. The network, the loss and the update are those of `V3.Defs`, `V3.Division` and
`V3.Training`, in real arithmetic, and every update sees all seen triples.

* `partialAdamRun_converges`: for every shape, every set of seen triples, every bound of the
  activation and every small rate, **either an offset of LeRoPE or a gain of SSMax reaches `bound`,
  or all the numbers of the network converge**, to a point where the decay of the table and the
  matrices balances the normalized gradient and the gradient of the offsets and gains is `0`.
  `partialAdamRun_converges_trained` has the shape and the constants of the recorded runs.
* `programRun_converges`, `programRun_converges_trained`: the same with the program's own warmup,
  `t / warmup` at update `t` instead of `(t - 1) / warmup`.

The proof is analytic: the loss is an analytic function of all the numbers of the network
(`analyticAt_meanLoss`), AdamW lowers `loss + ε Σ h` up to the memory of its moments, and a
Łojasiewicz inequality holds at every point (`partialAdamW_converges`, `scheduledAdamW_converges`).
No run is replayed. `ConvergenceDecayed` has the variant without an alternative.

**What this does not cover.**

* *The first alternative.* Nothing here shows that the offsets and the gains stay below `bound`. On
  the loss `x` of one undecayed number that number passes every bound
  (`exists_le_abs_partialAdamRun`).
* *Minibatches.* An update of the program sees `2048` drawn windows, not all seen triples. For
  minibatches the statement is false: on two parabolas in turn AdamW converges from no start and at
  no constant rate (`not_tendsto_adamRun_pair`). This network, on windows drawn uniformly from at
  least `103015` seen triples, almost surely does not converge if its training loss is again and
  again at most a level under `log 97` (`ae_not_tendsto_of_loss_lt`).
* *The learning rate of the runs.* `rateBound` is positive and not computed. The one that the proof
  takes is at most `ε / (8 (L + 1))` for a Lipschitz constant `L ≥ 0`, that is `1.25 · 10⁻⁹` or
  less at `ε = 10⁻⁸`. The runs had `0.003` or `0.01`, and nothing here is about these rates.
* *Floating point.* The program computes in BF16 and FP32.
* *SiLU.* The activation here is the bounded SiLU, for any real bound. The ten seeds of
  `experiments/capri_milli_convergence/task.md` have SiLU itself; `ActivationTraining` is for them.
* *The cooldown.* The program lowers its rate to `0` over the last tenth of its updates. The runs
  here have no end and keep the peak rate after the warmup.
* *The answers.* A critical point need not answer a single triple: the zero checkpoint is critical
  (`questionSlopes_zero`) and gives all classes the logit `0` (`logits_of_table_eq_zero`). The
  recorded runs at the rate `0.01` ended with 16%, 1.7% and 14% of the held-out triples right
  (`experiments/capri_milli_v3/README.md`, `bounded-silu`, seeds 0, 1 and 2); for the reasons above
  they are no instances of the theorems. `StaysRight` has a condition under which the seen triples
  stay right. For the held-out triples there is none here.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Filter Topology
open Grokking.FlatSpectrum.DivisionSum (Question)
open Grokking.Protocol.AdamConvergence

variable {shape : Shape} {beta1 beta2 eps decay : ℝ} (activationBound : ℝ) (seen : Finset Question)

/-- **Convergence of the training of Capri-Milli v3 at every shape**: vocabulary `97`, and any
numbers of heads, bands, blocks, feed-forward units and passes. Start the table and the matrices
in the box `decay · |x| < 1`. For every small rate, either an offset or a gain reaches `bound`, or
all the numbers of the network converge. The limit balances the decay of the table and
the matrices against the normalized gradient, and the gradient of the offsets and gains is `0`
there. An offset or a gain that starts at `bound` or above reaches it at step `0`. -/
theorem partialAdamRun_converges (warmup : ℕ) (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1)
    (beta2_nonneg : 0 ≤ beta2) (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (start : Weights (divisionShape shape)) (inside : ∀ i, decays i → decay * |start i| < 1)
    (bound : ℝ) :
    let slope : Weights (divisionShape shape) → Weights (divisionShape shape) := fun point i =>
      gradient (meanLoss activationBound seen) (WithLp.toLp 2 point) i
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
      let run := partialAdamRun ⟨rate, warmup, beta1, beta2, eps, decay⟩ decays
        (programField activationBound seen) start
      (∃ step i, ¬ decays i ∧ bound ≤ |(run step).params i|) ∨
      ∃ limit : Weights (divisionShape shape),
        Tendsto (fun step => (run step).params) atTop (𝓝 limit) ∧
        ∀ i, if decays i then decay * limit i = -(slope limit i / (|slope limit i| + eps))
          else slope limit i = 0 :=
  partialAdamW_converges (analyticAt_meanLoss activationBound seen) decays
    (fun _ => offsetDamping_pos _) (fun _ => offsetDamping_le_one _)
    (fun _ _ => offsetDamping_of_decays _) (locallyLipschitz_meanLoss_damping activationBound seen)
    warmup beta1_nonneg beta1_lt beta2_nonneg beta2_lt eps_pos decay_pos start inside bound

/-- **Convergence for the recorded runs' network**: 4 blocks, width 128 in 4 heads, 128
feed-forward units, one pass, `405664` numbers (`card_coordinate_trained`), `c = 6`, `β₁ = 0.9`,
`β₂ = 0.98`, `ε = 10⁻⁸`, decay `0.01` and 1000 updates of warmup (`trainedHyper`). The box of the
table and the matrices is `|x| < 100`. The program as it stands has `c = 6`; the runs were recorded
with `c = 6.07676355567`, which `partialAdamRun_converges` covers. -/
theorem partialAdamRun_converges_trained (start : Weights trainedShape)
    (inside : ∀ i, decays i → |start i| < 100) (bound : ℝ) :
    let slope : Weights trainedShape → Weights trainedShape := fun point i =>
      gradient (meanLoss (shape := trainedShape) 6 seen) (WithLp.toLp 2 point) i
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
      let run := partialAdamRun (trainedHyper rate) decays
        (programField (shape := trainedShape) 6 seen) start
      (∃ step i, ¬ decays i ∧ bound ≤ |(run step).params i|) ∨
      ∃ limit : Weights trainedShape, Tendsto (fun step => (run step).params) atTop (𝓝 limit) ∧
        ∀ i, if decays i then
            1 / 100 * limit i = -(slope limit i / (|slope limit i| + 1 / 10 ^ 8))
          else slope limit i = 0 :=
  partialAdamRun_converges (shape := trainedShape) 6 seen 1000 (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) start
    (fun i decayed => by linarith [inside i decayed]) bound

/-- **Convergence of the program's own run**, with its warmup `t / warmup` (`programRate`), at every
shape. -/
theorem programRun_converges (warmup : ℕ) (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1)
    (beta2_nonneg : 0 ≤ beta2) (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (start : Weights (divisionShape shape)) (inside : ∀ i, decays i → decay * |start i| < 1)
    (bound : ℝ) :
    let slope : Weights (divisionShape shape) → Weights (divisionShape shape) := fun point i =>
      gradient (meanLoss activationBound seen) (WithLp.toLp 2 point) i
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
      let run := programRun ⟨rate, warmup, beta1, beta2, eps, decay⟩ activationBound seen start
      (∃ step i, ¬ decays i ∧ bound ≤ |(run step).params i|) ∨
      ∃ limit : Weights (divisionShape shape),
        Tendsto (fun step => (run step).params) atTop (𝓝 limit) ∧
        ∀ i, if decays i then decay * limit i = -(slope limit i / (|slope limit i| + eps))
          else slope limit i = 0 := by
  intro slope
  have analytic := analyticAt_meanLoss (shape := shape) activationBound seen
  have lipschitz := locallyLipschitz_meanLoss_damping (shape := shape) activationBound seen
  obtain ⟨radius, -, radius_lt, start_le, -⟩ :=
    exists_partialRadius analytic lipschitz eps_pos decay_pos inside bound
  obtain ⟨rateBound, rateBound_pos, converges⟩ := scheduledAdamW_converges analytic
    (fun _ => offsetDamping_pos _) (fun _ => offsetDamping_le_one _)
    (fun _ _ => offsetDamping_of_decays _) lipschitz beta1_nonneg beta1_lt beta2_nonneg beta2_lt
    eps_pos decay_pos radius_lt bound
  refine ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt => ?_⟩
  exact converges (programRate rate warmup) (fun update =>
    ⟨(programRate_mem rate_pos.le warmup update).1,
      (programRate_mem rate_pos.le warmup update).2.trans rate_lt.le⟩) rate rate_pos
    ((eventually_ge_atTop warmup).mono fun _ late => (ite_eq_right late.not_gt).ge) _
    (isMinibatchPath_programRun (hyper := ⟨rate, warmup, beta1, beta2, eps, decay⟩) beta2_nonneg
      beta2_lt.le activationBound seen start) start_le

/-- **Convergence of the program's own run at the recorded shape and constants.** -/
theorem programRun_converges_trained (start : Weights trainedShape)
    (inside : ∀ i, decays i → |start i| < 100) (bound : ℝ) :
    let slope : Weights trainedShape → Weights trainedShape := fun point i =>
      gradient (meanLoss (shape := trainedShape) 6 seen) (WithLp.toLp 2 point) i
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
      let run := programRun (shape := trainedShape) (trainedHyper rate) 6 seen start
      (∃ step i, ¬ decays i ∧ bound ≤ |(run step).params i|) ∨
      ∃ limit : Weights trainedShape, Tendsto (fun step => (run step).params) atTop (𝓝 limit) ∧
        ∀ i, if decays i then
            1 / 100 * limit i = -(slope limit i / (|slope limit i| + 1 / 10 ^ 8))
          else slope limit i = 0 :=
  programRun_converges (shape := trainedShape) 6 seen 1000 (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) start
    (fun i decayed => by linarith [inside i decayed]) bound

/-! The witnesses: a start as the program's, with the offsets `0`, the gains `1`, and a table and
matrices of any size below `100`, here `1 / 8`; and the same start for a small network of two passes
with the bound `6.07676355567` of the recorded runs. -/

example (seen : Finset Question) := partialAdamRun_converges_trained seen
  (fun | .offset _ => 0 | .gain _ _ => 1 | _ => 1 / 8) (fun i _ => by cases i <;> norm_num) 2

example (seen : Finset Question) := programRun_converges_trained seen
  (fun | .offset _ => 0 | .gain _ _ => 1 | _ => 1 / 8) (fun i _ => by cases i <;> norm_num) 2

example (seen : Finset Question) := partialAdamRun_converges (shape := ⟨⟨2, 1, 1, 2, 3, some 5⟩, 2⟩)
  (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1 / 10 ^ 8) (decay := 1) (6.07676355567) seen 10
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) one_pos
  (fun | .offset _ => 0 | .gain _ _ => 1 | _ => 1 / 8)
  (fun i decayed => by cases i <;> first | exact absurd decayed Bool.false_ne_true | norm_num) 2

example (seen : Finset Question) := programRun_converges (shape := ⟨⟨2, 1, 1, 2, 3, some 5⟩, 2⟩)
  (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1 / 10 ^ 8) (decay := 1) (6.07676355567) seen 10
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) one_pos
  (fun | .offset _ => 0 | .gain _ _ => 1 | _ => 1 / 8)
  (fun i decayed => by cases i <;> first | exact absurd decayed Bool.false_ne_true | norm_num) 2

end Transformer.CapriMilli.V3
