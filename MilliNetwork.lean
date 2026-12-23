import Transformer.CapriMilli.V3.Training

/-!
# Target T7 for the network Capri-Milli v3

The network, its loss and its update are the definitions of `src/Transformer/CapriMilli/V3`, read
off `experiments/capri_milli_v3/capri_milli_v3.cu`. The three statements with `sorry` are

* `target_partialAdamW`: T7 for any analytic loss, as in `MilliTargets.lean` (track `milli-adam`);
* `target_analyticAt_meanLoss`: the loss of the network is analytic (track `milli-analytic`);
* `target_programRun`: T7 for the program's own schedule, whose warmup `t / warmup` is not the
  `(t - 1) / warmup` of `Hyper.rateAt`.

`target_milliNetwork` (every shape) and `target_milliNetwork_trained` (the shape and the constants
of the recorded runs) are proved here from the first two, `target_programRun_trained` from the
third. All of them hold for every set of seen triples, so for every nonempty one, whose
loss is the mean cross-entropy, and for every bound `c` of the activation, so for every `c > 0`.

What they do not say: `rateBound` is not computed, so nothing here places the rate `0.003` of the
runs below it; the field is the gradient on the full batch, not on 2048 windows; and a run without
end has no cooldown.
-/

open Filter Topology
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question)
open Transformer.Grokking.Protocol Transformer.Grokking.Protocol.AdamConvergence

namespace MilliNetwork

/-- **T7, for any analytic loss** (`MilliTargets.target_partialAdamW`, with the `partialAdamRun` of
`src`). -/
theorem target_partialAdamW {ι : Type*} [Fintype ι] {loss : EuclideanSpace ℝ ι → ℝ}
    (analytic : ∀ point, AnalyticAt ℝ loss point) (decays : ι → Bool)
    {damping : EuclideanSpace ℝ ι → ι → ℝ}
    (damping_pos : ∀ point i, 0 < damping point i) (damping_le : ∀ point i, damping point i ≤ 1)
    (damping_decayed : ∀ point i, decays i → damping point i = 1)
    (damping_lipschitz : ∀ i, LocallyLipschitz fun point => damping point i)
    {beta1 beta2 eps decay : ℝ} (warmup : ℕ)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (start : ι → ℝ) (inside : ∀ i, decays i → decay * |start i| < 1)
    (bound : ℝ) (below : ∀ i, ¬ decays i → |start i| < bound) :
    let slope : (ι → ℝ) → ι → ℝ := fun point i => gradient loss (WithLp.toLp 2 point) i
    let field : (ι → ℝ) → ι → ℝ := fun point i =>
      damping (WithLp.toLp 2 point) i * slope point i
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
      let run := partialAdamRun ⟨rate, warmup, beta1, beta2, eps, decay⟩ decays field start
      (∃ step i, ¬ decays i ∧ bound ≤ |(run step).params i|) ∨
      ∃ limit : ι → ℝ, Tendsto (fun step => (run step).params) atTop (𝓝 limit) ∧
        ∀ i, if decays i then decay * limit i = -(slope limit i / (|slope limit i| + eps))
          else slope limit i = 0 := by
  sorry

variable (shape : Shape) (activationBound : ℝ) (seen : Finset Question)

/-- **The training loss is analytic** in all the numbers of the network, at every checkpoint: every
root is of a number at least its `ε > 0`, and every logarithm and denominator is of a positive sum
of exponentials. -/
theorem target_analyticAt_meanLoss (point : EuclideanSpace ℝ (Coordinate (divisionShape shape))) :
    AnalyticAt ℝ (meanLoss (shape := shape) activationBound seen) point := by
  sorry

/-- **T7 for Capri-Milli v3 at every shape**: vocabulary `97`, and any numbers of heads, bands,
blocks, feed-forward units and passes. Start the table and the matrices in the box
`decay · |x| < 1` and the offsets and gains below `bound`. For every small rate, either an offset or
a gain reaches `bound`, or all the numbers of the network converge. The limit balances the decay
of the table and the matrices against the normalized gradient, and the gradient of the offsets
and gains is `0` there. -/
theorem target_milliNetwork {beta1 beta2 eps decay : ℝ} (warmup : ℕ)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (start : Weights (divisionShape shape)) (inside : ∀ i, decays i → decay * |start i| < 1)
    (bound : ℝ) (below : ∀ i, ¬ decays i → |start i| < bound) :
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
  target_partialAdamW (target_analyticAt_meanLoss shape activationBound seen) decays
    (fun _ => offsetDamping_pos _) (fun _ => offsetDamping_le_one _)
    (fun _ _ => offsetDamping_of_decays _)
    (locallyLipschitz_offsetDamping (target_analyticAt_meanLoss shape activationBound seen))
    warmup beta1_nonneg beta1_lt beta2_nonneg beta2_lt eps_pos decay_pos start inside bound below

/-- **T7 for the recorded runs' network**: 4 blocks, width 128 in 4 heads, 128 feed-forward units,
one pass, `405664` numbers (`card_coordinate_trained`), `c = 6`, `β₁ = 0.9`, `β₂ = 0.98`,
`ε = 10⁻⁸`, decay `0.01` and 1000 updates of warmup (`trainedHyper`). The box of the
table and the matrices is `|x| < 100`. The program as it stands has `c = 6`; the runs were recorded
with `c = 6.07676355567`, which `target_milliNetwork` covers. -/
theorem target_milliNetwork_trained (start : Weights trainedShape)
    (inside : ∀ i, decays i → |start i| < 100) (bound : ℝ)
    (below : ∀ i, ¬ decays i → |start i| < bound) :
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
  target_milliNetwork trainedShape 6 seen 1000 (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) start
    (fun i decayed => by linarith [inside i decayed]) bound below

/-- **T7 for the program's own run**, with its warmup `t / warmup` (`programRate`), at every
shape. -/
theorem target_programRun {beta1 beta2 eps decay : ℝ} (warmup : ℕ)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (start : Weights (divisionShape shape)) (inside : ∀ i, decays i → decay * |start i| < 1)
    (bound : ℝ) (below : ∀ i, ¬ decays i → |start i| < bound) :
    let slope : Weights (divisionShape shape) → Weights (divisionShape shape) := fun point i =>
      gradient (meanLoss activationBound seen) (WithLp.toLp 2 point) i
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
      let run := programRun ⟨rate, warmup, beta1, beta2, eps, decay⟩ activationBound seen start
      (∃ step i, ¬ decays i ∧ bound ≤ |(run step).params i|) ∨
      ∃ limit : Weights (divisionShape shape),
        Tendsto (fun step => (run step).params) atTop (𝓝 limit) ∧
        ∀ i, if decays i then decay * limit i = -(slope limit i / (|slope limit i| + eps))
          else slope limit i = 0 := by
  sorry

/-- **T7 for the program's own run at the recorded shape and constants.** -/
theorem target_programRun_trained (start : Weights trainedShape)
    (inside : ∀ i, decays i → |start i| < 100) (bound : ℝ)
    (below : ∀ i, ¬ decays i → |start i| < bound) :
    let slope : Weights trainedShape → Weights trainedShape := fun point i =>
      gradient (meanLoss (shape := trainedShape) 6 seen) (WithLp.toLp 2 point) i
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
      let run := programRun (shape := trainedShape) (trainedHyper rate) 6 seen start
      (∃ step i, ¬ decays i ∧ bound ≤ |(run step).params i|) ∨
      ∃ limit : Weights trainedShape, Tendsto (fun step => (run step).params) atTop (𝓝 limit) ∧
        ∀ i, if decays i then
            1 / 100 * limit i = -(slope limit i / (|slope limit i| + 1 / 10 ^ 8))
          else slope limit i = 0 :=
  target_programRun trainedShape 6 seen 1000 (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) start
    (fun i decayed => by linarith [inside i decayed]) bound below

/-- The hypotheses hold for a start as the program's: offsets `0`, gains `1`, and a table and
matrices of any size below `100`, here `1 / 8`. -/
example (seen : Finset Question) := target_milliNetwork_trained seen
  (fun | .offset _ => 0 | .gain _ _ => 1 | _ => 1 / 8)
  (fun i _ => by cases i <;> norm_num) 2 fun i _ => by cases i <;> norm_num

end MilliNetwork
