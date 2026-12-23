module

public import Transformer.CapriMilli.V3.StaysRuns
public import Transformer.Grokking.Protocol.AdamConvergence.PartialConvergence

/-!
# Training keeps the right answers: the limit of the run

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, and
`experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw`; `MilliTargets.lean`, target T7
(`partialAdamW_converges`), for the convergence of the run. The arithmetic is real and every update
sees all seen triples.

`largestLogit_of_tendsto`: if the mean loss stays at most `level < log 2 / N` from some update on
and the parameters converge, then the limit answers all `N` seen triples right. The mean loss is
continuous, so at the limit it is at most `level` too; the strict inequality between `level` and
`log 2 / N` is what survives the limit. For any schedule of rates.

`exists_rateBound_right_limit` joins this with T7. For a small constant rate after the warmup,
either an offset or a gain reaches `bound`, or the parameters converge to a critical point. In the
second case, if the energy was below `log 2 / N` after some update, all seen triples are right after
every later update and at the limit.

As in `StaysRight`, that the energy falls below `log 2 / N` is a hypothesis, `rateBound` is not
computed, and nothing is said about the triples outside `seen`: the limit may answer them wrong.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Filter Topology
open Grokking.FlatSpectrum.DivisionSum (Question)
open Grokking.Protocol.AdamConvergence

variable {shape : Shape}

/-- **The limit of a run whose loss stays below `log 2 / N` answers the seen triples right.** -/
theorem largestLogit_of_tendsto {activationBound : ℝ} {seen : Finset Question}
    {path : ℕ → Weights (divisionShape shape)} {limit : Weights (divisionShape shape)}
    (converges : Tendsto path atTop (𝓝 limit)) {level : ℝ} (small : level < Real.log 2 / seen.card)
    {first : ℕ}
    (below : ∀ later ≥ first, meanLoss activationBound seen (WithLp.toLp 2 (path later)) ≤ level) :
    ∀ question ∈ seen, LargestLogit activationBound limit question := by
  have continuous := (analyticAt_meanLoss (shape := shape) activationBound seen
    (WithLp.toLp 2 limit)).continuousAt
  have losses : Tendsto (fun step => meanLoss activationBound seen (WithLp.toLp 2 (path step)))
      atTop (𝓝 (meanLoss activationBound seen (WithLp.toLp 2 limit))) :=
    continuous.tendsto.comp (((PiLp.continuous_toLp 2 _).tendsto limit).comp converges)
  exact largestLogit_of_meanLoss_lt ((le_of_tendsto losses
    ((eventually_ge_atTop first).mono below)).trans_lt small)

/-- **The run of target T7 keeps the right answers, and so does its limit.** Capri-Milli v3 at any
shape, full-batch AdamW with warmup and then a constant rate, from any start whose table and
matrices are in the open box of the decay. For every small rate, either an offset or a gain
reaches `bound`, or the parameters converge to a point where the table and the matrices balance the
decay against the normalized gradient and the gradient of the offsets and the gains is `0`. In the
second case, if the energy written out here is below `log 2 / N` after some update `first`, all `N`
seen triples have their strictly largest logit at `a / b + c` after every update from `first` on and
at the limit. -/
theorem exists_rateBound_right_limit (activationBound : ℝ) (seen : Finset Question)
    {beta1 beta2 eps decay weight : ℝ} (warmup : ℕ) (beta1_nonneg : 0 ≤ beta1)
    (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2) (beta2_lt : beta2 < 1) (eps_pos : 0 < eps)
    (decay_pos : 0 < decay)
    (start : Weights (divisionShape shape))
    (inside : ∀ coordinate, decays coordinate → decay * |start coordinate| < 1) (bound : ℝ)
    (weight_pos : 0 < weight) :
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
      let path : ℕ → Weights (divisionShape shape) := fun step =>
        (partialAdamRun ⟨rate, warmup, beta1, beta2, eps, decay⟩ decays
          (programField activationBound seen) start step).params
      let point : ℕ → EuclideanSpace ℝ (Coordinate (divisionShape shape)) := fun step =>
        WithLp.toLp 2 (path step)
      let slope : Weights (divisionShape shape) → Weights (divisionShape shape) := fun parameters =>
        WithLp.ofLp (gradient (meanLoss activationBound seen) (WithLp.toLp 2 parameters))
      let energy : ℕ → ℝ := fun step => meanLoss activationBound seen (point step) +
        eps * (∑ coordinate, if decays coordinate then -|path step coordinate| -
          Real.log (1 - decay * |path step coordinate|) / decay else 0) +
        weight * (∑ past ∈ Finset.range step,
          max beta1 √beta2 ^ (step - past) * dist (point (past + 1)) (point past)) ^ 2
      (∃ step coordinate, ¬ decays coordinate ∧ bound ≤ |path step coordinate|) ∨
        ∃ limit : Weights (divisionShape shape), Tendsto path atTop (𝓝 limit) ∧
          (∀ coordinate, if decays coordinate then decay * limit coordinate =
              -(slope limit coordinate / (|slope limit coordinate| + eps))
            else slope limit coordinate = 0) ∧
          ∀ first, energy first < Real.log 2 / seen.card →
            (∀ later ≥ first, ∀ question ∈ seen,
              LargestLogit activationBound (path later) question) ∧
            ∀ question ∈ seen, LargestLogit activationBound limit question := by
  obtain ⟨limitRate, limitRate_pos, alternative⟩ := partialAdamW_converges
    (analyticAt_meanLoss (shape := shape) activationBound seen) decays
    (fun _ => offsetDamping_pos _) (fun _ => offsetDamping_le_one _)
    (fun _ _ => offsetDamping_of_decays _) (locallyLipschitz_meanLoss_damping activationBound seen)
    warmup beta1_nonneg beta1_lt beta2_nonneg beta2_lt eps_pos decay_pos start inside bound
  obtain ⟨radius, -, radius_lt, start_le, -⟩ := exists_partialRadius
    (analyticAt_meanLoss (shape := shape) activationBound seen)
    (locallyLipschitz_meanLoss_damping activationBound seen) eps_pos decay_pos inside bound
  obtain ⟨keepRate, keepRate_pos, keeps⟩ := exists_rateBound_right activationBound seen beta1_nonneg
    beta1_lt beta2_nonneg beta2_lt eps_pos decay_pos radius_lt bound weight_pos
  refine ⟨min limitRate keepRate, lt_min limitRate_pos keepRate_pos, ?_⟩
  intro rate rate_pos rate_lt path point slope energy
  obtain ⟨rate_lt_limit, rate_lt_keep⟩ := lt_min_iff.1 rate_lt
  refine or_iff_not_imp_left.2 fun free => ?_
  obtain ⟨limit, converges, critical⟩ := (alternative rate rate_pos rate_lt_limit).resolve_left free
  have right := keeps _ (fun update => ⟨Grokking.Protocol.Hyper.rateAt_nonneg
      (h := ⟨rate, warmup, beta1, beta2, eps, decay⟩) rate_pos.le update,
    (Grokking.Protocol.Hyper.rateAt_le (h := ⟨rate, warmup, beta1, beta2, eps, decay⟩) rate_pos.le
      update).trans rate_lt_keep.le⟩) path
    (isMinibatchPath_partialAdamRun beta2_nonneg beta2_lt.le decays _ start) start_le
  have never (later : ℕ) : ¬ ∃ past ≤ later, ∃ coordinate, ¬ decays coordinate ∧
      bound < |path past coordinate| := fun ⟨past, _, coordinate, undecayed, passes⟩ =>
    free ⟨past, coordinate, undecayed, passes.le⟩
  refine ⟨limit, converges, critical, fun first small => ⟨fun later after =>
    ((right first small later after).resolve_left (never later)).1, ?_⟩⟩
  refine largestLogit_of_tendsto converges small (first := first) fun later after => ?_
  obtain ⟨-, above, below⟩ := (right first small later after).resolve_left (never later)
  exact above.trans below

/-! The witnesses: the checkpoint `summandRow` of the recorded shape for the one seen question
`(0, 1, 5)`, first as a run that does not move, then as the start of the run with the recorded
constants. -/

example := largestLogit_of_tendsto (shape := trainedShape) (activationBound := 6)
  (seen := {((0, 1), 5)}) (path := fun _ => summandRow ((0, 1), 5)) (first := 0)
  (level := 97 / 5000) tendsto_const_nhds (by
    have := Real.one_sub_inv_le_log_of_pos (two_pos (α := ℝ))
    norm_num at this ⊢
    linarith) fun _ _ => meanLoss_summandRow_le 6 rfl

example : ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
    let run := partialAdamRun (trainedHyper rate) decays
      (programField (shape := trainedShape) 6 {((0, 1), 5)}) (summandRow ((0, 1), 5))
    (∃ step coordinate, ¬ decays coordinate ∧ 2 ≤ |(run step).params coordinate|) ∨
      ∃ limit : Weights trainedShape, Tendsto (fun step => (run step).params) atTop (𝓝 limit) ∧
        LargestLogit (shape := trainedShape) 6 limit ((0, 1), 5) := by
  obtain ⟨rateBound, rateBound_pos, keeps⟩ := exists_rateBound_right_limit (shape := trainedShape)
    (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1 / 10 ^ 8) (decay := 1 / 100) (weight := 1) 6
    {((0, 1), 5)} 1000 (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (summandRow ((0, 1), 5))
    (fun coordinate _ => by linarith [abs_summandRow_le ((0, 1), 5) coordinate]) 2 one_pos
  refine ⟨rateBound, rateBound_pos, ?_⟩
  intro rate rate_pos rate_lt run
  refine (keeps rate rate_pos rate_lt).imp_right fun ⟨limit, converges, _, right⟩ =>
    ⟨limit, converges, (right 0 ?_).2 _ (Finset.mem_singleton_self _)⟩
  rw [Finset.card_singleton, Nat.cast_one, div_one]
  refine (add_eq_left.2 ?_).trans_lt (energy_summandRow_lt 6 (question := ((0, 1), 5)) rfl)
  rw [Finset.range_zero, Finset.sum_empty, zero_pow two_ne_zero, mul_zero]

end Transformer.CapriMilli.V3
