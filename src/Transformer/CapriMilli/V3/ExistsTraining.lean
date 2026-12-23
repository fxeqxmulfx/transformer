module

public import Transformer.CapriMilli.V3.ExistsStarts
public import Transformer.Grokking.Protocol.AdamConvergence.PartialConvergence

/-!
# Training that ends at right answers has positive probability at the trained shape

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `train_division`;
`experiments/capri_milli_v2/capri_milli_v2.cu`, `initial` and `adamw`.

**The condition** (`exists_rateBound_ends_right`). A start whose energy
`meanLoss + ε Σ h`, with `h(x) = -|x| - log(1 - decay |x|) / decay` summed over the table and the
matrices, is below `log 2 / N` for the `N` seen triples. For every small rate the run of the
full-batch AdamW from it then answers every seen triple right at every step and converges to weights
that do, unless an offset or a gain reaches a chosen bound. On given weights this is a computation.

**The condition can hold** (`exists_trained_starts_end_right`). At the trained shape, for every
small decay and every `ε` small enough for that decay, one open set of starts of positive
probability under the program's initialization satisfies it for every set of seen triples. With all
`903264` triples seen this is a run that ends at right answers everywhere, or drives an offset or a
gain to the bound.

What this does not say. The starts already answer right, so this is no account of how a run finds
the answers. The probability, the bounds of the decay, of
`ε` and of the rate are positive and not computed; nothing places the recorded constants `0.01`,
`10⁻⁸` and `0.003` below them. A triple outside `seen` is right at the start, but nothing here
says that it stays right. The recorded updates draw `2048` triples, not all, and the warmup of
`partialAdamRun` has the rates `(t - 1) / warmup` of openai/grok where the program has `t / warmup`.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Filter Topology
open Grokking.FlatSpectrum.DivisionSum (Question)
open Grokking.Protocol (Hyper)
open Grokking.Protocol.AdamConvergence

variable {shape : Shape} {beta1 beta2 eps decay startRadius : ℝ}

/-- **From an energy below `log 2 / N` training ends at right answers.** For every small rate the
full-batch AdamW answers all `N` seen triples right at every step and converges to weights that
answer them right, or an offset or a gain reaches `bound`. -/
theorem exists_rateBound_ends_right (activationBound : ℝ) {seen : Finset Question} (warmup : ℕ)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (startRadius_lt : decay * startRadius < 1) (bound : ℝ) {start : Weights (divisionShape shape)}
    (bounded : ∀ coordinate, |start coordinate| ≤ startRadius)
    (low : energy (meanLoss activationBound seen) decays eps decay (WithLp.toLp 2 start) <
      Real.log 2 / seen.card) :
    ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
      let path : ℕ → Weights (divisionShape shape) := fun step =>
        (partialAdamRun ⟨rate, warmup, beta1, beta2, eps, decay⟩ decays
          (programField activationBound seen) start step).params
      (∃ step coordinate, ¬ decays coordinate ∧ bound ≤ |path step coordinate|) ∨
        (∀ step, ∀ question ∈ seen, LargestLogit activationBound (path step) question) ∧
          ∃ limit : Weights (divisionShape shape), Tendsto path atTop (𝓝 limit) ∧
            ∀ question ∈ seen, LargestLogit activationBound limit question := by
  obtain ⟨first, first_pos, keeps⟩ := exists_rateBound_right activationBound seen beta1_nonneg
    beta1_lt beta2_nonneg beta2_lt eps_pos decay_pos startRadius_lt bound one_pos
  obtain ⟨second, second_pos, converges⟩ := partialAdamW_converges (decays := decays)
    (analyticAt_meanLoss (shape := shape) activationBound seen) (fun _ => offsetDamping_pos _)
    (fun _ => offsetDamping_le_one _) (fun _ _ => offsetDamping_of_decays _)
    (locallyLipschitz_meanLoss_damping activationBound seen) warmup beta1_nonneg beta1_lt
    beta2_nonneg beta2_lt eps_pos decay_pos start (fun coordinate _ =>
      (mul_le_mul_of_nonneg_left (bounded coordinate) decay_pos.le).trans_lt startRadius_lt) bound
  refine ⟨min first second, lt_min first_pos second_pos, fun rate rate_pos rate_lt => ?_⟩
  intro path
  refine or_iff_not_imp_left.2 fun free => ?_
  push Not at free
  have run := converges rate rate_pos (rate_lt.trans_le (min_le_right _ _))
  obtain ⟨limit, tends, _⟩ := run.resolve_left fun ⟨step, coordinate, undecayed, reached⟩ =>
    (free step coordinate (by simpa using undecayed)).not_ge reached
  have history := keeps (Hyper.rateAt ⟨rate, warmup, beta1, beta2, eps, decay⟩)
    (fun update => ⟨Hyper.rateAt_nonneg rate_pos.le update, (Hyper.rateAt_le rate_pos.le
      update).trans (rate_lt.le.trans (min_le_left _ _))⟩) path
    (isMinibatchPath_partialAdamRun (hyper := ⟨rate, warmup, beta1, beta2, eps, decay⟩)
      beta2_nonneg beta2_lt.le decays (programField activationBound seen) start)
    (fun coordinate _ => bounded coordinate) 0 (by
      beta_reduce
      rw [Finset.range_zero, Finset.sum_empty, zero_pow two_ne_zero, mul_zero, add_zero]
      exact low)
  have stays (step : ℕ) := (history step (Nat.zero_le _)).resolve_left
    fun ⟨past, _, coordinate, undecayed, passed⟩ =>
      (free past coordinate undecayed).not_ge passed.le
  have continuous : Continuous (meanLoss (shape := shape) activationBound seen) :=
    continuous_iff_continuousAt.2 fun point => (analyticAt_meanLoss activationBound seen
      point).continuousAt
  refine ⟨fun step => (stays step).1, limit, tends, largestLogit_of_meanLoss_lt
    (parameters := WithLp.toLp 2 limit) (lt_of_le_of_lt (le_of_tendsto'
      (((continuous.comp (PiLp.continuous_toLp 2 _)).tendsto limit).comp tends)
        fun step => (stays step).2.1.trans (stays step).2.2) ?_)⟩
  beta_reduce
  rw [Finset.range_zero, Finset.sum_empty, zero_pow two_ne_zero, mul_zero, add_zero]
  exact low

/-- **Training that ends at right answers has positive probability at the trained shape.** For every
nondegenerate Gaussian initialization of the table and the matrices, with offsets `0` and gains `1`,
every decay below some bound and every `ε` below some bound for that decay, one open set of starts
has positive probability, and from each of them, for every set of seen triples and every small
rate, the full-batch AdamW answers every seen triple right at every step and converges to weights
that do, or an offset or a gain reaches `bound`. -/
theorem exists_trained_starts_end_right {activationBound : ℝ} (bound_pos : 0 < activationBound)
    {variance : Coordinate trainedShape → NNReal}
    (variance_pos : ∀ coordinate, decays coordinate → 0 < variance coordinate) (warmup : ℕ)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (bound : ℝ) :
    ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound → ∃ epsBound > 0,
      ∀ eps, 0 < eps → eps < epsBound → ∃ starts : Set (Weights trainedShape), IsOpen starts ∧
        0 < initialLaw decays variance (undecayedStart trainedShape) starts ∧
          ∀ start ∈ starts, ∀ seen : Finset Question, seen.Nonempty →
            ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
              let path : ℕ → Weights trainedShape := fun step =>
                (partialAdamRun ⟨rate, warmup, beta1, beta2, eps, decay⟩ decays
                  (programField (shape := trainedShape) activationBound seen) start step).params
              (∃ step coordinate, ¬ decays coordinate ∧ bound ≤ |path step coordinate|) ∨
                (∀ step, ∀ question ∈ seen,
                  LargestLogit (shape := trainedShape) activationBound (path step) question) ∧
                ∃ limit : Weights trainedShape, Tendsto path atTop (𝓝 limit) ∧
                  ∀ question ∈ seen,
                    LargestLogit (shape := trainedShape) activationBound limit question := by
  obtain ⟨startRadius, radius_pos, exists_eps⟩ :=
    exists_trained_starts_energy_lt bound_pos variance_pos
  refine ⟨1 / startRadius, by positivity, fun decay decay_pos decay_lt => ?_⟩
  have inside : decay * startRadius < 1 := (lt_div_iff₀ radius_pos).1 decay_lt
  obtain ⟨epsBound, epsBound_pos, exists_set⟩ := exists_eps decay decay_pos inside
  refine ⟨epsBound, epsBound_pos, fun eps eps_pos eps_lt => ?_⟩
  obtain ⟨starts, isOpen, positive, good⟩ := exists_set eps eps_pos eps_lt
  exact ⟨starts, isOpen, positive, fun start member seen nonempty =>
    exists_rateBound_ends_right (shape := trainedShape) activationBound warmup beta1_nonneg beta1_lt
      beta2_nonneg beta2_lt eps_pos decay_pos inside bound (good start member).1
        ((good start member).2 seen nonempty)⟩

/-! The witnesses: the recorded `β₁`, `β₂` and warmup, the variance `1`, and for the condition the
checkpoint `summandRow` with its one seen triple. -/

example := exists_trained_starts_end_right (activationBound := 6) (by norm_num) (variance := 1)
  (fun _ _ => one_pos) 1000 (beta1 := 9 / 10) (beta2 := 49 / 50) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) 2

example := exists_rateBound_ends_right (shape := trainedShape) (beta1 := 9 / 10) (beta2 := 49 / 50)
  (eps := 1 / 10 ^ 8) (decay := 1 / 100) (startRadius := 1) (activationBound := 6)
  (seen := {((0, 1), 5)}) 1000 (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) 2 (abs_summandRow_le ((0, 1), 5)) (by
    rw [Finset.card_singleton, Nat.cast_one, div_one]
    exact energy_summandRow_lt 6 (question := ((0, 1), 5)) rfl)

end Transformer.CapriMilli.V3
