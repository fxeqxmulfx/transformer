module

public import Transformer.CapriMilli.V3.AnalyticDamping
public import Transformer.CapriMilli.V3.StaysLyapunov
public import Transformer.CapriMilli.V3.StaysWitness
public import Transformer.DirichletClocks.Certificate

/-!
# Training keeps the right answers of Capri-Milli v3

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference` and `train_division`, for
the network and its loss; `experiments/capri_milli_v2/capri_milli_v2.cu`, `adamw`, `wsd` and
`finish_backward`, for the update; Field Notes, *Capri-Micro divides with Dirichlet clocks*, § *Does
the answer stay right?*, for the threshold `log 2 / N`. The arithmetic is real and every update
sees the full batch of seen triples.

* `largestLogit_of_meanLoss_lt`: a mean loss below `log 2 / N` over the `N` seen triples leaves
  every one of them with a strictly largest logit at `a / b + c`. A triple with a rival class at
  least as high costs at least `log 2`, and no loss is negative.
* `exists_rateBound_right`: the energy

  `meanLoss (x t) + ε Σ h (x t i) + κ (Σ_{s < t} ρ ^ (t - s) ‖x (s + 1) - x s‖)²`

  with `h(x) = -|x| - log(1 - decay |x|) / decay` summed over the table and the matrices and
  `ρ = max β₁ √β₂`, is at least the mean loss and does not increase (`exists_runEnergy_le`). So if
  it is below `log 2 / N` after some update, all seen triples are answered right then and after
  every later update, for as long as no offset and no gain passes `bound` in absolute value.

The two alternatives. AdamW pulls the table and the matrices back by its decay, but nothing pulls
the offsets and the gains back, and the constants of the proof are those of a box. So the conclusion
at an update is: an offset or a gain has passed `bound` by then, or all seen triples are right.
`bound` is any number, chosen before the rates.

What this does not give.

* That the energy falls below `log 2 / N` at some update is a hypothesis. Nothing here says that a
  run reaches such an update.
* It speaks about the triples in `seen`, which the loss averages, and about no others. A triple held
  out of the training is not in that average, so it is not covered: it can be answered wrong while
  the energy is small (`not_largestLogit_summandRow`).
* The recorded networks with SiLU do not meet the condition, at `ε = 10⁻⁸` and decay `0.01`: their
  penalty alone is above it (`ActivationTraining` has the numbers). The weight files of the runs
  with the bounded SiLU were not read for this. `StaysWrong` has a bound without the condition.
* `rateBound` is positive and not computed, and the rates `0.003` and `0.01` of the recorded runs
  are far above the one that the proof gives (`StaysLyapunov`). Those runs also draw 2048 triples
  for an update, not all of `seen`.
* The activation is the bounded SiLU. `ActivationTraining` has the theorem for SiLU.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Grokking.FlatSpectrum.DivisionSum (Question answer)
open Grokking.Protocol.AdamConvergence

variable {shape : Shape}

/-- **The network answers a triple right**: the logit of `a / b + c` is strictly larger than the
logit of every other class. A tie counts as wrong. -/
def LargestLogit (activationBound : ℝ) (weights : Weights (divisionShape shape))
    (question : Question) : Prop :=
  ∀ token, token ≠ residueToken (answer question) →
    questionLogits activationBound weights question token <
      questionLogits activationBound weights question (residueToken (answer question))

/-- **The threshold `log 2 / N`**: a mean loss below it answers every triple of the mean right. -/
theorem largestLogit_of_meanLoss_lt {activationBound : ℝ} {seen : Finset Question}
    {parameters : EuclideanSpace ℝ (Coordinate (divisionShape shape))}
    (small : meanLoss activationBound seen parameters < Real.log 2 / seen.card) :
    ∀ question ∈ seen, LargestLogit activationBound (WithLp.ofLp parameters) question :=
  DirichletClocks.forall_correct_of_mean_lt seen
    (questionLogits activationBound (WithLp.ofLp parameters))
    (fun question => residueToken (answer question)) small

attribute [local instance] Grokking.FlatSpectrum.DivisionSum.fact97 in
/-- **A small energy says nothing about a triple outside `seen`.** The checkpoint `summandRow` for
the summand `c` has an energy below `log 2` for the one seen question `(0, b, c)`
(`energy_summandRow_lt`), and it answers every question `(a, b, c)` with `a ≠ 0` wrong: the class
`c` has the largest logit, and `a / b + c` is another class. -/
theorem not_largestLogit_summandRow (activationBound : ℝ) {question : Question}
    (numerator : question.1.1 ≠ 0) :
    ¬ LargestLogit (shape := trainedShape) activationBound (summandRow question) question := by
  intro right
  have moved : answer question ≠ question.2 := by
    simpa [answer] using numerator
  have value (token : Capri.Token trainedShape.toShape) := questionLogits_oneRow
    (shape := trainedShape) activationBound question token
  have less := right (residueToken question.2) fun same => moved (residueToken_injective same).symm
  rw [summandRow, value, value, ite_eq_left rfl,
    ite_eq_right fun same => moved (residueToken_injective same)] at less
  have size_pos : 0 < (trainedShape.width : ℝ) / (Capri.rowEps + 1) := by
    rw [width_trainedShape, Capri.rowEps]
    norm_num
  exact less.not_gt size_pos

variable {beta1 beta2 eps decay startRadius weight : ℝ}

/-- **Training keeps the right answers.** Take the full-batch AdamW of Capri-Milli v3 at any shape,
from any start whose table and matrices are at most `startRadius < 1 / decay`, with any schedule of
rates in `[0, rateBound]`. If the energy written out here is below `log 2 / N` after the update
`first`, then after every update from `first` on, either an offset or a gain has passed `bound`
in absolute value, or every one of the `N` seen triples has its strictly largest logit at
`a / b + c`.

The hypothesis on the energy at `first` is not proved to occur, and the conclusion is about the seen
triples only: see the head of this file. -/
theorem exists_rateBound_right (activationBound : ℝ) (seen : Finset Question)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (startRadius_lt : decay * startRadius < 1) (bound : ℝ) (weight_pos : 0 < weight) :
    ∃ rateBound > 0, ∀ rates : ℕ → ℝ, (∀ update, 0 ≤ rates update ∧ rates update ≤ rateBound) →
      ∀ path : ℕ → Weights (divisionShape shape),
      IsMinibatchPath rates (coordinateDecay decay decays) beta1 beta2 eps
        (fun _ => programField activationBound seen) path →
      (∀ coordinate, decays coordinate → |path 0 coordinate| ≤ startRadius) →
      let point : ℕ → EuclideanSpace ℝ (Coordinate (divisionShape shape)) := fun step =>
        WithLp.toLp 2 (path step)
      let energy : ℕ → ℝ := fun step => meanLoss activationBound seen (point step) +
        eps * (∑ coordinate, if decays coordinate then -|path step coordinate| -
          Real.log (1 - decay * |path step coordinate|) / decay else 0) +
        weight * (∑ past ∈ Finset.range step,
          max beta1 √beta2 ^ (step - past) * dist (point (past + 1)) (point past)) ^ 2
      ∀ first, energy first < Real.log 2 / seen.card → ∀ later ≥ first,
        (∃ past ≤ later, ∃ coordinate, ¬ decays coordinate ∧ bound < |path past coordinate|) ∨
          (∀ question ∈ seen, LargestLogit activationBound (path later) question) ∧
            meanLoss activationBound seen (point later) ≤ energy later ∧
              energy later ≤ energy first := by
  obtain ⟨rateBound, rateBound_pos, keeps⟩ := exists_runEnergy_le (decays := decays)
    (analyticAt_meanLoss (shape := shape) activationBound seen) (fun _ => offsetDamping_pos _)
    (fun _ => offsetDamping_le_one _) (fun _ _ => offsetDamping_of_decays _)
    (locallyLipschitz_meanLoss_damping activationBound seen) beta1_nonneg beta1_lt beta2_nonneg
    beta2_lt eps_pos decay_pos startRadius_lt bound weight_pos
  refine ⟨rateBound, rateBound_pos, ?_⟩
  intro rates rates_mem path run near point energy first small later after
  refine or_iff_not_imp_left.2 fun free => ?_
  push Not at free
  obtain ⟨above, below⟩ := keeps rates rates_mem path run near first later after
    fun past before coordinate undecayed => free past before coordinate (by simpa using undecayed)
  simp only [runEnergy_eq] at above below
  exact ⟨largestLogit_of_meanLoss_lt ((above.trans below).trans_lt small), above, below⟩

/-! The witness: the checkpoint `summandRow` of the recorded shape and constants, whose energy
before the first update is below `log 2 / 1` for the one seen question `(0, 1, 5)`. So every run
from it with small rates keeps the right answer while the offsets and the gains are at most `2`. -/

example := largestLogit_of_meanLoss_lt (shape := trainedShape) (activationBound := 6)
  (seen := {((0, 1), 5)}) (parameters := WithLp.toLp 2 (summandRow ((0, 1), 5)))
  ((meanLoss_summandRow_le 6 rfl).trans_lt (by
    have := Real.one_sub_inv_le_log_of_pos (two_pos (α := ℝ))
    norm_num at this ⊢
    linarith))

example := not_largestLogit_summandRow 6 (question := ((1, 1), 5)) (by decide)

example : ∃ rateBound > 0, ∀ rates : ℕ → ℝ,
    (∀ update, 0 ≤ rates update ∧ rates update ≤ rateBound) →
    let run := scheduledAdamRun rates (coordinateDecay (1 / 100) decays) (9 / 10) (49 / 50)
      (1 / 10 ^ 8) (fun _ => programField (shape := trainedShape) 6 {((0, 1), 5)})
        (summandRow ((0, 1), 5))
    ∀ later, (∃ past ≤ later, ∃ coordinate, ¬ decays coordinate ∧
        2 < |(run past).params coordinate|) ∨
      LargestLogit (shape := trainedShape) 6 (run later).params ((0, 1), 5) := by
  obtain ⟨rateBound, rateBound_pos, keeps⟩ := exists_rateBound_right (shape := trainedShape)
    (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1 / 10 ^ 8) (decay := 1 / 100) (startRadius := 1)
    (weight := 1) 6 {((0, 1), 5)} (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) 2 one_pos
  refine ⟨rateBound, rateBound_pos, ?_⟩
  intro rates rates_mem run later
  refine (keeps rates rates_mem _ (isMinibatchPath_scheduledAdamRun _ _ _ _ _ _ _)
    (fun coordinate _ => abs_summandRow_le _ coordinate) 0 ?_ later (Nat.zero_le _)).imp_right
      fun right => right.1 _ (Finset.mem_singleton_self _)
  rw [Finset.card_singleton, Nat.cast_one, div_one]
  refine (add_eq_left.2 ?_).trans_lt (energy_summandRow_lt 6 (question := ((0, 1), 5)) rfl)
  rw [Finset.range_zero, Finset.sum_empty, zero_pow two_ne_zero, mul_zero]

end Transformer.CapriMilli.V3
