module

public import Transformer.CapriMilli.V3.ActivationTraining

/-!
# How many seen triples a run can answer wrong

Source: `experiments/capri_milli_mixed/src/model.rs` and `engine.rs`, the network and the AdamW of
the ten seeds of `experiments/capri_milli_convergence/task.md`;
`experiments/capri_milli_v2/capri_milli_v2.cu`, `wsd` and `adamw`, for the update. The arithmetic is
real, and every update sees all seen triples.

`activationRun_keeps_right` asks for an energy below `log 2 / N`. The ten seeds do not meet this, at
their `ε = 10⁻⁸` and decay `0.01` and `N = 451632`, where `log 2 / N = 1.53 · 10⁻⁶`: in all their
weight files but that of the start `ε Σ h` alone is above it, and after the last update, where all
seen triples are right, the mean loss alone is above it for seven of the ten.

Here is what the same energy gives without a condition. A wrong triple costs at least `log 2`
(`card_wrong_mul_log_two_le`), so after every update at most `N · energy / log 2` of the seen
triples are wrong, for the energy at any earlier update (`activationRun_wrong_le`). What the penalty
of the decayed numbers has gained since then is taken off, and what it has lost is put on. If this
leaves less than one triple, all are right (`activationRun_right_while`).

For the weights of the ten seeds after their last update `N (loss + ε Σ h) / log 2` is between
`2.6` and `6.7`. So a run that started there with empty moments, on the whole seen half at small
rates, would have at most `6` of `451632` wrong after any update, until an offset or a gain passes
`bound`. These numbers are read from the weight files and are not proved here.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Grokking.FlatSpectrum.DivisionSum (Question answer)
open Grokking.Protocol.AdamConvergence
open Landscape.Neural (analyticAt_silu silu)

variable {shape : Shape} {activation : ℝ → ℝ} {beta1 beta2 eps decay startRadius weight : ℝ}

open scoped Classical in
/-- The seen triples that are not answered right. -/
noncomputable def wrongTriples (activation : ℝ → ℝ) (seen : Finset Question)
    (weights : Weights (divisionShape shape)) : Finset Question :=
  seen.filter fun question => ¬ LargestLogitWith activation weights question

theorem mem_wrongTriples {seen : Finset Question} {weights : Weights (divisionShape shape)}
    {question : Question} : question ∈ wrongTriples activation seen weights ↔
      question ∈ seen ∧ ¬ LargestLogitWith activation weights question := by
  simp only [wrongTriples, Finset.mem_filter]

/-- **Each wrong triple costs `log 2`**: the wrong ones among the `N` seen are at most
`N · meanLoss / log 2`. -/
theorem card_wrong_mul_log_two_le (activation : ℝ → ℝ) (seen : Finset Question)
    (weights : Weights (divisionShape shape)) :
    (wrongTriples activation seen weights).card * Real.log 2 ≤
      seen.card * meanLossWith activation seen (WithLp.toLp 2 weights) := by
  rcases seen.eq_empty_or_nonempty with rfl | nonempty
  · simp [wrongTriples]
  have count : (seen.card : ℝ) ≠ 0 := by exact_mod_cast nonempty.card_pos.ne'
  rw [meanLossWith, Landscape.Neural.meanCrossEntropy, mul_div_cancel₀ _ count, ← nsmul_eq_mul]
  refine (Finset.card_nsmul_le_sum _ _ _ fun question member => ?_).trans
    (Finset.sum_le_sum_of_subset_of_nonneg (fun question member => (mem_wrongTriples.1 member).1)
      fun question _ _ => DirichletClocks.crossEntropy_nonneg _ _)
  obtain ⟨-, wrong⟩ := mem_wrongTriples.1 member
  simp only [LargestLogitWith, not_forall, not_lt] at wrong
  obtain ⟨token, different, above⟩ := wrong
  exact DirichletClocks.log_two_le_crossEntropy different above

/-- **How many seen triples can be wrong, from any earlier update on.** Take full-batch AdamW with
an analytic activation, from any start in the decay box, with any schedule of rates in
`[0, rateBound]`, a cooldown included. Let `first ≤ later` be two updates. Then after `later` an
offset or a gain has passed `bound`, or the wrong ones among the `N` seen triples, times `log 2`,
are at most `N` times: the mean loss after `first`, `ε` times the fall of the penalty from `first`
to `later`, and `weight` times the fall of the squared memory of the past steps.

There is no condition on the loss, so the bound can also say nothing: near chance the loss is about
`log 97` and the bound is above `N`. `rateBound` is positive and not computed. -/
theorem activationRun_wrong_le (smooth : ∀ value, AnalyticAt ℝ activation value)
    (seen : Finset Question) (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1)
    (beta2_nonneg : 0 ≤ beta2) (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (startRadius_lt : decay * startRadius < 1) (bound : ℝ) (weight_pos : 0 < weight) :
    ∃ rateBound > 0, ∀ rates : ℕ → ℝ, (∀ update, 0 ≤ rates update ∧ rates update ≤ rateBound) →
      ∀ path : ℕ → Weights (divisionShape shape),
      IsMinibatchPath rates (coordinateDecay decay decays) beta1 beta2 eps
        (fun _ => programFieldWith activation seen) path →
      (∀ coordinate, decays coordinate → |path 0 coordinate| ≤ startRadius) →
      let point : ℕ → EuclideanSpace ℝ (Coordinate (divisionShape shape)) := fun step =>
        WithLp.toLp 2 (path step)
      let penalty : ℕ → ℝ := fun step => ∑ coordinate, if decays coordinate then
        -|path step coordinate| - Real.log (1 - decay * |path step coordinate|) / decay else 0
      let memory : ℕ → ℝ := fun step => ∑ past ∈ Finset.range step,
        max beta1 √beta2 ^ (step - past) * dist (point (past + 1)) (point past)
      ∀ first later, first ≤ later →
        (∃ past ≤ later, ∃ coordinate, ¬ decays coordinate ∧ bound < |path past coordinate|) ∨
          (wrongTriples activation seen (path later)).card * Real.log 2 ≤
            seen.card * (meanLossWith activation seen (point first) +
              eps * (penalty first - penalty later) +
                weight * (memory first ^ 2 - memory later ^ 2)) := by
  obtain ⟨rateBound, rateBound_pos, keeps⟩ := exists_runEnergy_le (decays := decays)
    (analyticAt_meanLossWith (shape := shape) smooth seen) (fun _ => offsetDamping_pos _)
    (fun _ => offsetDamping_le_one _) (fun _ _ => offsetDamping_of_decays _)
    (locallyLipschitz_offsetDamping (analyticAt_meanLossWith smooth seen)) beta1_nonneg beta1_lt
    beta2_nonneg beta2_lt eps_pos decay_pos startRadius_lt bound weight_pos
  refine ⟨rateBound, rateBound_pos, ?_⟩
  intro rates rates_mem path run near point penalty memory first later after
  refine or_iff_not_imp_left.2 fun free => ?_
  push Not at free
  have below := (keeps rates rates_mem path run near first later after
    fun past before coordinate undecayed => free past before coordinate
      (by simpa using undecayed)).2
  simp only [runEnergy_eq] at below
  refine (card_wrong_mul_log_two_le activation seen (path later)).trans
    (mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _))
  change meanLossWith activation seen (point later) + eps * penalty later +
    weight * memory later ^ 2 ≤ meanLossWith activation seen (point first) + eps * penalty first +
      weight * memory first ^ 2 at below
  change meanLossWith activation seen (point later) ≤ _
  linarith

/-- **The seen triples are all right for as long as the penalty has not fallen too far**: with the
loss, the penalty and the memory after the update `first`, and the penalty after the later one, if

`loss first + ε (penalty first - penalty later) + weight · (memory first)² < log 2 / N`,

then after the later update an offset or a gain has passed `bound`, or all `N` are right. This asks
less than `activationRun_keeps_right`, where the whole penalty after `first` counts. It still asks
for a mean loss below `log 2 / N`, which only three of the ten seeds have after the last update. -/
theorem activationRun_right_while (smooth : ∀ value, AnalyticAt ℝ activation value)
    (seen : Finset Question) (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1)
    (beta2_nonneg : 0 ≤ beta2) (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (startRadius_lt : decay * startRadius < 1) (bound : ℝ) (weight_pos : 0 < weight) :
    ∃ rateBound > 0, ∀ rates : ℕ → ℝ, (∀ update, 0 ≤ rates update ∧ rates update ≤ rateBound) →
      ∀ path : ℕ → Weights (divisionShape shape),
      IsMinibatchPath rates (coordinateDecay decay decays) beta1 beta2 eps
        (fun _ => programFieldWith activation seen) path →
      (∀ coordinate, decays coordinate → |path 0 coordinate| ≤ startRadius) →
      let point : ℕ → EuclideanSpace ℝ (Coordinate (divisionShape shape)) := fun step =>
        WithLp.toLp 2 (path step)
      let penalty : ℕ → ℝ := fun step => ∑ coordinate, if decays coordinate then
        -|path step coordinate| - Real.log (1 - decay * |path step coordinate|) / decay else 0
      let memory : ℕ → ℝ := fun step => ∑ past ∈ Finset.range step,
        max beta1 √beta2 ^ (step - past) * dist (point (past + 1)) (point past)
      ∀ first later, first ≤ later →
        meanLossWith activation seen (point first) + eps * (penalty first - penalty later) +
          weight * memory first ^ 2 < Real.log 2 / seen.card →
        (∃ past ≤ later, ∃ coordinate, ¬ decays coordinate ∧ bound < |path past coordinate|) ∨
          ∀ question ∈ seen, LargestLogitWith activation (path later) question := by
  obtain ⟨rateBound, rateBound_pos, counts⟩ := activationRun_wrong_le (shape := shape) smooth seen
    beta1_nonneg beta1_lt beta2_nonneg beta2_lt eps_pos decay_pos startRadius_lt bound weight_pos
  refine ⟨rateBound, rateBound_pos, ?_⟩
  intro rates rates_mem path run near point penalty memory first later after small
  refine (counts rates rates_mem path run near first later after).imp_right
    fun few question member => ?_
  by_contra wrong
  have one_le : (1 : ℝ) ≤ (wrongTriples activation seen (path later)).card := by
    exact_mod_cast Finset.card_pos.2 ⟨question, mem_wrongTriples.2 ⟨member, wrong⟩⟩
  have count : (0 : ℝ) < seen.card := by exact_mod_cast Finset.card_pos.2 ⟨question, member⟩
  have forgotten := mul_nonneg weight_pos.le (sq_nonneg (memory later))
  rw [lt_div_iff₀ count] at small
  have log_pos := Real.log_pos one_lt_two
  nlinarith

/-! The witnesses, for SiLU at the shape and the constants of the seeds, with `128` as the bound of
the offsets and the gains. `StaysSeeds` has the runs. -/


example (seen : Finset Question) := card_wrong_mul_log_two_le (shape := trainedShape) silu seen 0

example (seen : Finset Question) := activationRun_wrong_le (shape := trainedShape) analyticAt_silu
  seen (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1 / 10 ^ 8) (decay := 1 / 100)
  (startRadius := 1) (weight := 1) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) 128 one_pos

example (seen : Finset Question) := activationRun_right_while (shape := trainedShape)
  analyticAt_silu seen (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1 / 10 ^ 8) (decay := 1 / 100)
  (startRadius := 1) (weight := 1) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) 128 one_pos

end Transformer.CapriMilli.V3
