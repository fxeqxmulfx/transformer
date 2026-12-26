module

public import Transformer.CapriMilli.V3.RightTable
public import Transformer.CapriMilli.V3.StaysEscape

/-!
# Capri-Milli v3 trained from right weights, for every schedule of small rates

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `train_division`;
`experiments/capri_milli_v2/capri_milli_v2.cu`, `wsd`, `adamw`, `finish_backward` and `initial`,
which v3 shares; `review/flat_spectrum.md`, items WD13 and WD17, for the energy. The theorems are
not in the source.

`RightRegion` and `RightTable` have the full-batch run of openai/grok, whose update `t` has the rate
`(t - 1) / warmup` of the peak while it warms up, and which never cools down. The program's update
`t` has `t / warmup`, and its rate falls to `0` over the last tenth. Here the two theorems are
proved for every schedule of rates in `[0, rateBound]`, so for the program's own
(`RightProgram`). The bound of the rates is chosen before the schedule and the start.

What the longer class of schedules costs: that all answers are right after every update holds for
each of them, but a limit is promised only when the rates stay away from `0` in the end. What the
conditions are, and what is known of them, is as in `RightRegion` and `RightTable`.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Filter Topology
open Grokking.FlatSpectrum.DivisionSum (Question)
open Grokking.Protocol.AdamConvergence

variable {shape : Shape} {activationBound beta1 beta2 eps decay bound : ℝ}

/-- **A walled region of right weights below an initial point keeps the answers right, for every
schedule of small rates.** The conditions are those of `exists_starts_endsRight_or_escapesRight`.
For an open set of starts of positive probability and all rates in `[0, rateBound]`, the full-batch
AdamW answers all `903264` triples right after every update, and ends at right answers if its rates
stay away from `0` in the end; or an offset or a gain reaches `bound` after right answers up to
then, and the wall has a hole. -/
theorem exists_starts_schedule_right_or_escapesRight (seen : Finset Question)
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    {region : Set (EuclideanSpace ℝ (Coordinate (divisionShape shape)))}
    (compact : IsCompact region)
    (inside : ∀ point ∈ region, ∀ i, decays i → decay * |point i| < 1)
    (right : region ⊆ rightWeights shape activationBound) {level barrier : ℝ}
    (gap : level < barrier)
    (wall : ∀ point ∈ frontier region,
      barrier ≤ energy (meanLoss activationBound seen) decays eps decay point ∨
        ∃ i, ¬ decays i ∧ bound ≤ |point i|)
    {variance : Coordinate (divisionShape shape) → NNReal}
    (variance_pos : ∀ i, decays i → 0 < variance i)
    {witness : EuclideanSpace ℝ (Coordinate (divisionShape shape))}
    (interior_mem : witness ∈ interior region)
    (below : energy (meanLoss activationBound seen) decays eps decay witness < level)
    (offsets : ∀ band, witness (.offset band) = 0)
    (gains : ∀ block head, witness (.gain block head) = 1) :
    ∃ starts : Set (Weights (divisionShape shape)), IsOpen starts ∧ WithLp.ofLp witness ∈ starts ∧
      0 < initialLaw decays variance (undecayedStart (divisionShape shape)) starts ∧
      ∃ rateBound > 0, ∀ rates : ℕ → ℝ,
        (∀ update, 0 ≤ rates update ∧ rates update ≤ rateBound) →
        ∀ path : ℕ → Weights (divisionShape shape),
        IsMinibatchPath rates (coordinateDecay decay decays) beta1 beta2 eps
          (fun _ => programField activationBound seen) path → path 0 ∈ starts →
        ((∀ step question, AnswersRight activationBound (path step) question) ∧
          ∀ lowest > 0, (∀ᶠ update in atTop, lowest ≤ rates update) →
            EndsRight activationBound path) ∨
        EscapesRight activationBound bound path ∧
          ∃ point ∈ frontier region,
            energy (meanLoss activationBound seen) decays eps decay point < barrier ∧
              ∃ i, ¬ decays i ∧ bound ≤ |point i| := by
  have analytic := analyticAt_meanLoss (shape := shape) activationBound seen
  set good : Set (Weights (divisionShape shape)) := {start | WithLp.toLp 2 start ∈ region ∧
    energy (meanLoss activationBound seen) decays eps decay (WithLp.toLp 2 start) ≤ level}
  have near : interior good ∈ 𝓝 (WithLp.ofLp witness) := interior_mem_nhds.2
    (region_sublevel_mem_nhds (continuous_iff_continuousAt.2 fun point =>
      (analytic point).continuousAt) decay_pos inside interior_mem below)
  have agrees (i : Coordinate (divisionShape shape)) (free : ¬ decays i) :
      WithLp.ofLp witness i = undecayedStart (divisionShape shape) i := by
    cases i <;> first | exact offsets _ | exact gains _ _ | exact absurd rfl free
  obtain ⟨rateBound, rateBound_pos, runs⟩ := scheduledAdamW_converges_or_escapes analytic
    (fun _ => offsetDamping_pos _) (fun _ => offsetDamping_le_one _)
    (fun _ _ => offsetDamping_of_decays _) (locallyLipschitz_meanLoss_damping activationBound seen)
    beta1_nonneg beta1_lt beta2_nonneg beta2_lt eps_pos decay_pos compact inside gap wall
  refine ⟨interior good, isOpen_interior, mem_of_mem_nhds near,
    initialLaw_pos_of_mem_nhds decays variance_pos agrees near, rateBound, rateBound_pos,
    fun rates rates_mem path run start_mem => ?_⟩
  obtain ⟨start_region, start_le⟩ : path 0 ∈ good := interior_subset start_mem
  refine (runs rates rates_mem path run start_region start_le).imp
    (fun ⟨stays, limits⟩ => ⟨fun step => right (stays step), fun lowest lowest_pos away => ?_⟩)
    (And.imp_left fun ⟨step, reached, before⟩ =>
      ⟨step, reached, fun past earlier => right (before past earlier)⟩)
  obtain ⟨limit, limit_mem, converges, -⟩ := limits lowest lowest_pos away
  exact endsRight_of_mem right stays limit_mem converges

/-- **Training on the whole table from an energy below `log 2 / 903264`, for every schedule of small
rates.** The conditions are those of `exists_starts_endsRight_or_escapesRight_of_energy_lt`: some
weights of the box with the offsets `0` and the gains `1` have an energy below that number. The
conclusion is that of `exists_starts_schedule_right_or_escapesRight`. -/
theorem exists_starts_schedule_right_or_escapesRight_of_energy_lt
    (beta1_nonneg : 0 ≤ beta1) (beta1_lt : beta1 < 1) (beta2_nonneg : 0 ≤ beta2)
    (beta2_lt : beta2 < 1) (eps_pos : 0 < eps) (decay_pos : 0 < decay) (bound_gt : 1 < bound)
    {variance : Coordinate (divisionShape shape) → NNReal}
    (variance_pos : ∀ i, decays i → 0 < variance i)
    {witness : EuclideanSpace ℝ (Coordinate (divisionShape shape))}
    (inside : ∀ i, decays i → decay * |witness i| < 1)
    (offsets : ∀ band, witness (.offset band) = 0)
    (gains : ∀ block head, witness (.gain block head) = 1)
    (low : energy (meanLoss activationBound Finset.univ) decays eps decay witness <
      Real.log 2 / 903264) :
    ∃ starts : Set (Weights (divisionShape shape)), IsOpen starts ∧ WithLp.ofLp witness ∈ starts ∧
      0 < initialLaw decays variance (undecayedStart (divisionShape shape)) starts ∧
      ∃ rateBound > 0, ∀ rates : ℕ → ℝ,
        (∀ update, 0 ≤ rates update ∧ rates update ≤ rateBound) →
        ∀ path : ℕ → Weights (divisionShape shape),
        IsMinibatchPath rates (coordinateDecay decay decays) beta1 beta2 eps
          (fun _ => programField activationBound Finset.univ) path → path 0 ∈ starts →
        ((∀ step question, AnswersRight activationBound (path step) question) ∧
          ∀ lowest > 0, (∀ᶠ update in atTop, lowest ≤ rates update) →
            EndsRight activationBound path) ∨ EscapesRight activationBound bound path := by
  obtain ⟨barrier, above, barrier_lt⟩ := exists_between low
  obtain ⟨level, level_gt, level_lt⟩ := exists_between above
  have continuous : Continuous (meanLoss (shape := shape) activationBound Finset.univ) :=
    continuous_iff_continuousAt.2 fun point => (analyticAt_meanLoss activationBound _
      point).continuousAt
  have floor_le (point : EuclideanSpace ℝ (Coordinate (divisionShape shape))) :
      0 ≤ meanLoss activationBound Finset.univ point :=
    Landscape.Neural.meanCrossEntropy_nonneg _ _ _
  have free_lt (i : Coordinate (divisionShape shape)) (free : ¬ decays i) :
      |witness i| < bound := by
    cases i <;> first
      | exact absurd rfl free
      | rw [offsets, abs_zero]; exact one_pos.trans bound_gt
      | rw [gains, abs_one]; exact bound_gt
  obtain ⟨starts, starts_open, member, positive, rateBound, rateBound_pos, runs⟩ :=
    exists_starts_schedule_right_or_escapesRight (activationBound := activationBound) Finset.univ
      beta1_nonneg beta1_lt beta2_nonneg beta2_lt eps_pos decay_pos
      (isCompact_levelRegion continuous eps_pos decay_pos floor_le decays bound barrier)
      (fun _ holds => holds.1)
      (fun _ holds => mem_rightWeights_of_energy_lt eps_pos.le decay_pos holds.1
        (holds.2.2.trans_lt barrier_lt)) level_lt
      (fun _ => mem_frontier_levelRegion continuous eps_pos decay_pos floor_le) variance_pos
      (mem_interior_levelRegion continuous decay_pos inside free_lt above) level_gt
      offsets gains
  exact ⟨starts, starts_open, member, positive, rateBound, rateBound_pos,
    fun rates rates_mem path run start_mem =>
      (runs rates rates_mem path run start_mem).imp_right And.left⟩

/-! The hypotheses are satisfied in the proof of `exists_trained_starts_program_right`
(`RightProgram`), by the weights of `exists_trained_low_energy` at the trained shape. -/

end Transformer.CapriMilli.V3
