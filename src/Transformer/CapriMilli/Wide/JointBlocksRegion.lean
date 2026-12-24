module

public import Transformer.CapriMilli.Wide.JointBlocksLow
public import Transformer.CapriMilli.Wide.JointBlocksNear
public import Transformer.CapriMilli.Wide.JointBlocksTimetable
public import Transformer.CapriMilli.Wide.JointRateSquares
public import Transformer.CapriMilli.Wide.TrainingLaw

/-!
# A much wider Capri-Milli, all weights trained together: where the stages end

`lowRegion activationBound threshold size` holds the weights with a mean loss over all questions
below `threshold`, with decayed squares that add up to less than `size`, and with offsets and gains
below `2` in size. It is open (`isOpen_lowRegion`).

`exists_lowRegion`: all weights trained at every step in one stage for each block (`releasedRun`),
the other weights slowly, end in such a region with one `size` and by one timetable, for all draws
but a part that is at most that of the tables for which nearly best writes do not give a low loss,
plus a `chance` as small as one likes. `JointBlocksGood.lean` goes on from there with one rate for
all weights.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, in the real arithmetic
of `CapriMilli.V3`; the stages, the paces and the start are chosen by hand as said at the head of
`JointBlocksAnswers.lean`.
-/

@[expose] public section

open MeasureTheory
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer card_question)
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw isProbabilityMeasure_initialLaw
  undecayedStart)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape}

/-- The weights with a mean loss below `threshold`, decayed squares of a sum below `size`, and
offsets and gains below `2`. -/
def lowRegion (activationBound threshold size : ℝ) : Set (Weights (divisionShape shape)) :=
  {weights | meanLoss (shape := shape) activationBound Finset.univ (WithLp.toLp 2 weights) <
      threshold ∧ decayedSquares weights < size ∧
    ∀ coordinate, ¬ decays coordinate → |weights coordinate| < 2}

theorem continuous_decayedSquares {shape : Shape} :
    Continuous (decayedSquares : Weights shape → ℝ) :=
  continuous_finsetSum _ fun coordinate _ => by split_ifs <;> fun_prop

theorem isOpen_lowRegion (activationBound threshold size : ℝ) :
    IsOpen (lowRegion (shape := shape) activationBound threshold size) := by
  have mean : Continuous fun weights : Weights (divisionShape shape) =>
      meanLoss (shape := shape) activationBound Finset.univ (WithLp.toLp 2 weights) :=
    (continuous_iff_continuousAt.2 fun point =>
      (analyticAt_meanLoss activationBound Finset.univ point).continuousAt).comp
        (PiLp.continuous_toLp 2 _)
  have bounded : IsOpen {weights : Weights (divisionShape shape) |
      ∀ coordinate, ¬ decays coordinate → |weights coordinate| < 2} := by
    simp only [Set.ofPred_forall]
    exact isOpen_iInter_of_finite fun coordinate => isOpen_iInter_of_finite fun _ =>
      isOpen_lt (continuous_apply _).abs continuous_const
  exact (isOpen_lt mean continuous_const).and
    ((isOpen_lt continuous_decayedSquares continuous_const).and bounded)

/-- **Nearly best writes of all blocks give a low mean loss.** -/
theorem TrainedUpTo.meanLoss_lt (one_pass : shape.passes = 1) {activationBound threshold : ℝ}
    {weights : Weights (divisionShape shape)} (trained : TrainedUpTo activationBound
      (threshold / (4 * (shape.layers : ℕ))) weights shape.layers)
    (low : LowAfterStages threshold weights) :
    meanLoss (shape := shape) activationBound Finset.univ (WithLp.toLp 2 weights) < threshold := by
  have each (question : Question) :
      questionLoss activationBound weights question < threshold := by
    obtain ⟨writes, adds, near, logits⟩ := trained.exists_writes one_pass question
    rw [questionLoss, logits]
    exact low question (fun stage => stageRow activationBound weights stage question) writes rfl
      adds near
  have some_question : (Finset.univ : Finset Question).Nonempty :=
    Finset.card_pos.1 (by rw [Finset.card_univ, card_question]; norm_num)
  have count_pos : (0 : ℝ) < (Finset.univ : Finset Question).card := by
    exact_mod_cast some_question.card_pos
  refine (div_lt_iff₀ count_pos).2 ((Finset.sum_lt_sum_of_nonempty some_question
    fun question _ => each question).trans_eq ?_)
  rw [Finset.sum_const, nsmul_eq_mul, mul_comm]

/-- The offsets and the gains keep their start in the training block by block. -/
theorem abs_frozenState_lt_two (activationBound : ℝ) (plan : Timetable)
    {draw : Weights (divisionShape shape)}
    (agrees : ∀ coordinate, ¬ decays coordinate →
      draw coordinate = undecayedStart (divisionShape shape) coordinate) (stage : ℕ)
    (coordinate : Coordinate (divisionShape shape)) (undecayed : ¬ decays coordinate) :
    |frozenState activationBound plan draw stage coordinate| < 2 := by
  have stays : ∀ coordinate, ¬ decays coordinate →
      frozenState activationBound plan draw stage coordinate =
        undecayedStart (divisionShape shape) coordinate := by
    refine frozenState_property (property := fun weights => ∀ coordinate, ¬ decays coordinate →
      weights coordinate = undecayedStart (divisionShape shape) coordinate) ?_ _ _ ?_ _
    · intro weights block down same coordinate undecayed
      cases coordinate with
      | down => simp [decays] at undecayed
      | _ => exact same _ undecayed
    · intro coordinate undecayed
      rw [← agrees _ undecayed]
      cases coordinate with
      | down => simp [decays] at undecayed
      | out => simp [decays] at undecayed
      | _ => rfl
  rw [stays _ undecayed]
  exact (abs_undecayedStart_le_one coordinate).trans_lt one_lt_two

/-- **All weights trained in stages end in a region of a low loss**, for one timetable, one size and
all slow schedules of the other weights at once. -/
theorem exists_lowRegion (one_pass : shape.passes = 1) (room : 97 < shape.width)
    (units : 903264 ≤ shape.projectedWidth) {activationBound threshold : ℝ}
    (bound_pos : 0 < activationBound) (threshold_pos : 0 < threshold) :
    ∃ rateBound > (0 : ℝ), ∀ rate, 0 < rate → rate < rateBound →
      ∀ variance : Coordinate (divisionShape shape) → NNReal,
      (∀ coordinate, decays coordinate → 0 < variance coordinate) →
      ∀ chance : ENNReal, 0 < chance →
      ∃ decay : ℕ → ℝ, (∀ stage, 0 < decay stage) ∧ ∃ steps : ℕ → ℕ, ∃ size : ℝ,
      ∃ paceBound > (0 : ℝ),
      initialLaw decays variance (undecayedStart (divisionShape shape)) {draw |
          ∀ pace, SlowOthers paceBound pace →
            releasedRun activationBound ⟨rate, decay, steps⟩ pace draw shape.layers ∈
              lowRegion activationBound threshold size}ᶜ ≤
        initialLaw decays variance (undecayedStart (divisionShape shape))
          {draw | ¬ LowAfterStages threshold (silenced draw)} + chance := by
  obtain ⟨rateBound, rateBound_pos, rates⟩ := exists_timetable one_pass room units bound_pos
  refine ⟨rateBound, rateBound_pos, fun rate rate_pos rate_lt variance variance_pos chance
    chance_pos => ?_⟩
  have layers_pos : (0 : ℝ) < (shape.layers : ℕ) := by exact_mod_cast shape.layers.pos
  obtain ⟨decay, decay_pos, steps, trained⟩ := rates rate rate_pos rate_lt
    (threshold / (4 * (shape.layers : ℕ))) (by positivity) variance variance_pos chance chance_pos
      shape.layers le_rfl
  set law := initialLaw decays variance (undecayedStart (divisionShape shape)) with law_eq
  have := isProbabilityMeasure_initialLaw decays variance (undecayedStart (divisionShape shape))
  set ends := fun draw : Weights (divisionShape shape) =>
    frozenState activationBound ⟨rate, decay, steps⟩ draw shape.layers with ends_eq
  have ends_continuous : Continuous ends := (continuous_releasedRun activationBound _ _).comp
    (continuous_const.prodMk continuous_id)
  obtain ⟨size, bounded⟩ := exists_measure_compl_lt (law := law)
    (sets := fun size : ℕ => {draw | ends draw ∈ lowRegion activationBound threshold size})
    (chance := law {draw | ¬ LowAfterStages threshold (silenced draw)} + chance)
    (fun _ _ later _ inside =>
      ⟨inside.1, inside.2.1.trans_le (by exact_mod_cast later), inside.2.2⟩)
    (fun size => ((isOpen_lowRegion activationBound threshold size).preimage
      ends_continuous).measurableSet) (by
      refine lt_of_le_of_lt ((measure_mono_ae ?_).trans (measure_union_le _ _))
        (ENNReal.add_lt_add_left (measure_ne_top _ _) trained)
      filter_upwards [ae_agrees decays variance (undecayedStart (divisionShape shape))]
        with draw agrees wrong
      by_contra outside
      have both := not_or.1 outside
      have low := not_not.1 both.1
      have good := not_not.1 both.2
      obtain ⟨size, larger⟩ := exists_nat_gt (decayedSquares (ends draw))
      exact wrong (Set.mem_iUnion.2 ⟨size, good.meanLoss_lt one_pass (frozenState_property
        (property := LowAfterStages threshold) (fun _ _ _ => id) activationBound _ low _), larger,
          abs_frozenState_lt_two activationBound _ agrees _⟩))
  obtain ⟨paceBound, paceBound_pos, -, slow⟩ := exists_paceBound activationBound
    ⟨rate, decay, steps⟩ shape.layers (isOpen_lowRegion activationBound threshold size) bounded
  exact ⟨decay, decay_pos, steps, size, paceBound, paceBound_pos, slow.le⟩

/-! The witness: the recorded shape with one unit for each question. -/

example := exists_lowRegion (shape := wideRecordedShape) rfl (by decide) le_rfl
  (activationBound := 6) (threshold := 1 / 1000000) (by norm_num) (by norm_num)

example (stage : ℕ) := abs_frozenState_lt_two (shape := trainedShape) 6 ⟨1, 1, 1⟩
  (draw := undecayedStart _) (fun _ _ => rfl) stage

end Transformer.CapriMilli.Wide
