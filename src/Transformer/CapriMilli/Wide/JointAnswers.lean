module

public import Transformer.CapriMilli.Wide.JointDescent
public import Transformer.CapriMilli.Wide.JointPaceLimit
public import Transformer.CapriMilli.Wide.JointPaceNear
public import Transformer.CapriMilli.Wide.JointPaceStart
public import Transformer.CapriMilli.V3.ExistsStarts

/-!
# A much wider Capri-Milli, all weights trained together: training that ends at right answers

**`joint_training_answers`.** One block and one pass of Capri-Milli v3, at least one unit of the
feed-forward layer for each of the `903264` questions `q = (a / b + c) mod 97`, and enough channels.
All weights train together, from one random start, in one run without stages: every step is a step of
gradient descent on the mean cross-entropy over all questions plus weight decay on the table and the
matrices. The last matrix `Down` moves at `rate`, every other weight at `rate` times its own pace,
any number between `0` and a bound. Then, with probability at least `1 - chance` over the start,
every question is answered right at every step from `first` on, up to any step `last` fixed before
the bound of the paces; and also after `last`, for as long as no offset and no gain passes `bound`.

What is chosen by hand and is not the recorded training (`experiments/capri_milli_v3`):

* **the other weights move more slowly than `Down`**, by a factor that is not computed. The program
  has one rate for all weights. Whether one rate works is not shown here, and `JointTrap.lean` has
  starts of positive probability from which it fails;
* the start: the table and the matrix `Out` start much smaller than in the program (`JointPaceStart`
  has the variances). For a table of the usual size one block is not enough
  (`last_block_not_enough`);
* one block in place of four, `903264` units or more in place of `128`, and more channels than some
  number that depends on `chance`;
* the step is plain gradient descent on all questions, with the weight decay in the loss, in real
  arithmetic; the program runs AdamW on drawn batches of its training half.

The bounds of the decay, of the rate and of the paces and the step `first` exist and are not
computed. Nothing is said about questions held out of the training: the loss reads all of them.

The proof. In the limit of paces `0` the features are fixed and independent, and gradient descent on
`Down` ends with nearly the best write for every question (T9b), which answers all questions with a
loss far below `log 2 / 903264`. A fixed number of steps is continuous in the paces, so small paces
reach the same. From there on the loss of all weights does not rise, and as long as it is below
`log 2 / 903264` no answer is wrong.
-/

@[expose] public section

open Filter MeasureTheory Metric Topology
open Transformer.Capri (rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question card_question)
open Transformer.Grokking.Protocol.AdamConvergence (initialLaw isProbabilityMeasure_initialLaw
  undecayedStart)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape}

/-- A loss of all weights below `log 2 / 903264` answers every question right. -/
theorem largestLogit_of_jointLoss_lt {activationBound decay : ℝ} (decay_nonneg : 0 ≤ decay)
    {parameters : EuclideanSpace ℝ (Coordinate (divisionShape shape))}
    (small : jointLoss (shape := shape) activationBound decay parameters < Real.log 2 / 903264)
    (question : Question) : LargestLogit activationBound (WithLp.ofLp parameters) question := by
  have count : ((Finset.univ : Finset Question).card : ℝ) = 903264 := by
    rw [Finset.card_univ, card_question]
    norm_num
  have mean : meanLoss (shape := shape) activationBound Finset.univ parameters <
      Real.log 2 / (Finset.univ : Finset Question).card := by
    rw [count]
    refine lt_of_le_of_lt (le_add_of_nonneg_right (mul_nonneg (by positivity)
      (Finset.sum_nonneg fun coordinate _ => ?_))) small
    split_ifs
    exacts [sq_nonneg _, le_rfl]
  exact largestLogit_of_meanLoss_lt mean question (by simp)

/-- With `1024` channels or more one write reaches a loss below `log 2 / 903264`. -/
theorem reachable_lt {channels : ℕ} (wide : 1024 ≤ channels) :
    96 * Real.exp (-((channels : ℝ) / 32)) < Real.log 2 / 903264 := by
  have cast_le : (1024 : ℝ) ≤ channels := by exact_mod_cast wide
  refine lt_of_le_of_lt ?_ trained_loss_lt
  gcongr
  linarith

/-- **All weights trained together answer every question right, with probability as close to `1` as
one likes.** The head of the file says what is chosen by hand. -/
theorem joint_training_answers {chance : ℝ} (chance_pos : 0 < chance) :
    ∃ channelBound : ℕ, ∀ shape : Shape, shape.layers = 1 → shape.passes = 1 →
      channelBound ≤ shape.width → Fintype.card Question ≤ shape.projectedWidth →
      ∀ {activationBound : ℝ}, 0 < activationBound →
      ∀ variance : Coordinate (divisionShape shape) → NNReal,
      (∀ coordinate, decays coordinate → 0 < variance coordinate) →
      (∀ token channel, (variance (.table token channel) : ℝ) = rowEps / 24) →
      valueVariance variance (lastBlock _) * outVariance variance (lastBlock _) ≤
        rowEps * chance ^ 2 / 40000 →
      ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound → ∀ bound : ℝ,
      ∃ rateBound > 0, ∀ rate, 0 < rate → rate < rateBound →
      ∃ first : ℕ, ∀ last : ℕ, ∃ paceBound > 0, ∀ pace : Coordinate (divisionShape shape) → ℝ,
      (∀ entry, pace (lastEntry _ entry) = 1) →
      (∀ coordinate ∉ Set.range (lastEntry _), 0 ≤ pace coordinate ∧ pace coordinate ≤ paceBound) →
      initialLaw decays variance (undecayedStart (divisionShape shape)) {start |
        let run : ℕ → EuclideanSpace ℝ (Coordinate (divisionShape shape)) := fun step =>
          (pacedStep (jointLoss (shape := shape) activationBound decay) rate pace)^[step]
            (WithLp.toLp 2 start)
        ¬ ∀ step ≥ first,
          (∀ question, LargestLogit activationBound (WithLp.ofLp (run step)) question) ∨
          (last < step ∧ ∃ past ≤ step, ∃ coordinate, ¬ decays coordinate ∧
            bound < |run past coordinate|)} ≤ ENNReal.ofReal chance := by
  obtain ⟨channelBound, prepares⟩ := exists_prepared (half_pos chance_pos)
  refine ⟨max channelBound 1024, fun shape one_block one_pass wide units activationBound bound_pos
    variance variance_pos table little => ?_⟩
  obtain ⟨gap, gap_pos, size, prepared⟩ := prepares shape one_block
    ((le_max_left _ _).trans wide) units bound_pos variance variance_pos table
      (little.trans_eq (by ring))
  have reach : 96 * Real.exp (-(((divisionShape shape).width : ℝ) / 32)) < Real.log 2 / 903264 :=
    reachable_lt ((le_max_right _ _).trans wide)
  obtain ⟨firstRate, firstRate_pos, ends⟩ := exists_rate_limit_run one_block one_pass
    ((by norm_num : 97 < 1024).trans_le ((le_max_right _ _).trans wide)) bound_pos
  obtain ⟨decayBound, decayBound_pos, limits⟩ := ends gap gap_pos size _ (sub_pos.2 reach)
  refine ⟨decayBound, decayBound_pos, fun decay decay_pos decay_lt bound => ?_⟩
  obtain ⟨secondRate, secondRate_pos, keeps⟩ := exists_rate_paced_le_or_escapes (decayed := decays)
    (contDiff_jointLoss (shape := shape) activationBound decay)
    (jointLoss_nonneg activationBound decay_pos.le) (half_pos decay_pos)
    (decay_mul_sq_le_jointLoss activationBound decay_pos.le) (Real.log 2 / 903264) bound
  refine ⟨min firstRate secondRate, lt_min firstRate_pos secondRate_pos, fun rate rate_pos
    rate_lt => ?_⟩
  set law := initialLaw decays variance (undecayedStart (divisionShape shape)) with law_eq
  have := isProbabilityMeasure_initialLaw decays variance (undecayedStart (divisionShape shape))
  have limit := limits decay decay_pos decay_lt rate rate_pos (rate_lt.trans_le (min_le_left _ _))
    (variance := variance) (fun entry => variance_pos _ rfl) (undecayedStart (divisionShape shape))
  simp only [add_sub_cancel] at limit
  have continuous := continuous_pacedLoss (shape := shape) activationBound decay rate
  set good : ℕ → Set (Weights (divisionShape shape)) := fun first => {start | ∀ step ≥ first,
    pacedLoss activationBound decay rate (lastPace _) step start < Real.log 2 / 903264} with good_eq
  have measurable (first : ℕ) : MeasurableSet (good first) := by
    simp only [good_eq, Set.ofPred_forall]
    exact .iInter fun step => .iInter fun _ => (isOpen_lt ((continuous step).comp
      (continuous_const.prodMk continuous_id)) continuous_const).measurableSet
  have most : law (⋃ first, good first)ᶜ < ENNReal.ofReal chance := by
    refine (measure_mono_ae ?_).trans_lt (prepared.trans_lt
      ((ENNReal.ofReal_lt_ofReal_iff chance_pos).2 (half_lt_self chance_pos)))
    filter_upwards [limit] with start small outside ready
    obtain ⟨first, below⟩ := eventually_atTop.1 (small ready)
    exact outside (Set.mem_iUnion.2 ⟨first, below⟩)
  have grows : Monotone good :=
    fun _ _ le _ inside step after => inside step (le.trans after)
  obtain ⟨first, reached⟩ := exists_measure_compl_lt (law := law) grows measurable most
  refine ⟨first, fun last => ?_⟩
  have window : good first ⊆ {start | ∀ step ∈ Finset.Icc first (max first last),
      pacedLoss activationBound decay rate (lastPace _) step start < Real.log 2 / 903264} :=
    fun _ below step chosen => below step (Finset.mem_Icc.1 chosen).1
  obtain ⟨radius, radius_pos, near⟩ := exists_radius_measure_compl_lt (law := law) continuous
    (lastPace (divisionShape shape)) (Real.log 2 / 903264) (Finset.Icc first (max first last))
    ((measure_mono (Set.compl_subset_compl.2 window)).trans_lt reached)
  refine ⟨min radius 1, lt_min radius_pos one_pos, fun pace own others => ?_⟩
  refine (measure_mono fun start failed => ?_).trans near.le
  intro below
  refine Set.mem_ofPred.1 failed ?_
  intro step after
  have member : pace ∈ closedBall (lastPace (divisionShape shape)) radius := by
    refine mem_closedBall.2 ((dist_pi_le_iff radius_pos.le).2 fun coordinate => ?_)
    by_cases inside : coordinate ∈ Set.range (lastEntry (divisionShape shape))
    · obtain ⟨entry, rfl⟩ := inside
      rw [own, lastPace_lastEntry, dist_self]
      exact radius_pos.le
    · rw [lastPace_of_notMem inside, dist_zero_right, Real.norm_of_nonneg (others _ inside).1]
      exact (others _ inside).2.trans (min_le_left _ _)
  have low := below pace member
  rcases le_or_gt step last with early | late
  · exact .inl (largestLogit_of_jointLoss_lt decay_pos.le
      (low step (Finset.mem_Icc.2 ⟨after, early.trans (le_max_right _ _)⟩)))
  · have start_low := low first (Finset.mem_Icc.2 ⟨le_rfl, le_max_left _ _⟩)
    have pace_mem (coordinate : Coordinate (divisionShape shape)) :
        0 ≤ pace coordinate ∧ pace coordinate ≤ 1 := by
      by_cases inside : coordinate ∈ Set.range (lastEntry (divisionShape shape))
      · obtain ⟨entry, rfl⟩ := inside
        rw [own]
        norm_num
      · exact ⟨(others _ inside).1, (others _ inside).2.trans (min_le_right _ _)⟩
    obtain ⟨more, rfl⟩ := Nat.exists_eq_add_of_le' after
    rcases keeps rate rate_pos.le (rate_lt.trans_le (min_le_right _ _)) pace pace_mem _
      start_low.le more with ⟨past, before, coordinate, undecayed, far⟩ | lower
    · rw [← Function.iterate_add_apply] at far
      exact .inr ⟨late, past + first, by omega, coordinate, undecayed, far⟩
    · rw [← Function.iterate_add_apply] at lower
      exact .inl (largestLogit_of_jointLoss_lt decay_pos.le (lower.trans_lt start_low))

end Transformer.CapriMilli.Wide
