module

public import Mathlib.Analysis.Complex.ExponentialBounds
public import Transformer.CapriMilli.V3.ExistsTrained
public import Transformer.CapriMilli.V3.StaysRuns
public import Transformer.Grokking.Protocol.AdamConvergence.RegionNetwork

/-!
# Starts with right answers have positive probability at the trained shape

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `train_division`;
`experiments/capri_milli_v2/capri_milli_v2.cu`, `initial`, which draws the table and the matrices
from centered Gaussians and sets the offsets to `0` and the gains to `1`.

The weights of `ExistsTrained.lean` have a loss below the threshold `log 2 / N` of `StaysRight.lean`
for every set of `N` seen triples (`trained_loss_lt`, `threshold_le`), and the offsets and gains of
the start. So a neighbourhood of them has positive probability under the initialization:

* the network answers all `903264` triples right before training with positive probability
  (`initialLaw_trained_right_pos`);
* for every small decay and every `ε` small enough for that decay, an open set of starts of
  positive probability has an energy below the threshold (`exists_trained_starts_energy_lt`).

The probability is positive and not computed, and nothing says that it is not extremely small: the
neighbourhood is that of weights written by hand, whose size is not bounded. Nothing here is about
the share of the recorded runs that end right.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Filter Topology
open Grokking.FlatSpectrum.DivisionSum (Question card_question)
open Grokking.FlatSpectrum.Training (adamPenalty)
open Grokking.Protocol.AdamConvergence

/-- The construction reaches losses below `log 2 / 903264`. -/
theorem trained_loss_lt : 96 * Real.exp (-32) < Real.log 2 / 903264 := by
  have base : (2.7 : ℝ) ^ 32 ≤ Real.exp 32 := by
    rw [show (32 : ℝ) = (32 : ℕ) by norm_num, ← Real.exp_one_pow]
    gcongr
    linarith [Real.exp_one_gt_d9]
  have size : (903264 * 96 * 2 : ℝ) ≤ Real.exp 32 := le_trans (by norm_num) base
  have half := Real.log_two_gt_d9
  rw [Real.exp_neg, ← div_eq_mul_inv, div_lt_div_iff₀ (Real.exp_pos _) (by norm_num)]
  nlinarith

variable {shape : Shape}

/-- A mean of losses below a number is below it. -/
theorem meanLoss_lt_of_questionLoss_lt {activationBound loss : ℝ}
    {parameters : EuclideanSpace ℝ (Coordinate (divisionShape shape))}
    (small : ∀ question, questionLoss activationBound (WithLp.ofLp parameters) question < loss)
    {seen : Finset Question} (nonempty : seen.Nonempty) :
    meanLoss activationBound seen parameters < loss := by
  rw [meanLoss_eq, div_lt_iff₀ (by exact_mod_cast nonempty.card_pos)]
  calc _ < ∑ _question ∈ seen, loss := Finset.sum_lt_sum_of_nonempty nonempty
        fun question _ => small question
    _ = loss * seen.card := by rw [Finset.sum_const, nsmul_eq_mul, mul_comm]

/-- The threshold for all triples is the smallest one. -/
theorem threshold_le {seen : Finset Question} (nonempty : seen.Nonempty) :
    Real.log 2 / 903264 ≤ Real.log 2 / seen.card := by
  have count_le : (seen.card : ℝ) ≤ 903264 := by
    exact_mod_cast card_question ▸ Finset.card_le_univ seen
  exact div_le_div_of_nonneg_left (Real.log_nonneg one_le_two)
    (by exact_mod_cast nonempty.card_pos) count_le

/-- The checkpoint of `ExistsTrained.lean` has the offsets and gains of the start. -/
theorem exists_trained_agrees {activationBound loss : ℝ} (bound_pos : 0 < activationBound)
    (loss_gt : 96 * Real.exp (-32) < loss) : ∃ weights : Weights trainedShape,
      (∀ coordinate, ¬ decays coordinate → weights coordinate = undecayedStart _ coordinate) ∧
      ∀ question, questionLoss (shape := trainedShape) activationBound weights question < loss := by
  obtain ⟨weights, offsets, gains, small⟩ := exists_trained_weights_loss bound_pos loss_gt
  refine ⟨weights, fun coordinate undecayed => ?_, small⟩
  cases coordinate <;> first | exact offsets _ | exact gains _ _ | exact absurd rfl undecayed

theorem continuous_questionLoss (activationBound : ℝ) (question : Question) :
    Continuous fun start : Weights (divisionShape shape) =>
      questionLoss activationBound start question :=
  (continuous_iff_continuousAt.2 fun point =>
    (analyticAt_questionLoss activationBound question point).continuousAt).comp
      (PiLp.continuous_toLp 2 _)

/-- Losses below a number stay below it near the weights. -/
theorem eventually_questionLoss_lt {activationBound loss : ℝ}
    {weights : Weights (divisionShape shape)}
    (small : ∀ question, questionLoss activationBound weights question < loss) :
    ∀ᶠ start in 𝓝 weights, ∀ question, questionLoss activationBound start question < loss :=
  eventually_all.2 fun question =>
    (continuous_questionLoss activationBound question).continuousAt.eventually_lt_const
      (small question)

/-- Near weights with small losses and the offsets and gains of the start the network answers every
triple right. -/
theorem initialLaw_right_pos_of_loss {activationBound : ℝ}
    {variance : Coordinate (divisionShape shape) → NNReal}
    (variance_pos : ∀ coordinate, decays coordinate → 0 < variance coordinate)
    {weights : Weights (divisionShape shape)}
    (agrees : ∀ coordinate, ¬ decays coordinate →
      weights coordinate = undecayedStart _ coordinate)
    (small : ∀ question, questionLoss activationBound weights question < Real.log 2 / 903264) :
    0 < initialLaw decays variance (undecayedStart (divisionShape shape))
      {start | ∀ question, LargestLogit activationBound start question} := by
  refine initialLaw_pos_of_mem_nhds decays variance_pos agrees (mem_of_superset
    (eventually_questionLoss_lt small) fun start low question => ?_)
  refine largestLogit_of_meanLoss_lt (seen := {question})
    (parameters := WithLp.toLp 2 start) ?_ question (Finset.mem_singleton_self _)
  exact (meanLoss_lt_of_questionLoss_lt low (Finset.singleton_nonempty _)).trans_le
    (threshold_le (Finset.singleton_nonempty _))

/-- Near weights with small losses and the offsets and gains of the start the energy is below the
threshold, for every small decay and every `ε` small enough for that decay. -/
theorem exists_starts_energy_lt_of_loss {activationBound loss : ℝ}
    {variance : Coordinate (divisionShape shape) → NNReal}
    (variance_pos : ∀ coordinate, decays coordinate → 0 < variance coordinate)
    {weights : Weights (divisionShape shape)}
    (agrees : ∀ coordinate, ¬ decays coordinate →
      weights coordinate = undecayedStart _ coordinate)
    (small : ∀ question, questionLoss activationBound weights question < loss)
    (loss_lt : loss < Real.log 2 / 903264) :
    ∃ startRadius > 0, ∀ decay, 0 < decay → decay * startRadius < 1 → ∃ epsBound > 0,
      ∀ eps, 0 < eps → eps < epsBound → ∃ starts : Set (Weights (divisionShape shape)),
        IsOpen starts ∧
        0 < initialLaw decays variance (undecayedStart (divisionShape shape)) starts ∧
          ∀ start ∈ starts, (∀ coordinate, |start coordinate| ≤ startRadius) ∧
            ∀ seen : Finset Question, seen.Nonempty →
              energy (meanLoss activationBound seen) decays eps decay (WithLp.toLp 2 start) <
                Real.log 2 / seen.card := by
  have size_le (coordinate : Coordinate (divisionShape shape)) :
      |weights coordinate| ≤ ∑ other, |weights other| :=
    Finset.single_le_sum (f := fun other => |weights other|) (fun _ _ => abs_nonneg _)
      (Finset.mem_univ coordinate)
  have radius_pos : 0 < 1 + ∑ other, |weights other| := by positivity
  refine ⟨1 + ∑ other, |weights other|, radius_pos, fun decay decay_pos inside => ?_⟩
  set penalty : Weights (divisionShape shape) → ℝ := fun start =>
    ∑ coordinate, if decays coordinate then adamPenalty decay (start coordinate) else 0
  refine ⟨(Real.log 2 / 903264 - loss) / (|penalty weights| + 1),
    div_pos (sub_pos.2 loss_lt) (by positivity), fun eps eps_pos eps_lt => ?_⟩
  rw [lt_div_iff₀ (by positivity)] at eps_lt
  have penalty_near : ∀ᶠ start in 𝓝 weights, penalty start < |penalty weights| + 1 := by
    have continuous := (continuousAt_energy (loss := fun _ => 0) (decays := decays)
      (point := WithLp.toLp 2 weights) continuousAt_const 1 decay_pos fun coordinate _ =>
        lt_of_le_of_lt (mul_le_mul_of_nonneg_left ((size_le coordinate).trans
          (le_add_of_nonneg_left zero_le_one)) decay_pos.le) inside).comp
            (PiLp.continuous_toLp 2 _).continuousAt
    simp only [energy, zero_add, one_mul, Function.comp_def] at continuous
    exact continuous.eventually_lt_const ((le_abs_self _).trans_lt (lt_add_one _))
  have bounded_near : ∀ᶠ start in 𝓝 weights, ∀ coordinate,
      |start coordinate| ≤ 1 + ∑ other, |weights other| := by
    refine eventually_all.2 fun coordinate => ?_
    have continuous : Continuous fun start : Weights (divisionShape shape) => |start coordinate| :=
      (continuous_apply coordinate).abs
    exact (continuous.continuousAt.eventually_lt_const
      ((size_le coordinate).trans_lt (lt_one_add _))).mono fun _ => le_of_lt
  have near := bounded_near.and ((eventually_questionLoss_lt small).and penalty_near)
  refine ⟨interior _, isOpen_interior, initialLaw_pos_of_mem_nhds decays variance_pos agrees
    (interior_mem_nhds.2 near), fun start member => ?_⟩
  obtain ⟨bounded, low, light⟩ := interior_subset member
  refine ⟨bounded, fun seen nonempty => lt_of_lt_of_le ?_ (threshold_le nonempty)⟩
  have mean := meanLoss_lt_of_questionLoss_lt (parameters := WithLp.toLp 2 start) low nonempty
  have weighted : eps * penalty start ≤ eps * (|penalty weights| + 1) :=
    mul_le_mul_of_nonneg_left light.le eps_pos.le
  change meanLoss activationBound seen (WithLp.toLp 2 start) + eps * penalty start < _
  linarith

/-- **Before any training the network answers all `903264` triples right with positive
probability**, at the trained shape and for every nondegenerate Gaussian initialization of the
table and the matrices, with offsets `0` and gains `1`. The probability is not computed. -/
theorem initialLaw_trained_right_pos {activationBound : ℝ} (bound_pos : 0 < activationBound)
    {variance : Coordinate trainedShape → NNReal}
    (variance_pos : ∀ coordinate, decays coordinate → 0 < variance coordinate) :
    0 < initialLaw decays variance (undecayedStart trainedShape)
      {start | ∀ question, LargestLogit (shape := trainedShape) activationBound start question} :=
  let ⟨_, agrees, small⟩ := exists_trained_agrees bound_pos trained_loss_lt
  initialLaw_right_pos_of_loss (shape := trainedShape) variance_pos agrees small

/-- **Starts below the threshold have positive probability**, at the trained shape: for every
decay below some bound and every `ε` below some bound for that decay, an open set of starts with
bounded table and matrices has an energy below `log 2 / N`, whatever the `N` seen triples are. -/
theorem exists_trained_starts_energy_lt {activationBound : ℝ} (bound_pos : 0 < activationBound)
    {variance : Coordinate trainedShape → NNReal}
    (variance_pos : ∀ coordinate, decays coordinate → 0 < variance coordinate) :
    ∃ startRadius > 0, ∀ decay, 0 < decay → decay * startRadius < 1 → ∃ epsBound > 0,
      ∀ eps, 0 < eps → eps < epsBound → ∃ starts : Set (Weights trainedShape), IsOpen starts ∧
        0 < initialLaw decays variance (undecayedStart trainedShape) starts ∧ ∀ start ∈ starts,
          (∀ coordinate, |start coordinate| ≤ startRadius) ∧
          ∀ seen : Finset Question, seen.Nonempty →
            energy (meanLoss (shape := trainedShape) activationBound seen) decays eps decay
              (WithLp.toLp 2 start) < Real.log 2 / seen.card :=
  let ⟨_, loss_gt, loss_lt⟩ := exists_between trained_loss_lt
  let ⟨_, agrees, small⟩ := exists_trained_agrees bound_pos loss_gt
  exists_starts_energy_lt_of_loss (shape := trainedShape) variance_pos agrees small loss_lt

/-! The witnesses, with the variance `1`. -/

example := initialLaw_trained_right_pos (activationBound := 6) (by norm_num) (variance := 1)
  fun _ _ => one_pos

example := exists_trained_starts_energy_lt (activationBound := 6) (by norm_num) (variance := 1)
  fun _ _ => one_pos

example := exists_trained_agrees (activationBound := 6) (by norm_num) trained_loss_lt

example := threshold_le (Finset.singleton_nonempty (((0, 1), 0) : Question))

end Transformer.CapriMilli.V3
