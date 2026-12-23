module

public import Transformer.CapriMilli.V3.ExistsNearby
public import Transformer.CapriMilli.V3.ExistsTrained

/-!
# Starts with right answers have positive probability at the trained shape

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `train_division`;
`experiments/capri_milli_v2/capri_milli_v2.cu`, `initial`, which draws the table and the matrices
from centered Gaussians and sets the offsets to `0` and the gains to `1`.

The weights of `ExistsTrained.lean` have a loss below the threshold `log 2 / N` of `StaysRight.lean`
for every set of `N` seen triples (`trained_loss_lt`), and the offsets and gains of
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

open Grokking.FlatSpectrum.DivisionSum (Question)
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

/-- The checkpoint of `ExistsTrained.lean` has the offsets and gains of the start. -/
theorem exists_trained_agrees {activationBound loss : ℝ} (bound_pos : 0 < activationBound)
    (loss_gt : 96 * Real.exp (-32) < loss) : ∃ weights : Weights trainedShape,
      (∀ coordinate, ¬ decays coordinate → weights coordinate = undecayedStart _ coordinate) ∧
      ∀ question, questionLoss (shape := trainedShape) activationBound weights question < loss := by
  obtain ⟨weights, offsets, gains, small⟩ := exists_trained_weights_loss bound_pos loss_gt
  refine ⟨weights, fun coordinate undecayed => ?_, small⟩
  cases coordinate <;> first | exact offsets _ | exact gains _ _ | exact absurd rfl undecayed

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

end Transformer.CapriMilli.V3
