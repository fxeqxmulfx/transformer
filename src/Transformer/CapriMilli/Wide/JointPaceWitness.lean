module

public import Transformer.CapriMilli.Wide.JointLowLoss
public import Transformer.CapriMilli.Wide.JointRateStartFit

/-!
# A much wider Capri-Milli, all weights trained together: there are prepared starts

`exists_prepared_weights`: weights that satisfy `Prepared`, for a network with one block, one pass
and one unit for each question. They are taken from the law of the start, which gives them with a
high probability (`exists_prepared`). The examples apply the theorems about prepared starts to them.
-/

@[expose] public section

open Transformer.Capri (rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question card_question)
open Transformer.Grokking.Protocol.AdamConvergence (isProbabilityMeasure_initialLaw undecayedStart)

namespace Transformer.CapriMilli.Wide

/-- **There are prepared starts.** -/
theorem exists_prepared_weights : ∃ shape : Shape, shape.layers = 1 ∧ shape.passes = 1 ∧
    ∃ gap > 0, ∃ size : ℝ, ∃ weights : Weights (divisionShape shape),
      Prepared 6 gap size weights := by
  have eps_pos := rowEps_pos
  obtain ⟨channelBound, prepares⟩ := exists_prepared (chance := 1 / 2) (by norm_num)
  set shape := widened ⟨channelBound + 1, Nat.succ_pos _⟩ 1 groupSize with shape_eq
  have wide : channelBound ≤ shape.width := by
    change _ ≤ (channelBound + 1) * (2 * 1)
    omega
  obtain ⟨variance, positive, table, little⟩ := exists_quiet_variance shape
    (limit := rowEps * (1 / 2) ^ 2 / 10000) (by positivity)
  obtain ⟨gap, gap_pos, size, seldom⟩ := prepares shape rfl wide card_question.le
    (activationBound := 6) (by norm_num) variance (fun _ _ => positive _) table little
  have := isProbabilityMeasure_initialLaw decays variance (undecayedStart (divisionShape shape))
  obtain ⟨weights, prepared⟩ := exists_of_seldom seldom (by norm_num)
  exact ⟨shape, rfl, rfl, gap, gap_pos, size, weights, prepared⟩

example : ∃ shape : Shape, ∃ weights : Weights (divisionShape shape), Reaches 6
    (96 * Real.exp (-((divisionShape shape).width / 32))) (WithLp.toLp 2 weights) := by
  obtain ⟨shape, one_block, one_pass, _, _, _, weights, prepared⟩ := exists_prepared_weights
  exact ⟨shape, weights, prepared.reaches one_block one_pass⟩

example : ∃ shape : Shape, ∃ size : ℝ, ∃ weights : Weights (divisionShape shape),
    OthersAtMost size (WithLp.toLp 2 weights) := by
  obtain ⟨shape, _, _, _, _, size, weights, prepared⟩ := exists_prepared_weights
  exact ⟨shape, size, weights, prepared.othersAtMost⟩

example := isClosed_prepared (shape := widened 1 1 1) rfl 6 1 1

end Transformer.CapriMilli.Wide
