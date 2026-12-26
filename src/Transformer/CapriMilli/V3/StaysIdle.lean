module

public import Mathlib.Analysis.Complex.ExponentialBounds
public import Transformer.CapriMilli.V3.StaysWhile
public import Transformer.CapriMilli.V3.StaysZeros

/-!
# A start with a large penalty: right answers that the whole energy does not explain

Source: `experiments/capri_milli_mixed/src/model.rs`, the network of the ten seeds of
`experiments/capri_milli_convergence/task.md`, in real arithmetic.

`idleTable` is the checkpoint `letterTable`, which is right on the `9312` triples with `a = 0`, with
`50` in every place of the query matrices. The queries do nothing here, for `Out` is zero, but their
penalty is large: `ε Σ h` alone is over a hundred times the threshold `log 2 / 9312`
(`threshold_lt_penalty_idleTable`). So `activationRun_keeps_right` says nothing of a run from here.
`seedRun_right_while` does: all `9312` triples stay right for as long as the penalty, which is at
least `819200` at the start, has not fallen by more than `7000` (`idleTable_right_while`).
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Channel Layer Token)
open Grokking.FlatSpectrum.Training (adamPenalty adamPenalty_lower)
open Landscape.Neural (silu)

/-- `letterTable` with `50` in every place of the query matrices. -/
noncomputable def idleTable : Weights trainedShape
  | .projection _ role _ _ => if role = 0 then 50 else 0
  | other => letterTable other

theorem abs_idleTable_le (coordinate : Coordinate trainedShape) :
    |idleTable coordinate| ≤ 50 := by
  cases coordinate <;> simp only [idleTable, letterTable] <;> (try split_ifs) <;> norm_num

/-- The queries change no logit, because nothing of the attention is written. -/
theorem questionLogitsWith_idleTable : questionLogitsWith (shape := trainedShape) silu idleTable =
    questionLogitsWith (shape := trainedShape) silu letterTable := by
  funext question token
  rw [questionLogitsWith_eq_of_down_eq_zero silu (boundedSilu 6) (shape := trainedShape)
    (weights := idleTable) fun _ _ _ => rfl, questionLogitsWith_eq_of_down_eq_zero silu
      (boundedSilu 6) (shape := trainedShape) (weights := letterTable) fun _ _ _ => rfl]
  change Landscape.Neural.tiedReadout (tableRow idleTable) (hidden 6 idleTable _ 2) token =
    Landscape.Neural.tiedReadout (tableRow letterTable) (hidden 6 letterTable _ 2) token
  rw [hidden_of_writes_eq_zero 6 (weights := idleTable) (fun _ _ _ => rfl) fun _ _ _ => rfl,
    hidden_of_writes_eq_zero 6 (weights := letterTable) (fun _ _ _ => rfl) fun _ _ _ => rfl]
  rfl

theorem meanLossWith_idleTable_le : meanLossWith (shape := trainedShape) silu zeroTriples
    (WithLp.toLp 2 idleTable) ≤ 1 / 10 ^ 6 :=
  (congrArg (fun scores => Landscape.Neural.meanCrossEntropy zeroTriples scores fun question =>
    residueToken (Grokking.FlatSpectrum.DivisionSum.answer question))
      questionLogitsWith_idleTable).trans_le meanLossWith_letterTable_le

/-- The `65536` queries have a penalty of at least `12.5` each. -/
theorem le_seedPenalty_idleTable : 819200 ≤ seedPenalty idleTable := by
  let place (entry : Layer trainedShape.toShape × Channel trainedShape.toShape ×
      Channel trainedShape.toShape) : Coordinate trainedShape :=
    .projection entry.1 0 entry.2.1 entry.2.2
  have injective : Function.Injective place := by
    rintro ⟨_, _, _⟩ ⟨_, _, _⟩ same
    simpa [place] using same
  have each (entry : Layer trainedShape.toShape × Channel trainedShape.toShape ×
      Channel trainedShape.toShape) : (25 / 2 : ℝ) ≤ if decays (place entry) then
        adamPenalty (1 / 100) (idleTable (place entry)) else 0 := by
    have lower := adamPenalty_lower (lam := 1 / 100) (t := 50) (by norm_num)
      (by norm_num [abs_of_pos])
    change (25 / 2 : ℝ) ≤ adamPenalty (1 / 100) 50
    linarith
  have count : (Finset.univ (α := Layer trainedShape.toShape × Channel trainedShape.toShape ×
      Channel trainedShape.toShape)).card = 65536 := by
    rw [Finset.card_univ, Fintype.card_prod, Fintype.card_prod, card_channel, width_trainedShape,
      Fintype.card_fin]
    rfl
  have total := Finset.card_nsmul_le_sum Finset.univ _ _ fun entry _ => each entry
  rw [count, nsmul_eq_mul] at total
  have nonneg (coordinate : Coordinate trainedShape) : 0 ≤ if decays coordinate then
      adamPenalty (1 / 100) (idleTable coordinate) else 0 := by
    split_ifs
    · exact adamPenalty_nonneg (by norm_num) (by linarith [abs_idleTable_le coordinate])
    · exact le_rfl
  have part := Finset.sum_le_sum_of_injOn (s := Finset.univ) (t := Finset.univ) place
    injective.injOn (Finset.subset_univ _) (fun entry _ => le_refl (if decays (place entry) then
      adamPenalty (1 / 100) (idleTable (place entry)) else 0)) fun coordinate _ _ =>
        nonneg coordinate
  refine le_trans ?_ (total.trans part)
  norm_num

/-- **The penalty alone is over a hundred times the threshold**, so the condition of
`activationRun_keeps_right` fails here. -/
theorem threshold_lt_penalty_idleTable :
    100 * (Real.log 2 / zeroTriples.card) < 1 / 10 ^ 8 * seedPenalty idleTable := by
  rw [card_zeroTriples]
  have := le_seedPenalty_idleTable
  have := Real.log_two_lt_d9
  norm_num
  linarith

/-- **All `9312` triples with `a = 0` stay right while the penalty has fallen by at most `7000`**
since the start, or an offset or a gain has passed `128`. This is a case of `seedRun_right_while`
that `activationRun_keeps_right` does not have. That the penalty of a run from here falls slowly at
first is not said. -/
theorem idleTable_right_while : ∃ rateBound > 0, ∀ rate, 0 ≤ rate → rate ≤ rateBound →
    ∀ updates later,
      seedPenalty idleTable - seedPenalty (seedRun zeroTriples rate updates idleTable later).params
        ≤ 7000 →
      (∃ past ≤ later, ∃ coordinate, ¬ decays coordinate ∧
        128 < |(seedRun zeroTriples rate updates idleTable past).params coordinate|) ∨
      ∀ question ∈ zeroTriples, LargestLogitWith (shape := trainedShape) silu
        (seedRun zeroTriples rate updates idleTable later).params question := by
  obtain ⟨rateBound, rateBound_pos, right⟩ := seedRun_right_while zeroTriples (startRadius := 50)
    (by norm_num) 128 (margin := 1 / 10 ^ 6) (by norm_num)
  refine ⟨rateBound, rateBound_pos, fun rate rate_nonneg rate_le updates later fallen => ?_⟩
  refine right rate rate_nonneg rate_le updates idleTable (fun coordinate _ =>
    abs_idleTable_le coordinate) 0 later (Nat.zero_le _) (fallen.trans ?_)
  have loss_le := meanLossWith_idleTable_le
  change _ ≤ 10 ^ 8 * (Real.log 2 / _ - meanLossWith (shape := trainedShape) silu zeroTriples
    (WithLp.toLp 2 idleTable) - 1 / 10 ^ 6)
  rw [card_zeroTriples]
  have := Real.log_two_gt_d9
  norm_num at loss_le ⊢
  linarith

end Transformer.CapriMilli.V3
