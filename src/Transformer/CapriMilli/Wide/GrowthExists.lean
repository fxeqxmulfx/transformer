module

public import Transformer.CapriMilli.Wide.GrowthLoss

/-!
# A much wider Capri-Milli: nearly best writes exist

The theorems on many stages assume that the write of every stage has mean square at most `1` and
comes within a tolerance of the best loss of such a write. For every stream and every tolerance
`> 0` there is such a write, because the loss is not negative (`exists_nearly_best_write`), and so
there is such a sequence of stages from every start (`exists_nearly_best_stages`). So the
assumptions are never empty. That gradient descent finds such writes is target T9b of
`WideTargets.lean` and not shown here.
-/

@[expose] public section

open Transformer.Landscape.Neural (crossEntropy crossEntropy_nonneg meanSquare)

namespace Transformer.CapriMilli.Wide

variable {channel category : Type*} [Fintype channel] [Fintype category]

/-- Some write of mean square at most `1` is within `tolerance` of the best one. -/
theorem exists_nearly_best_write (scale : ℝ) (rows : category → channel → ℝ) (target : category)
    {tolerance : ℝ} (tolerance_pos : 0 < tolerance) (base : channel → ℝ) :
    ∃ write : channel → ℝ, meanSquare write ≤ 1 ∧ ∀ other : channel → ℝ, meanSquare other ≤ 1 →
      crossEntropy (scoresAfter scale rows base write) target ≤
        crossEntropy (scoresAfter scale rows base other) target + tolerance := by
  set losses := (fun write => crossEntropy (scoresAfter scale rows base write) target) ''
    {write | meanSquare write ≤ 1}
  have some : losses.Nonempty := ⟨_, 0, by simp [meanSquare], rfl⟩
  have below : BddBelow losses := ⟨0, by
    rintro _ ⟨write, -, rfl⟩
    exact crossEntropy_nonneg _ _⟩
  obtain ⟨_, ⟨write, write_le, rfl⟩, close⟩ :=
    exists_lt_of_csInf_lt some (lt_add_of_pos_right (sInf losses) tolerance_pos)
  exact ⟨write, write_le, fun other other_le => close.le.trans
    (add_le_add_left (csInf_le below ⟨other, other_le, rfl⟩) tolerance)⟩

/-- **From every start there are stages that are all nearly the best.** -/
theorem exists_nearly_best_stages (scale : ℝ) (rows : category → channel → ℝ) (target : category)
    {tolerance : ℝ} (tolerance_pos : 0 < tolerance) (start : channel → ℝ) :
    ∃ base writes : ℕ → channel → ℝ, base 0 = start ∧ (∀ stage, meanSquare (writes stage) ≤ 1) ∧
      (∀ stage index, base (stage + 1) index = base stage index + scale * writes stage index) ∧
      ∀ stage, ∀ write : channel → ℝ, meanSquare write ≤ 1 →
        crossEntropy (scoresAfter scale rows (base stage) (writes stage)) target ≤
          crossEntropy (scoresAfter scale rows (base stage) write) target + tolerance := by
  choose best best_le nearly using exists_nearly_best_write scale rows target tolerance_pos
  set base : ℕ → channel → ℝ := fun stage =>
    (fun stream index => stream index + scale * best stream index)^[stage] start
  exact ⟨base, fun stage => best (base stage), rfl, fun stage => best_le _,
    fun stage index => by simp only [base, Function.iterate_succ_apply'], fun stage => nearly _⟩

/-! The witnesses: the two classes of `twoRows`. -/

example := exists_nearly_best_write 1 twoRows 0 one_pos 0

example := exists_nearly_best_stages 1 twoRows 0 one_pos 0

end Transformer.CapriMilli.Wide
