module

public import Transformer.Grokking.Protocol.AdamConvergence.AnswersSeen
public import Transformer.Grokking.Protocol.AdamConvergence.AnswersWideFit

/-!
# A small table of phases for the theorems of `AnswersTurn` to `AnswersSeen`

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step`. The statements are not
there.

The table is `(1, i)`, one row and two columns, with all cells seen, `ε = 1` and decay `1 / 10`. The
factors of width `4` come from a run of AdamW (`exists_limit_phase_table`), so they satisfy the
identity of a limit and the bound on the second-order form, and `V` has a frame of two vectors in
its kernel. All factors with these two properties are within `1 / 4` of the table
(`near_phase_table`). The zero factors satisfy the identity too, but have the errors `1`; so they
fail the bound on the form.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Matrix
open Transformer.Grokking.FlatSpectrum Transformer.Grokking.FlatSpectrum.Training

/-- The columns of the table `(1, i)`. -/
noncomputable def phasePair : Fin 2 → ℂ := ![1, Complex.I]

lemma norm_phasePair (column : Fin 2) : ‖phasePair column‖ = 1 := by
  fin_cases column <;> simp [phasePair]

/-- Some factors of width `4` satisfy the hypotheses for the table `(1, i)`. -/
lemma exists_limit_phase_table : ∃ (U : Matrix (Fin 1) (Fin 4) ℂ) (V : Matrix (Fin 2) (Fin 4) ℂ),
    (∀ q, 1 / 10 * pairCoords U V q =
      -(pairField (fun X => mask Set.univ (X - vecMulVec (fun _ => 1) phasePair))
          (pairCoords U V) q /
        (|pairField (fun X => mask Set.univ (X - vecMulVec (fun _ => 1) phasePair))
          (pairCoords U V) q| + 1))) ∧
    ∀ direction, -(1 * (1 / 10) / 100) * ∑ q, direction q ^ 2 ≤ penalizedCurvature
      (pairField fun X => mask Set.univ (X - vecMulVec (fun _ => 1) phasePair)) 1 (1 / 10)
        (pairCoords U V) direction := by
  obtain ⟨rateBound, rateBound_pos, converges⟩ := adamW_converges_to_second_order
    (analyticAt_coordsLoss (k := Fin 4) (analyticAt_fitLoss (Set.univ : Set (Fin 1 × Fin 2))
      (vecMulVec (fun _ => 1) phasePair)))
    (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1) (decay := 1 / 10) (size := 1)
    (margin := 1 * (1 / 10) / 100) 10 (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  obtain ⟨rate, rate_pos, rate_lt⟩ := exists_between rateBound_pos
  obtain ⟨start, near, run⟩ := (MeasureTheory.Measure.dense_of_ae
    (converges rate rate_pos rate_lt)).inter_open_nonempty (Metric.ball 0 1) Metric.isOpen_ball
      ⟨0, Metric.mem_ball_self one_pos⟩
  obtain ⟨limit, -, balance, curved⟩ := run fun position =>
    (norm_le_pi_norm start position).trans (mem_ball_zero_iff.1 near).le
  rw [lossField_coordsLoss_mask, ← pairCoords_coords limit] at balance curved
  exact ⟨_, _, balance, curved⟩

/-- `RowsFit` for two columns, two vectors, the ratio `10` and the gain `1`. -/
lemma rowsFit_phase_table : RowsFit 2 2 10 1 := by
  intro reading errors middle peak high escape reading_nonneg errors_nonneg peak_nonneg
    escape_nonneg split cauchy peak_le above below escape_le _ cubic
  have middle_nonneg := peak_nonneg.trans peak_le
  have middle_le : middle ≤ 1 / 20 := by nlinarith [sq_nonneg (reading - 1)]
  have high_le : high ≤ 1 / 8 := by nlinarith
  have high_nonneg : 0 ≤ high := by nlinarith [sq_nonneg peak]
  have read : (10 * middle) ^ 2 ≤ reading ^ 2 :=
    pow_le_pow_left₀ (by positivity) (by linarith) 2
  have sent : escape ≤ middle ^ 2 := by
    rcases middle_nonneg.eq_or_lt with zero | positive
    · rw [← zero] at escape_le ⊢
      linarith
    · refine le_of_mul_le_mul_right ?_ positive
      nlinarith [mul_le_mul_of_nonneg_left (by nlinarith [sq_nonneg peak] : middle ≤ high)
        escape_nonneg, pow_pos positive 3]
  refine ⟨1, one_pos, Or.inl ?_⟩
  have value : costLevel 2 1 high = 2 * high + 201 / 25 := by
    unfold costLevel
    ring
  rw [value]
  nlinarith [mul_le_mul_of_nonneg_left high_le escape_nonneg,
    mul_le_mul_of_nonneg_left high_le (sq_nonneg reading)]

/-- **Every second-order limit of AdamW is near the table `(1, i)`**, at the width `4`, `ε = 1` and
decay `1 / 10`: factors that satisfy the identity of a limit and the bound on the second-order form
have errors of at most `1 / 4`.

Not promised: that a given run arrives at such factors, or anything about the division task. -/
theorem near_phase_table {U : Matrix (Fin 1) (Fin 4) ℂ} {V : Matrix (Fin 2) (Fin 4) ℂ}
    (limit : ∀ q, 1 / 10 * pairCoords U V q =
      -(pairField (fun X => mask Set.univ (X - vecMulVec (fun _ => 1) phasePair))
          (pairCoords U V) q /
        (|pairField (fun X => mask Set.univ (X - vecMulVec (fun _ => 1) phasePair))
          (pairCoords U V) q| + 1)))
    (curved : ∀ direction, -(1 * (1 / 10) / 100) * ∑ q, direction q ^ 2 ≤ penalizedCurvature
      (pairField fun X => mask Set.univ (X - vecMulVec (fun _ => 1) phasePair)) 1 (1 / 10)
        (pairCoords U V) direction) (column : Fin 2) :
    ‖(U * Vᴴ) 0 column - phasePair column‖ ≤ 1 / 4 := by
  obtain ⟨frame, isFrame⟩ := exists_isKernelFrame (count := 2) (by simp) V
  obtain ⟨largest, errors_le, closed⟩ := exists_errors_le (share := 1) (bound := 1 / 20)
    (level := 9) (gain := 1) isFrame (by simp) one_pos (by norm_num) one_pos one_pos (by simp)
    norm_phasePair limit curved (by
      have ratio : (1 : ℝ) / (1 / 10) = 10 := by norm_num
      rw [ratio]
      exact_mod_cast rowsFit_phase_table)
    (by norm_num) (by norm_num) (by norm_num [costLevel])
  have error := errors_le (0, column) trivial
  simp only [vecMulVec_apply, one_mul] at error
  norm_num at closed
  exact le_of_sq_le_sq (error.trans (by linarith)) (by norm_num)

/-- Such factors exist: a run of AdamW ends at them. -/
example : ∃ (U : Matrix (Fin 1) (Fin 4) ℂ) (V : Matrix (Fin 2) (Fin 4) ℂ),
    ∀ column, ‖(U * Vᴴ) 0 column - phasePair column‖ ≤ 1 / 4 := by
  obtain ⟨U, V, limit, curved⟩ := exists_limit_phase_table
  exact ⟨U, V, near_phase_table limit curved⟩

/-- The zero factors fail the bound on the second-order form. -/
example : ¬ ∀ direction, -(1 * (1 / 10) / 100) * ∑ q, direction q ^ 2 ≤ penalizedCurvature
    (pairField fun X => mask Set.univ (X - vecMulVec (fun _ => 1) phasePair)) 1 (1 / 10)
      (pairCoords (0 : Matrix (Fin 1) (Fin 4) ℂ) (0 : Matrix (Fin 2) (Fin 4) ℂ)) direction := by
  intro curved
  have near := near_phase_table (fun q => by
    rw [pairField_pairCoords, Matrix.mul_zero, Matrix.mul_zero]
    rcases q with ⟨entry | entry, part⟩ <;> cases part <;> simp [pairCoords, reIm]) curved 0
  norm_num [phasePair] at near

/-- The form along one vector of the kernel, with the row rescaled by `-1`. -/
example : ∃ (U : Matrix (Fin 1) (Fin 4) ℂ) (V : Matrix (Fin 2) (Fin 4) ℂ) (z : Fin 4 → ℂ),
    0 ≤ ∑ i, (2 * (star (∑ c, mask Set.univ (U * Vᴴ - vecMulVec (fun _ => 1) phasePair) i c *
          star (phasePair c)) * (1 + -1 * (∑ j, U i j * z j) ^ 2)).re +
        ‖∑ j, U i j * z j‖ ^ 2 * ∑ c, ‖mask Set.univ (of fun i c => -1 * (U * Vᴴ) i c +
          star (star (phasePair c))) i c‖ ^ 2 +
        rowCost (firstWeight 1 (1 / 10) (1 * (1 / 10) / 100)
          (mask Set.univ (U * Vᴴ - vecMulVec (fun _ => 1) phasePair)) V i)
          (fun j => 1 * star (z j) + -1 * (∑ j, U i j * z j) * U i j)) +
      ∑ c, rowCost (secondWeight 1 (1 / 10) (1 * (1 / 10) / 100)
        (mask Set.univ (U * Vᴴ - vecMulVec (fun _ => 1) phasePair)) U c)
        (fun j => star (phasePair c) * star (z j)) := by
  obtain ⟨U, V, -, curved⟩ := exists_limit_phase_table
  obtain ⟨frame, isFrame⟩ := exists_isKernelFrame (count := 2) (by simp) V
  exact ⟨U, V, frame 0, turn_nonneg curved (isFrame.kernel 0) (isFrame.unit 0) (fun _ => 1)
    (fun _ => -1) fun c => star (phasePair c)⟩

/-- The errors in the second column of the table, with the bound `1 / 10 · 9` on the costs. -/
example : ∃ (U : Matrix (Fin 1) (Fin 4) ℂ) (V : Matrix (Fin 2) (Fin 4) ℂ) (frame : Fin 2 → Fin 4 → ℂ),
    4 * ((Fintype.card (Fin 2) : ℕ) : ℝ) ^ 2 *
        ∑ i, ‖mask Set.univ (U * Vᴴ - vecMulVec (fun _ => 1) phasePair) i 1‖ ^ 2 ≤
      1 * (1 / 10) * 9 * (2 * ∑ i, ∑ l, ‖∑ j, U i j * frame l j‖ ^ 2 +
        frameCost (secondWeight 1 (1 / 10) (1 * (1 / 10) / 100)
          (mask Set.univ (U * Vᴴ - vecMulVec (fun _ => 1) phasePair)) U 1) frame) := by
  obtain ⟨U, V, limit, curved⟩ := exists_limit_phase_table
  obtain ⟨frame, isFrame⟩ := exists_isKernelFrame (count := 2) (by simp) V
  have ratio : (1 : ℝ) / (1 / 10) = 10 := by norm_num
  have rows := exists_row_bound (gain := 1) isFrame (by simp) one_pos (by norm_num) (by simp)
    norm_phasePair limit (by
      rw [ratio]
      exact_mod_cast rowsFit_phase_table)
  refine ⟨U, V, frame, column_nonneg isFrame curved (by norm_num) (fun i =>
    ((rows i).2.2 1 (1 / 20) one_pos (by norm_num)).trans ?_) 1⟩
  norm_num [costLevel]

/-- The form over the frame, with the rows as they are and with the rows rescaled by `-1`. -/
example (scale : ℂ) : ∃ (U : Matrix (Fin 1) (Fin 4) ℂ) (V : Matrix (Fin 2) (Fin 4) ℂ)
    (frame : Fin 2 → Fin 4 → ℂ), 0 ≤ ∑ i, (4 * Fintype.card (Fin 2) *
          (star (∑ c, mask Set.univ (U * Vᴴ - vecMulVec (fun _ => 1) phasePair) i c *
            star (phasePair c)) * 1).re +
        2 * (∑ l, ‖∑ j, U i j * frame l j‖ ^ 2) *
          ∑ c, ‖mask Set.univ (of fun i c => scale * (U * Vᴴ) i c +
            star (star (phasePair c))) i c‖ ^ 2 +
        turnCost (firstWeight 1 (1 / 10) (1 * (1 / 10) / 100)
          (mask Set.univ (U * Vᴴ - vecMulVec (fun _ => 1) phasePair)) V i) frame (U i) 1 scale) +
      ∑ c, ‖star (phasePair c)‖ ^ 2 * frameCost (secondWeight 1 (1 / 10) (1 * (1 / 10) / 100)
        (mask Set.univ (U * Vᴴ - vecMulVec (fun _ => 1) phasePair)) U c) frame := by
  obtain ⟨U, V, -, curved⟩ := exists_limit_phase_table
  obtain ⟨frame, isFrame⟩ := exists_isKernelFrame (count := 2) (by simp) V
  exact ⟨U, V, frame, frame_nonneg isFrame curved (fun _ => 1) (fun _ => scale) fun c =>
    star (phasePair c)⟩

/-- The readings of the row, bounded by the costs of the rows of `V`. -/
example : ∃ (U : Matrix (Fin 1) (Fin 4) ℂ) (V : Matrix (Fin 2) (Fin 4) ℂ) (frame : Fin 2 → Fin 4 → ℂ),
    0 ≤ ∑ i, -(1 * ‖reading (mask Set.univ (U * Vᴴ - vecMulVec (fun _ => 1) phasePair))
          phasePair i‖ ^ 2 / (1 * (1 / 10))) +
      ∑ c, frameCost (secondWeight 1 (1 / 10) (1 * (1 / 10) / 100)
        (mask Set.univ (U * Vᴴ - vecMulVec (fun _ => 1) phasePair)) U c) frame := by
  obtain ⟨U, V, limit, curved⟩ := exists_limit_phase_table
  obtain ⟨frame, isFrame⟩ := exists_isKernelFrame (count := 2) (by simp) V
  have ratio : (1 : ℝ) / (1 / 10) = 10 := by norm_num
  have rows := exists_row_bound (gain := 1) isFrame (by simp) one_pos (by norm_num) (by simp)
    norm_phasePair limit (by
      rw [ratio]
      exact_mod_cast rowsFit_phase_table)
  exact ⟨U, V, frame, reading_nonneg isFrame (by simp) norm_phasePair one_pos (by norm_num)
    (by norm_num) curved fun i => (rows i).1⟩

end Transformer.Grokking.Protocol.AdamConvergence
