module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors.FitsRecorded
public import Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors.Rank
public import Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors.Runs

/-!
# Weights that satisfy the hypotheses of the theorems on real factors

Source: none; these are the closed examples of `Form`, `Readings`, `PairErrors`, `RowsFit`, `Errors`,
`Rank` and `Model`. The table has one summand, `9312` pairs and the number `1` in every cell, and the
width is `32`. AdamW with `ε = 85` and the decay `1` ends at weights with the two properties of a
limit (`exists_trained_table`); all pairs are of one kind, so the codes span one dimension and leave
`31`.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors

open Matrix
open Transformer.Grokking.FlatSpectrum Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.Protocol.AdamConvergence

/-- The table with one summand, `9312` pairs and `1` in every cell. -/
noncomputable def constantTable : Matrix (Fin 1) (Fin 9312) ℂ := vecMulVec (fun _ => 1) fun _ => 1

/-- **Weights at a second-order limit whose codes leave `31` dimensions free.** -/
theorem exists_trained_table : ∃ (readout : Matrix (Fin 1) (Fin 32) ℂ)
    (code : Matrix (Fin 9312) (Fin 32) ℝ) (vectors : Fin 31 → Fin 32 → ℝ),
      IsKernelFrame (asComplex code) (fun index place => (vectors index place : ℂ)) ∧
        RealLimit Set.univ constantTable 85 1 readout code ∧
          RealCurved Set.univ constantTable 85 1 (85 * 1 / 100) readout code := by
  obtain ⟨weights, limit, curved⟩ := exists_real_second_order_limit Set.univ constantTable (Fin 32)
    (eps := 85) (decay := 1) (margin := 85 * 1 / 100) (by norm_num) one_pos (by norm_num)
  have small := rank_code_le (fun _ : Fin 9312 => ()) (by norm_num) one_pos limit
    (fun _ _ _ _ => Iff.rfl) fun _ _ _ _ => rfl
  obtain ⟨vectors, isFrame⟩ := exists_real_frame_of_rank (count := 31) (codeOf weights) (by
    rw [Fintype.card_fin]
    rw [Fintype.card_unit] at small
    omega)
  exact ⟨_, _, vectors, isFrame, limit, curved⟩

/-- The inequality of the rows for these numbers. -/
lemma constantTable_fits : RealRowsFit (Fintype.card (Fin 9312)) (Fintype.card (Fin 31)) (85 / 1)
    (1 / 100) := by
  rw [Fintype.card_fin, Fintype.card_fin]
  norm_num only [Nat.cast_ofNat]
  exact realRowsFit_of_ratio le_rfl

/-- The hypotheses of `reading_form_nonneg` and `exists_summand_bound`. -/
example : ∃ (readout : Matrix (Fin 1) (Fin 32) ℂ) (code : Matrix (Fin 9312) (Fin 32) ℝ)
    (vectors : Fin 31 → Fin 32 → ℝ), 0 ≤ ∑ column, -(1 / 100 * ‖reading (mask Set.univ
        (readout * (asComplex code)ᴴ - constantTable)) (fun _ => 1) column‖ ^ 2 / (85 * 1)) +
      ∑ vector, ∑ row, codeCost 85 1 (85 * 1 / 100) (mask Set.univ
        (readout * (asComplex code)ᴴ - constantTable)) readout (vectors vector) row := by
  obtain ⟨readout, code, vectors, isFrame, limit, curved⟩ := exists_trained_table
  exact ⟨readout, code, vectors, reading_form_nonneg isFrame (by simp) (by simp) (by norm_num)
    one_pos (by norm_num) curved fun column => (exists_summand_bound isFrame (by simp) (by norm_num)
      one_pos (by simp) (by simp) column (limit.readouts column) constantTable_fits).1⟩

/-- The hypotheses of `sum_codeCost_le` and `sum_sent_le`. -/
example : ∃ (readout : Matrix (Fin 1) (Fin 32) ℂ) (vectors : Fin 31 → Fin 32 → ℝ),
    ∑ column, ∑ vector, ‖∑ place, readout column place * (vectors vector place : ℂ)‖ ^ 2 ≤
      4 / 27 * (1 / 85 * (Fintype.card (Fin 9312) * (85 * 1 * (2 * (Fintype.card (Fin 1) / 4 *
        (1 / 85)) ^ 2 + 4 * (Fintype.card (Fin 1) / 4 * (1 / 85)) +
          201 / 100 * Fintype.card (Fin 31)))) / (1 / 100)) := by
  obtain ⟨readout, code, vectors, isFrame, limit, curved⟩ := exists_trained_table
  exact ⟨readout, vectors, sum_sent_le isFrame (by simp) (by norm_num) one_pos (by norm_num)
    (by simp) (by simp) limit curved constantTable_fits fun row => sum_codeCost_le isFrame
      (by norm_num) one_pos (by simp) (by simp) limit row⟩

/-- The hypotheses of `pair_errors_le`: a bound on the costs is their sum. -/
example : ∃ (readout : Matrix (Fin 1) (Fin 32) ℂ) (code : Matrix (Fin 9312) (Fin 32) ℝ)
    (vectors : Fin 31 → Fin 32 → ℝ) (most : ℝ), (Fintype.card (Fin 31) : ℝ) ^ 2 * ∑ column,
        ‖mask Set.univ (readout * (asComplex code)ᴴ - constantTable) column 0‖ ^ 2 ≤
      most * (∑ column, ∑ vector, ‖∑ place, readout column place * vectors vector place‖ ^ 2 +
        ∑ vector, codeCost 85 1 (85 * 1 / 100) (mask Set.univ
          (readout * (asComplex code)ᴴ - constantTable)) readout (vectors vector) 0) := by
  obtain ⟨readout, code, vectors, isFrame, limit, curved⟩ := exists_trained_table
  have costs (column : Fin 1) := (exists_summand_bound isFrame (by simp) (by norm_num) one_pos
    (by simp) (by simp) column (limit.readouts column) constantTable_fits).2.2 1
      (Fintype.card (Fin 9312) / 4) one_pos (by norm_num)
  refine ⟨readout, code, vectors, _, pair_errors_le isFrame (by norm_num) one_pos (by norm_num)
    curved (mul_pos (by norm_num) (costLevel_pos (by simp) one_pos (by positivity))) costs 0⟩

/-- The hypotheses of `form_nonneg` and `two_turns_nonneg`, for the first vector of the frame. -/
example : ∃ (readout : Matrix (Fin 1) (Fin 32) ℂ) (code : Matrix (Fin 9312) (Fin 32) ℝ)
    (vector : Fin 32 → ℝ), code *ᵥ vector = 0 ∧ ∑ place, vector place ^ 2 = 1 ∧
      RealCurved Set.univ constantTable 85 1 (85 * 1 / 100) readout code := by
  obtain ⟨readout, code, vectors, isFrame, limit, curved⟩ := exists_trained_table
  exact ⟨readout, code, vectors 0, (real_frame_facts isFrame 0).1, (real_frame_facts isFrame 0).2,
    curved⟩

/-- The hypotheses of `code_eq_of_same`: two pairs of the trained weights have one code. -/
example : ∃ code : Matrix (Fin 9312) (Fin 32) ℝ, code 0 = code 1 := by
  obtain ⟨readout, code, vectors, isFrame, limit, curved⟩ := exists_trained_table
  exact ⟨code, code_eq_of_same (by norm_num) one_pos limit (fun _ => Iff.rfl) fun _ => rfl⟩

end Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors
