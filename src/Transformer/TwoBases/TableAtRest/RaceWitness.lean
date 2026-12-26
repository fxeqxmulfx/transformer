module

public import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
public import Transformer.TwoBases.TableAtRest.RaceWinner

/-!
# A race that the clock wins, by formulas

Source: the hypotheses of `RaceWinner.lean`. The loss falls at the rate `2 - 2 lead` up to the lead
`5 / 6` and at `1 / 3` from there on. The clock has the gain `1` and the length `1`, and the table
the gain `1 / 2` and the length `2 / (1 + 3 exp t)`. With the decay `1` that is a race, and its
start is lower than no weights. With the names of the two exchanged it is one that the table wins.
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Set Filter Topology MeasureTheory

/-- The slope of the loss of the witness. -/
noncomputable def witnessPull (lead : ℝ) : ℝ := max (1 / 3) (2 - 2 * lead)

/-- The loss of the witness. -/
noncomputable def witnessLoss (lead : ℝ) : ℝ := -∫ place in (0 : ℝ)..lead, witnessPull place

/-- The length of the table of the witness. -/
noncomputable def witnessTable (t : ℝ) : ℝ := 2 / (1 + 3 * Real.exp t)

lemma continuous_witnessPull : Continuous witnessPull := by
  unfold witnessPull
  fun_prop

lemma hasDerivAt_witnessLoss (lead : ℝ) : HasDerivAt witnessLoss (-witnessPull lead) lead :=
  (continuous_witnessPull.integral_hasStrictDerivAt 0 lead).hasDerivAt.neg

lemma witnessTable_mem {t : ℝ} (after : 0 ≤ t) : 0 < witnessTable t ∧ witnessTable t ≤ 1 / 2 := by
  have grows : 1 ≤ Real.exp t := Real.one_le_exp after
  rw [witnessTable]
  exact ⟨by positivity, by rw [div_le_div_iff₀ (by positivity) two_pos]; linarith⟩

/-- The lead of the witness is always past `5 / 6`, where the slope is `1 / 3`. -/
lemma witnessPull_eq {t : ℝ} (after : 0 ≤ t) :
    witnessPull (commonLead 1 (1 / 2) 1 (witnessTable t)) = 1 / 3 := by
  have cube := pow_pos (witnessTable_mem after).1 3
  exact max_eq_left (by rw [commonLead]; linarith)

lemma isRace_witness : IsRace
    (fun t => witnessPull (commonLead 1 (1 / 2) 1 (witnessTable t))) 1 (1 / 2) 1 (fun _ => 1)
    witnessTable where
  clock t after := (hasDerivAt_const t (1 : ℝ)).congr_deriv (by
    simp only [witnessPull_eq after]
    norm_num)
  table t after := by
    have below : (1 + 3 * Real.exp t : ℝ) ≠ 0 := by positivity
    refine ((hasDerivAt_const t (2 : ℝ)).div
      (((Real.hasDerivAt_exp t).const_mul 3).const_add 1) below).congr_deriv ?_
    simp only [witnessPull_eq after]
    rw [witnessTable]
    field_simp
    ring

/-- The start of the witness is lower than no weights. -/
lemma witness_low : sharedObjective witnessLoss 1 (1 / 2) 1 1 (witnessTable 0) < witnessLoss 0 := by
  have start : witnessTable 0 = 1 / 2 := by norm_num [witnessTable]
  have least : ∫ place in (0 : ℝ)..17 / 16, (2 - 2 * place) ≤
      ∫ place in (0 : ℝ)..17 / 16, witnessPull place :=
    intervalIntegral.integral_mono_on (by norm_num)
      (Continuous.intervalIntegrable (by fun_prop) _ _)
      (continuous_witnessPull.intervalIntegrable _ _) fun place _ => le_max_right _ _
  have value : ∫ place in (0 : ℝ)..17 / 16, (2 - 2 * place) = 2 * (17 / 16) - (17 / 16) ^ 2 := by
    rw [intervalIntegral.integral_sub intervalIntegrable_const
      (Continuous.intervalIntegrable (by fun_prop) _ _), intervalIntegral.integral_const,
      intervalIntegral.integral_const_mul, integral_id]
    norm_num
  rw [value] at least
  have none : witnessLoss 0 = 0 := by simp [witnessLoss]
  rw [none, sharedObjective, start, show (1 : ℝ) * 1 ^ 3 + 1 / 2 * (1 / 2) ^ 3 = 17 / 16 by norm_num,
    witnessLoss]
  norm_num at least ⊢
  linarith

/-- The clock of the witness takes over. -/
example := isRace_witness.clock_takes_over (loss := witnessLoss) (pull := witnessPull)
  hasDerivAt_witnessLoss continuous_witnessPull one_pos (by norm_num) one_pos
  (witnessTable_mem le_rfl).1 (by norm_num [witnessTable]) witness_low

/-- With the names exchanged the table is the block of the length `1`, and it stays. -/
example := IsRace.table_stays (loss := witnessLoss) (pull := witnessPull) (clockGain := 1 / 2)
  (tableGain := 1) (decay := 1) (clock := witnessTable) (table := fun _ => 1)
  hasDerivAt_witnessLoss (by simpa only [commonLead, add_comm] using isRace_witness.swap)
  continuous_witnessPull (by norm_num) one_pos one_pos (witnessTable_mem le_rfl).1
  (by norm_num [witnessTable])
  (by simpa only [sharedObjective, add_comm] using witness_low)

end Transformer.TwoBases.TableAtRest
