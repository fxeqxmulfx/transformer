module

public import Transformer.CapriMilli.V7.Scaling
public import Transformer.CapriMilli.V7.Layer

/-!
# Does multiplying by two fix the length?

Field Notes, *Normalize on write, scale on read*, “Why does a loop read
twice the mean?”, “Does multiplying by two fix the length?” and “What
changes in the last degree?”. The geometric examples use unit RMS as
a reference. Actual writes have a strictly positive stabilizer.
-/

@[expose] public noncomputable section

namespace Transformer.CapriMilli.V7

open Landscape.Neural (meanSquare rmsNorm rmsNorm_radicand_pos)

/-- The squared length in RMS units after either kind of stabilized
write, including the zero input. Source: `rows.kernite`, `inverse`, and
`attention.kernite`, `normalize_head`. -/
theorem stabilized_square {width : ℕ} (row : Vector width) {epsilon : ℝ}
    (positive : 0 < epsilon) :
    meanSquare (rmsNorm epsilon row) =
        meanSquare row / (epsilon + meanSquare row) ∧
      meanSquare (rmsNorm epsilon row) < 1 := by
  have denominator := rmsNorm_radicand_pos positive row
  have exactValue : meanSquare (rmsNorm epsilon row) =
      meanSquare row / (epsilon + meanSquare row) := by
    unfold meanSquare rmsNorm
    simp only [div_pow, Real.sq_sqrt denominator.le, ← Finset.sum_div]
    exact div_right_comm _ _ _
  refine ⟨exactValue, ?_⟩
  rw [exactValue, div_lt_one denominator]
  linarith

example : (0 : ℝ) < 1 / 100000 ∧ (0 : ℝ) < 1 / 8388608 := by norm_num

/-- The depth write and every head write satisfy the strict bound.
Source: `rows.kernite` and `attention.kernite`, the two stabilizers. -/
theorem write_bounds (row : State) (head : Fin 4) :
    meanSquare (write row) < 1 ∧ meanSquare (headWrite row head) < 1 := by
  unfold write headWrite
  constructor
  · exact (stabilized_square row (by norm_num : (0 : ℝ) < 1 / 100000)).2
  · exact (stabilized_square _ (by norm_num : (0 : ℝ) < 1 / 8388608)).2

/-- Four perpendicular rows with RMS one yield a message with RMS one.
The hypothesis describes the ideal reference rows from Field Notes,
“Why does a loop read twice the mean?”. -/
theorem message_perpendicular (memory : Memory)
    (geometry : ∀ first second, ∑ channel, memory first channel * memory second channel =
      if first = second then 128 else 0) :
    meanSquare (message 0 memory) = 1 := by
  have energy := sum_squared_read (fun channel index => memory index channel)
    (fun _ => 1 / 2) (by simpa only [Fintype.card_fin, Nat.cast_ofNat] using geometry)
  rw [message_initial]
  simp only [meanSquare, Pi.smul_apply, Finset.sum_apply, smul_eq_mul, Finset.mul_sum]
  simp only [mul_comm (1 / 2 : ℝ)]
  rw [energy]
  norm_num

/-- Four coordinate axes realize the reference geometry in width 128. -/
def axes : Memory :=
  fun index channel => if channel = (⟨index.val, by omega⟩ : Fin 128) then Real.sqrt 128 else 0

example : ∀ first second, ∑ channel, axes first channel * axes second channel =
    if first = second then 128 else 0 := by
  intro first second
  simp only [axes, ite_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
  have square : Real.sqrt 128 * Real.sqrt 128 = 128 := by
    rw [← sq, Real.sq_sqrt (by norm_num)]
  fin_cases first <;> fin_cases second <;> norm_num [square]

/-- Two copies of each row leave their sum available to the controller.
Source: Field Notes, “Does multiplying by two fix the length?”. -/
theorem message_pairs (first second : State) :
    message 0 ![first, first, second, second] = first + second := by
  rw [message_initial, Fin.sum_univ_four]
  funext channel
  simp
  ring

/-- The two cross terms explain the slider even for rows of unequal
length. Source: Field Notes, “Does multiplying by two fix the length?”. -/
theorem message_pairs_square (first second : State) :
    meanSquare (message 0 ![first, first, second, second]) =
      meanSquare first + meanSquare second +
        2 * (∑ channel, first channel * second channel) / 128 := by
  rw [message_pairs]
  have expand (channel : Fin 128) : (first channel + second channel) ^ 2 =
      first channel ^ 2 + second channel ^ 2 + 2 * (first channel * second channel) := by ring
  simp only [meanSquare, Pi.add_apply, expand, Finset.sum_add_distrib, ← Finset.mul_sum,
    Fintype.card_fin, Nat.cast_ofNat]
  ring

/-- At opposite directions a doubled mean can vanish. For two identical
directions it doubles the row. Source: Field Notes, “What changes in the
last degree?”. -/
theorem message_extremes (row : State) :
    message 0 ![row, row, -row, -row] = 0 ∧
      message 0 ![row, row, row, row] = (2 : ℝ) • row := by
  rw [message_pairs, message_pairs]
  simp [two_smul]

end Transformer.CapriMilli.V7
