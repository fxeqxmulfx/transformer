module

public import Transformer.CapriMilli.Wide.JointRateStart

/-!
# A much wider Capri-Milli at one learning rate: the numbers of channels

`exists_channels_margin`: if the table starts at a level of at most `10⁻¹⁶` (the variance of its
numbers is `level · eps`), then with enough channels

* the loss of all `903264` questions together at the start is below the margin that a question at
  rest on the wrong side would have, so no question can get there;
* the margin on the right side leaves a loss below any given number.

Both margins grow like `√level` times the number of channels, and the loss at the start like
`903264 level` times this number: this is why the level has to be small. The bounds are generous and
far from the recorded network: the first condition alone asks for more than `10¹⁶` channels.
-/

@[expose] public section

namespace Transformer.CapriMilli.Wide

/-- The least squared length of the normalized rows of a table of this level. -/
noncomputable def rowSize (level channels : ℝ) : ℝ := 4 / 5 * level * channels

/-- The bound of the mean loss at the start, plus `1`. -/
noncomputable def startLoss (level channels : ℝ) : ℝ := 6 * rowSize level channels + 7

theorem oneScale_ge : 7 / 10 ≤ oneScale := by
  rw [oneScale, le_div_iff₀ (by positivity)]
  have : √(2 * ((1 : ℕ) : ℝ) * ((1 : ℕ) : ℝ)) ≤ 10 / 7 := Real.sqrt_le_iff.2 (by norm_num)
  linarith

/-- The margin exceeds the loss at the start by a part of the channels. -/
theorem margin_ge {level channels : ℝ} (level_pos : 0 < level) (level_le : level ≤ 1 / 10 ^ 16)
    (channels_nonneg : 0 ≤ channels) :
    903264 * startLoss level channels + √level * channels / 100 - 7 * 903264 ≤
      restMargin oneScale (rowSize level channels) channels := by
  have root_nonneg : 0 ≤ √level := Real.sqrt_nonneg _
  have square : √level ^ 2 = level := Real.sq_sqrt level_pos.le
  have root_le : √level ≤ 1 / 10 ^ 8 :=
    Real.sqrt_le_iff.2 ⟨by norm_num, level_le.trans (by norm_num)⟩
  have product : 8 / 9 * √level * channels ≤ √(rowSize level channels) * √channels := by
    rw [rowSize, Real.sqrt_mul (by positivity), mul_assoc √(4 / 5 * level),
      Real.mul_self_sqrt channels_nonneg]
    refine mul_le_mul_of_nonneg_right (Real.le_sqrt_of_sq_le ?_) channels_nonneg
    rw [mul_pow, square]
    linarith
  have large : 0 ≤ √level * channels := by positivity
  have first : 7 / 10 * (8 / 9 * √level * channels / 10) ≤
      oneScale * (√(rowSize level channels) * √channels / 10) :=
    mul_le_mul oneScale_ge (by linarith) (by positivity) oneScale_pos.le
  have second : level * channels ≤ 1 / 10 ^ 8 * (√level * channels) := by
    have same : level * channels = √level * (√level * channels) := by
      rw [← mul_assoc, Real.mul_self_sqrt level_pos.le]
    rw [same]
    exact mul_le_mul_of_nonneg_right root_le large
  rw [restMargin, startLoss]
  unfold rowSize at first ⊢
  linarith

/-- **With enough channels both margins are large.** -/
theorem exists_channels_margin {level : ℝ} (level_pos : 0 < level) (level_le : level ≤ 1 / 10 ^ 16)
    {loss : ℝ} (loss_pos : 0 < loss) :
    ∃ channelBound : ℕ, ∀ channels : ℕ, channelBound ≤ channels →
      903264 * startLoss level channels < restMargin oneScale (rowSize level channels) channels ∧
        96 * Real.exp (-restMargin oneScale (rowSize level channels) channels) < loss := by
  have root_pos : 0 < √level := Real.sqrt_pos.2 level_pos
  obtain ⟨channelBound, enough⟩ :=
    exists_nat_ge (100 / √level * (7 * 903264 + 96 / loss))
  refine ⟨channelBound, fun channels wide => ?_⟩
  have many : 7 * 903264 + 96 / loss ≤ √level * channels / 100 := by
    have := mul_le_mul_of_nonneg_left (enough.trans (by exact_mod_cast wide :
      (channelBound : ℝ) ≤ channels)) root_pos.le
    have same : √level * (100 / √level * (7 * 903264 + 96 / loss)) =
        100 * (7 * 903264 + 96 / loss) := by field_simp
    linarith
  have margin := margin_ge level_pos level_le (Nat.cast_nonneg channels)
  have part_pos : 0 < 96 / loss := by positivity
  refine ⟨by linarith, ?_⟩
  have start_nonneg : 7 ≤ startLoss level channels := by
    have : 0 ≤ rowSize level channels := by
      unfold rowSize
      positivity
    unfold startLoss
    linarith
  have far : 96 / loss ≤ restMargin oneScale (rowSize level channels) channels := by linarith
  set number := restMargin oneScale (rowSize level channels) channels
  rw [Real.exp_neg, mul_inv_lt_iff₀ (Real.exp_pos _)]
  rw [div_le_iff₀ loss_pos] at far
  have := mul_le_mul_of_nonneg_left (Real.add_one_le_exp number) loss_pos.le
  linarith

/-! The witness: the level `10⁻¹⁶` and the loss `1`. -/

example := margin_ge (level := 1 / 10 ^ 16) (channels := 3) (by norm_num) le_rfl (by norm_num)

example := exists_channels_margin (level := 1 / 10 ^ 16) (loss := 1) (by norm_num) le_rfl one_pos

end Transformer.CapriMilli.Wide
