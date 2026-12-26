module

public import Transformer.CapriMilli.Wide.JointUneven
public import Transformer.Grokking.Protocol.AdamConvergence.RegionDefs

/-!
# On an uneven set of seen triples the zero weights are no minimum of the energy

Source: `experiments/capri_milli_mixed/src/model.rs` and `engine.rs`, the network and the AdamW of
the ten seeds of `experiments/capri_milli_convergence/task.md`; `review/flat_spectrum.md`, WD13 and
WD17, for the energy; real arithmetic. The theorems are not in the source.

The energy that AdamW with decay lowers is the mean loss and `ε` times the penalties of the decayed
numbers. With one row of the table raised to a small `height` the loss falls by a constant times
`height ^ 2 / rowEps`, where `rowEps = 10⁻⁵` is that of the norm of the rows, and the penalty costs
a constant times `ε · decay · height ^ 2` (`sum_penalty_raisedRow_le`). So where the seen triples
are uneven at some `c` and `ε · decay ≤ 10⁻⁴`, there are weights as near to the zero weights as one
likes with less energy than they have (`energy_raisedRow_lt`). `JointUnevenRun` has the consequence
for training.
-/

@[expose] public section

open Filter Topology
open Transformer.Capri (Token rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer)
open Transformer.Grokking.FlatSpectrum.Training (adamPenalty adamPenalty_le)
open Transformer.Grokking.Protocol.AdamConvergence
open Transformer.Landscape.Neural (meanCrossEntropy silu)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape}

/-- The penalty with one raised row. -/
theorem sum_penalty_raisedRow_le (row : Token shape.toShape) {decay height : ℝ}
    (decay_pos : 0 < decay) (height_pos : 0 < height) (small : decay * height ≤ 1 / 4) :
    ∑ coordinate, (if decays coordinate then
      adamPenalty decay (raisedRow shape row height coordinate) else 0) ≤
        shape.width * (decay * height ^ 2) := by
  have one : adamPenalty decay height ≤ decay * height ^ 2 := by
    have size : |height| = height := abs_of_pos height_pos
    refine (adamPenalty_le decay_pos (by rw [size]; linarith)).trans ?_
    rw [size, ← le_sub_iff_add_le', div_le_iff₀ (by linarith)]
    have square := mul_pos decay_pos (pow_pos height_pos 2)
    nlinarith
  have support : ∑ coordinate, (if decays coordinate then
      adamPenalty decay (raisedRow shape row height coordinate) else 0) =
        ∑ coordinate ∈ Finset.univ.image (Coordinate.table row), if decays coordinate then
          adamPenalty decay (raisedRow shape row height coordinate) else 0 := by
    refine (Finset.sum_subset (Finset.subset_univ _) fun coordinate _ outside => ?_).symm
    split_ifs with decayed
    · have zero : raisedRow shape row height coordinate = 0 := by
        cases coordinate with
        | table token channel =>
          exact ite_eq_right fun same => outside (Finset.mem_image.2
            ⟨channel, Finset.mem_univ _, by rw [same]⟩)
        | gain => exact absurd decayed Bool.false_ne_true
        | _ => rfl
      simp [zero, adamPenalty]
    · rfl
  rw [support]
  refine (Finset.sum_le_card_nsmul _ _ (decay * height ^ 2) fun coordinate member => ?_).trans ?_
  · obtain ⟨channel, -, rfl⟩ := Finset.mem_image.1 member
    simpa [raisedRow, decays] using one
  · rw [nsmul_eq_mul, ← card_channel shape]
    exact mul_le_mul_of_nonneg_right (by exact_mod_cast Finset.card_image_le) (by positivity)

/-- **Near the zero weights there is less energy**, when the seen triples are uneven at some
summand: with one low raised row the energy is below `log 97`, that of the zero weights. This holds
for every activation and every shape, if `ε · decay ≤ 10⁻⁴`; the ten seeds have `10⁻¹⁰`. -/
theorem energy_raisedRow_lt (activation : ℝ → ℝ) {seen : Finset Question} {summand : ZMod 97}
    (uneven : UnevenAt seen summand) {eps decay : ℝ} (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (small : eps * decay ≤ 1 / 10 ^ 4) :
    ∀ᶠ height in 𝓝[>] (0 : ℝ), energy (meanLossWith activation seen) decays eps decay
      (WithLp.toLp 2 (raisedRow (divisionShape shape) (residueToken summand) height)) <
        Real.log 97 := by
  have continuous : ContinuousAt (raisedSize shape) 0 := by
    have : (rowEps + (0 : ℝ) ^ 2) ≠ 0 := by norm_num [rowEps]
    unfold raisedSize
    fun_prop (disch := assumption)
  have size_zero : raisedSize shape 0 = 0 := by simp [raisedSize]
  have count_pos : (0 : ℝ) < seenAt seen summand + 1 := by positivity
  have size_small : ∀ᶠ height in 𝓝[>] (0 : ℝ), raisedSize shape height <
      1 / (2 * ((seenAt seen summand : ℝ) + 1)) := (Tendsto.eventually_lt_const
    (by rw [size_zero]; positivity) continuous).filter_mono nhdsWithin_le_nhds
  have height_small : ∀ᶠ height in 𝓝[>] (0 : ℝ), height < min (1 / 1000) (1 / (4 * decay)) :=
    (Tendsto.eventually_lt_const (by positivity) tendsto_id).filter_mono nhdsWithin_le_nhds
  filter_upwards [size_small, height_small, self_mem_nhdsWithin] with height size_lt height_lt
    (height_pos : 0 < height)
  obtain ⟨height_le, decay_le⟩ := lt_min_iff.1 height_lt
  rw [lt_div_iff₀ (by positivity)] at decay_le size_lt
  have width_pos : (0 : ℝ) < shape.width := by
    exact_mod_cast Nat.mul_pos shape.heads.pos (Nat.mul_pos two_pos shape.bands.pos)
  set size := raisedSize shape height with size_eq
  have eps_row : (rowEps : ℝ) = 1 / 10 ^ 5 := by norm_num [rowEps]
  have size_ge : shape.width * height ^ 2 ≤ 2 / 10 ^ 5 * size := by
    rw [size_eq, raisedSize, eps_row, mul_left_comm]
    refine mul_le_mul_of_nonneg_left ?_ width_pos.le
    have square : height ^ 2 ≤ 1 / 10 ^ 5 := by nlinarith
    rw [mul_div_assoc', le_div_iff₀ (by positivity)]
    nlinarith [sq_nonneg height]
  have size_pos : 0 < size := by
    have := mul_pos width_pos (pow_pos height_pos 2)
    linarith
  have size_le : size ≤ 1 := by nlinarith [Nat.cast_nonneg (α := ℝ) (seenAt seen summand)]
  have total := sum_crossEntropy_raisedRow_le activation seen summand size_le
  have penalty := sum_penalty_raisedRow_le (shape := divisionShape shape) (residueToken summand)
    decay_pos height_pos (by linarith)
  have more : (seenAt seen summand : ℝ) + 1 ≤ 97 * rightAt seen summand := by exact_mod_cast uneven
  have nonempty : 0 < seen.card := by
    refine Nat.pos_of_ne_zero fun none => ?_
    rw [Finset.card_eq_zero] at none
    simp [UnevenAt, seenAt, rightAt, none] at uneven
  have card_pos : (0 : ℝ) < seen.card := by exact_mod_cast nonempty
  have card_le : (seen.card : ℝ) ≤ 903264 := by
    exact_mod_cast Grokking.FlatSpectrum.DivisionSum.card_question ▸ Finset.card_le_univ seen
  have loss_le : meanLossWith activation seen (WithLp.toLp 2
      (raisedRow (divisionShape shape) (residueToken summand) height)) ≤
        Real.log 97 - size / (194 * seen.card) := by
    rw [meanLossWith, meanCrossEntropy, div_le_iff₀ card_pos, sub_mul, div_mul_eq_mul_div,
      mul_div_mul_right _ _ card_pos.ne']
    refine total.trans ?_
    nlinarith
  have price : eps * ∑ coordinate, (if decays coordinate then adamPenalty decay
      (raisedRow (divisionShape shape) (residueToken summand) height coordinate) else 0) ≤
        2 / 10 ^ 9 * size := by
    refine (mul_le_mul_of_nonneg_left penalty eps_pos.le).trans ?_
    calc eps * (shape.width * (decay * height ^ 2))
        = eps * decay * (shape.width * height ^ 2) := by ring
      _ ≤ 1 / 10 ^ 4 * (2 / 10 ^ 5 * size) := by gcongr
      _ = 2 / 10 ^ 9 * size := by ring
  have gain : 2 / 10 ^ 9 * size < size / (194 * seen.card) := by
    rw [lt_div_iff₀ (by positivity)]
    nlinarith
  exact lt_of_le_of_lt (add_le_add loss_le price) (by linarith)

/-! The witnesses, at the trained shape and the constants of the seeds: one seen triple,
`(0, 1, 5)`, which has its `c` for an answer. -/


attribute [local instance] Grokking.FlatSpectrum.DivisionSum.fact97 in
theorem unevenAt_singleton : UnevenAt {((0, 1), 5)} 5 := by
  classical
  rw [UnevenAt, seenAt, rightAt, Finset.filter_singleton, Finset.filter_singleton,
    ite_eq_left rfl, ite_eq_left (by simp [answer])]
  simp

example := energy_raisedRow_lt (shape := trainedShape) silu unevenAt_singleton
  (eps := 1 / 10 ^ 8) (decay := 1 / 100) (by norm_num) (by norm_num) (by norm_num)

example := sum_penalty_raisedRow_le (shape := trainedShape) 0 (decay := 1 / 100) (height := 1)
  (by norm_num) one_pos (by norm_num)

end Transformer.CapriMilli.Wide
