module

public import Transformer.CapriMilli.Wide.JointRateBegin
public import Transformer.CapriMilli.Wide.JointRateStartLaw

/-!
# A much wider Capri-Milli at one learning rate: there are good starts

`exists_rateStart_weights`: a network and weights that satisfy `RateStart` and all bounds on the
margin and on the loss that the theorems of this part ask for. So these theorems speak of
something: the examples at the end apply each of them to such weights.

The weights are not written down. They exist because most random starts are good
(`exists_rateStart`): what fails with a probability below `1` holds somewhere (`exists_of_seldom`).
-/

@[expose] public section

open MeasureTheory
open Transformer.Capri (Token rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question answer)
open Transformer.Grokking.Protocol.AdamConvergence (isProbabilityMeasure_initialLaw undecayedStart)
open Transformer.Landscape.Neural (crossEntropy)

namespace Transformer.CapriMilli.Wide

/-- If another class is behind by at most `behind`, the cost is at least `exp (-behind) / 2`. -/
theorem crossEntropy_ge_of_near {category : Type*} [Fintype category] {scores : category → ℝ}
    {target other : category} (different : other ≠ target) {behind : ℝ} (nonneg : 0 ≤ behind)
    (near : scores target - behind ≤ scores other) :
    Real.exp (-behind) / 2 ≤ crossEntropy scores target := by
  classical
  set part := Real.exp (-behind) with part_eq
  have part_pos : 0 < part := Real.exp_pos _
  have part_le : part ≤ 1 := Real.exp_le_one_iff.2 (neg_nonpos.2 nonneg)
  have total : Real.exp (scores target) * (1 + part) ≤ ∑ each, Real.exp (scores each) := by
    refine le_trans ?_ (Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ {target, other})
      fun _ _ _ => (Real.exp_pos _).le)
    rw [Finset.sum_pair different.symm, mul_add, mul_one, part_eq, ← Real.exp_add]
    exact add_le_add_right (Real.exp_le_exp.2 near) _
  have logs := Real.log_le_log (by positivity) total
  rw [Real.log_mul (Real.exp_pos _).ne' (by positivity), Real.log_exp] at logs
  have lower := Real.one_sub_inv_le_log_of_pos (by positivity : 0 < 1 + part)
  have fraction : part / 2 ≤ 1 - (1 + part)⁻¹ := by
    rw [← sub_nonneg]
    have : 1 - (1 + part)⁻¹ - part / 2 = part * (1 - part) / (2 * (1 + part)) := by
      field_simp
      ring
    rw [this]
    have := sub_nonneg.2 part_le
    positivity
  rw [crossEntropy]
  linarith

/-- The mean loss at a start with a small last matrix is not tiny either. -/
theorem meanLoss_start_ge {shape : Shape} (one_pass : shape.passes = 1) {activationBound : ℝ}
    (bound_pos : 0 < activationBound) {size : ℝ} (size_pos : 0 < size)
    {parameters : EuclideanSpace ℝ (Coordinate (divisionShape shape))}
    (even : EvenNetwork size activationBound (WithLp.ofLp parameters))
    (small : 25 * size * (activationBound ^ 2 * ((divisionShape shape).projectedWidth *
      ‖lastDown (WithLp.ofLp parameters)‖ ^ 2)) ≤ 4 * rowEps) :
    Real.exp (-(6 * size + 1)) / 2 ≤ meanLoss activationBound Finset.univ parameters := by
  have each (question : Question) : Real.exp (-(6 * size + 1)) / 2 ≤
      questionLoss activationBound (WithLp.ofLp parameters) question := by
    obtain ⟨other, different⟩ : ∃ other : Token (divisionShape shape).toShape,
        other ≠ residueToken (answer question) :=
      haveI : Nontrivial (Token (divisionShape shape).toShape) :=
        inferInstanceAs (Nontrivial (Fin 97))
      exists_ne _
    refine crossEntropy_ge_of_near different (by positivity) ?_
    linarith [(abs_le.1 (abs_logits_sub_le one_pass bound_pos size_pos even small question other
      (residueToken (answer question)))).1]
  rw [meanLoss_eq, le_div_iff₀ (by exact_mod_cast Finset.card_pos.2 ⟨((0, 1), 0), by simp⟩),
    mul_comm, ← nsmul_eq_mul]
  exact Finset.card_nsmul_le_sum _ _ _ fun question _ => each question

/-- **There are good starts**, for the bound `6` of the activation, with margins on both sides. -/
theorem exists_rateStart_weights : ∃ heads bands : ℕ+, ∃ size > 0, ∃ share > 0, ∃ radius > 0,
    ∃ spread > 0, ∃ start : EuclideanSpace ℝ (Coordinate
      (divisionShape (widened heads bands groupSize))),
      RateStart 6 size share radius spread (WithLp.ofLp start) ∧
      25 * size * (6 ^ 2 * ((groupSize : ℕ) * ‖lastDown (WithLp.ofLp start)‖ ^ 2)) ≤ 4 * rowEps ∧
      903264 * meanLoss (shape := widened heads bands groupSize) 6 Finset.univ start <
        restMargin oneScale size (channelsOf heads bands) ∧
      96 * Real.exp (-restMargin oneScale size (channelsOf heads bands)) <
        meanLoss (shape := widened heads bands groupSize) 6 Finset.univ start := by
  have eps_pos := rowEps_pos
  obtain ⟨marginBound, margins⟩ := exists_channels_margin (level := 1 / 10 ^ 16) (loss := 1)
    (by norm_num) le_rfl one_pos
  obtain ⟨startBound, starts⟩ := exists_rateStart (chance := 1 / 2) (by norm_num)
  set heads : ℕ+ := ⟨marginBound + startBound + 1, Nat.succ_pos _⟩ with heads_eq
  have wide : marginBound + startBound ≤ channelsOf heads 1 := by
    change _ ≤ (marginBound + startBound + 1) * (2 * 1)
    omega
  have channels := channelsOf_pos heads 1
  set size := rowSize (1 / 10 ^ 16) (channelsOf heads 1) with size_eq
  have size_pos : 0 < size := by
    rw [size_eq, rowSize]
    positivity
  set limit : ℝ := 1 / 10 ^ 16 * rowEps * (1 / 2) ^ 2 / 5000 / (channelsOf heads 1 : ℝ) ^ 4
  have limit_pos : 0 < limit := by positivity
  obtain ⟨share, share_pos, radius, radius_pos, downBound, downBound_pos, likely⟩ :=
    starts heads 1 ((Nat.le_add_left _ _).trans wide) (activationBound := 6) (by norm_num)
      (level := 1 / 10 ^ 16) (by norm_num) (by norm_num)
      ⟨1 / 10 ^ 16 * rowEps, by positivity⟩ 1 ⟨limit, limit_pos.le⟩ 1 rfl one_pos limit_pos one_pos
      (le_of_eq (by
        change (channelsOf heads 1 : ℝ) ^ 4 * (1 * limit) = _
        rw [one_mul]
        exact mul_div_cancel₀ _ (by positivity)))
      (4 * rowEps / (25 * size * 6 ^ 2)) (by positivity)
  obtain ⟨total, -, seldom⟩ := likely groupSize le_rfl 0 (by simpa using downBound_pos.le)
  have := isProbabilityMeasure_initialLaw decays (startVariance (heads := heads) (bands := 1)
    (units := groupSize) ⟨1 / 10 ^ 16 * rowEps, by positivity⟩ 1 ⟨limit, limit_pos.le⟩ 1 0)
      (undecayedStart (divisionShape (widened heads 1 groupSize)))
  obtain ⟨start, good, -⟩ := exists_of_seldom seldom (by norm_num)
  have even := (good.near start fun coordinate => by
    rw [sub_self, abs_zero]
    exact radius_pos.le).1
  have small : 25 * size * (6 ^ 2 * ((groupSize : ℕ) * ‖lastDown start‖ ^ 2)) ≤ 4 * rowEps := by
    have := mul_le_mul_of_nonneg_left good.small (by positivity : 0 ≤ 25 * size * 6 ^ 2)
    rwa [mul_div_cancel₀ _ (by positivity), mul_assoc] at this
  have upper := meanLoss_start_le (shape := widened heads 1 groupSize) rfl (by norm_num) size_pos
    (parameters := WithLp.toLp 2 start) even small
  have lower := meanLoss_start_ge (shape := widened heads 1 groupSize) rfl (by norm_num) size_pos
    (parameters := WithLp.toLp 2 start) even small
  have margin := (margins _ ((Nat.le_add_right _ _).trans wide)).1
  rw [startLoss, ← size_eq] at margin
  refine ⟨heads, 1, size, size_pos, share, share_pos, radius, radius_pos, _, by positivity,
    WithLp.toLp 2 start, good, small, by linarith, lt_of_lt_of_le ?_ lower⟩
  set number := restMargin oneScale size (channelsOf heads 1)
  have split : Real.exp (-(6 * size + 1)) =
      Real.exp (-number) * Real.exp (number - (6 * size + 1)) := by
    rw [← Real.exp_add]
    ring_nf
  have far := Real.add_one_le_exp (number - (6 * size + 1))
  have positive := Real.exp_pos (-number)
  rw [split]
  nlinarith

/-! The examples: every theorem about good starts, applied to a good start. -/

example : ∃ heads bands : ℕ+, ∃ size > 0, ∃ start, meanLoss
    (shape := widened heads bands groupSize) 6 Finset.univ start ≤ 6 * size + 6 := by
  obtain ⟨heads, bands, size, size_pos, _, _, radius, radius_pos, _, _, start, good, small, _⟩ :=
    exists_rateStart_weights
  exact ⟨heads, bands, size, size_pos, start, meanLoss_start_le rfl (by norm_num) size_pos
    (good.near start fun _ => by simpa using radius_pos.le).1 small⟩

example : ∃ heads bands : ℕ+, ∃ start, gradient (lastStageLoss
    (shape := widened heads bands groupSize) 6 0 start) (lastDown (WithLp.ofLp start)) ≠ 0 := by
  obtain ⟨heads, bands, size, size_pos, share, share_pos, radius, radius_pos, _, _, start, good, -,
    below, above⟩ := exists_rateStart_weights
  have holds := good.near start fun _ => by simpa using radius_pos.le
  have loss_pos := (mul_pos (by norm_num : (0 : ℝ) < 96) (Real.exp_pos _)).trans above
  have slope := norm_gradient_lastStageLoss_ge (shape := widened heads bands groupSize) rfl
    (by norm_num) le_rfl size_pos holds.1 (Real.sqrt_pos.2 (by positivity)) holds.2 loss_pos le_rfl
    above below
  refine ⟨heads, bands, start, fun rests => ?_⟩
  rw [rests, norm_zero, zero_mul, add_zero] at slope
  have pull := pullOf_pos (writeScale_pos (divisionShape (widened heads bands groupSize))) size_pos
    loss_pos
  have eps_pos := rowEps_pos
  exact slope.not_gt (by positivity)

example : ∃ heads bands : ℕ+, ∃ start, 0 < pacedSquares (fun _ => 1) (gradient (jointLoss
    (shape := widened heads bands groupSize) 6 0) start) := by
  obtain ⟨heads, bands, size, size_pos, share, share_pos, radius, radius_pos, spread, spread_pos,
    start, good, -, below, above⟩ := exists_rateStart_weights
  have loss_pos := (mul_pos (by norm_num : (0 : ℝ) < 96) (Real.exp_pos _)).trans above
  have pull := pullOf_pos oneScale_pos size_pos loss_pos
  have channels := channelsOf_pos heads bands
  have eps_pos := rowEps_pos
  have slope := slope_of_near (pace := fun _ => 1) (decay := 0) (time := 0) (by norm_num) size_pos
    share_pos loss_pos.le spread_pos.le loss_pos le_rfl le_rfl above below good
    (by simpa using radius_pos.le) (by simp) le_rfl le_rfl (by
      simp only [mul_zero, zero_mul]
      positivity) (fun _ => rfl) fun _ => zero_le_one
  refine ⟨heads, bands, start, pos_of_mul_pos_left (lt_of_lt_of_le ?_ slope) (by norm_num)⟩
  rw [mul_zero, add_zero, slopeOffset, slopeSpeed]
  positivity

end Transformer.CapriMilli.Wide
