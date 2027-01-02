module

public import Mathlib.Analysis.InnerProductSpace.Basic
public import Transformer.Rotate90.CapriNanoVersionTwo.VariableBlocks

/-!
# When does an additive profile force a solution by a deadline?

Source: `experiments/capri_nano/convergence.md`, "Can the required gradient
shrink with the loss?" The common profile and the remainder give two vectors
in parameter space. An angle bound between them controls cancellation. This
allows a reciprocal loss estimate at a sequence of block boundaries.

The hypotheses concern the actual trajectory. In particular, uniform angle,
descent and generalization bounds do not follow from the identities alone.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

open Filter
open scoped Topology

variable {Space : Type*} [NormedAddCommGroup Space] [InnerProductSpace ℝ Space]

/-- The angle estimate in "Can the required gradient shrink with the loss?"
of the CAPRI Nano v2 convergence note. It holds for any two parameter vectors
whose sum is the gradient, including the two additive profile decompositions. -/
theorem profileSeparation {signal remainder : Space} {correlation : ℝ}
    (angle : -(correlation * ‖signal‖ * ‖remainder‖) ≤ inner ℝ signal remainder) :
    (1 - correlation ^ 2) * ‖signal‖ ^ 2 ≤ ‖signal + remainder‖ ^ 2 := by
  rw [norm_add_sq_real]
  linarith only [angle, sq_nonneg (‖remainder‖ - correlation * ‖signal‖)]

example : (1 - (1 / 2 : ℝ) ^ 2) * ‖(2 : ℝ)‖ ^ 2 ≤ ‖(2 : ℝ) + 1‖ ^ 2 :=
  profileSeparation (by norm_num [Real.norm_eq_abs, Real.inner_apply])

/-- One block of the reciprocal estimate in the CAPRI Nano v2 convergence
note. The coefficient pays for the gradient at the start of the block. -/
theorem reciprocalProfileGain {start finish coefficient correlation gain : ℝ}
    {signal remainder : Space}
    (startPositive : 0 < start) (finishPositive : 0 < finish)
    (nonnegative : 0 ≤ coefficient) (gainNonnegative : 0 ≤ gain)
    (progress : coefficient * ‖signal + remainder‖ ^ 2 ≤ start - finish)
    (angle : -(correlation * ‖signal‖ * ‖remainder‖) ≤ inner ℝ signal remainder)
    (size : gain * start ^ 2 ≤ coefficient * ((1 - correlation ^ 2) * ‖signal‖ ^ 2)) :
    gain ≤ 1 / finish - 1 / start := by
  have paid : gain * start ^ 2 ≤ start - finish :=
    le_trans size (le_trans (mul_le_mul_of_nonneg_left (profileSeparation angle) nonnegative) progress)
  have decreases : finish ≤ start := by
    linarith only [paid, mul_nonneg gainNonnegative (sq_nonneg start)]
  rw [div_sub_div _ _ finishPositive.ne' startPositive.ne']
  apply (le_div_iff₀ (mul_pos finishPositive startPositive)).mpr
  linarith only [paid, mul_le_mul_of_nonneg_left
    (mul_le_mul_of_nonneg_right decreases startPositive.le) gainNonnegative]

example : (1 / 4 : ℝ) ≤ 1 / 1 - 1 / 2 := by
  apply reciprocalProfileGain (signal := (1 : ℝ)) (remainder := 0)
    (coefficient := 1) (correlation := 0) <;> norm_num [Real.norm_eq_abs, Real.inner_apply]

/-- Joint criterion from "Can the required gradient shrink with the loss?"
of the CAPRI Nano v2 convergence note. Each test specifies a row and a rival.
The profile estimate is needed only on a failed boundary. The final transfer
inequality concerns all rows, including those held out of the gradient.
The stationarity conclusion uses the infinite continuation of the blocks. -/
theorem profileBlockSolution {Test : Type*} {gradient : ℕ → Space} {loss : ℕ → ℝ}
    {time : ℕ → ℕ} {coefficient gain : ℕ → ℝ} {minimum ceiling : ℝ}
    {correct rival : ℕ → Test → ℝ} {blocks deadline : ℕ}
    (initial : time 0 = 0) (increasing : StrictMono time) (within : time blocks ≤ deadline)
    (positive : ∀ index, 0 < loss (time index))
    (minimumPositive : 0 < minimum) (uniform : ∀ index, minimum ≤ coefficient index)
    (progress : ∀ index, coefficient index *
      ∑ epoch ∈ Finset.Ico (time index) (time (index + 1)), ‖gradient epoch‖ ^ 2 ≤
        loss (time index) - loss (time (index + 1)))
    (profile : ∀ index, index < blocks →
      (∃ test, correct (time index) test ≤ rival (time index) test) →
      ∃ (signal remainder : Space) (correlation : ℝ), gradient (time index) = signal + remainder ∧
        -(correlation * ‖signal‖ * ‖remainder‖) ≤ inner ℝ signal remainder ∧
        0 ≤ gain index ∧ gain index * loss (time index) ^ 2 ≤
          coefficient index * ((1 - correlation ^ 2) * ‖signal‖ ^ 2))
    (transfer : ∀ test, 1 - correct (time blocks) test + rival (time blocks) test ≤
      ceiling * loss (time blocks))
    (enough : ceiling < 1 / loss 0 + ∑ index ∈ Finset.range blocks, gain index) :
    (∃ epoch, epoch ≤ deadline ∧ ∀ test, rival epoch test < correct epoch test) ∧
      Summable (fun epoch => ‖gradient epoch‖ ^ 2) ∧ Tendsto gradient atTop (𝓝 0) := by
  have advances : ∀ index, time index < time (index + 1) :=
    fun index => increasing (Nat.lt_succ_self index)
  have boundaries : ∀ start, (∃ index, time index = start) →
      ∃ finish, start < finish ∧ (∃ index, time index = finish) ∧
        minimum * ∑ epoch ∈ Finset.Ico start finish, ‖gradient epoch‖ ^ 2 ≤
          loss start - loss finish := by
    rintro start ⟨index, rfl⟩
    refine ⟨time (index + 1), advances index, ⟨index + 1, rfl⟩, ?_⟩
    exact le_trans (mul_le_mul_of_nonneg_right (uniform index)
      (Finset.sum_nonneg fun epoch _ => sq_nonneg ‖gradient epoch‖)) (progress index)
  have lower : ∀ epoch, (∃ index, time index = epoch) → 0 ≤ loss epoch := by
    rintro epoch ⟨index, rfl⟩
    exact (positive index).le
  obtain ⟨_, summable, stationary⟩ := variableBlockStationarity
    minimumPositive ⟨0, initial⟩ lower boundaries
  refine ⟨?_, summable, stationary⟩
  by_contra unsolved
  have failure : ∀ index, index ≤ blocks →
      ∃ test, correct (time index) test ≤ rival (time index) test := by
    intro index before
    by_contra missing
    refine unsolved ⟨time index, le_trans (increasing.monotone before) within, ?_⟩
    exact fun test => lt_of_not_ge fun lost => missing ⟨test, lost⟩
  have cumulative : ∀ count, count ≤ blocks →
      1 / loss 0 + ∑ index ∈ Finset.range count, gain index ≤ 1 / loss (time count) := by
    intro count
    induction count with
    | zero => simp [initial]
    | succ index inductionHypothesis =>
      intro before
      have earlier : index < blocks := by omega
      obtain ⟨signal, remainder, correlation, split, angle, nonnegative, size⟩ :=
        profile index earlier (failure index earlier.le)
      have allowed := le_trans minimumPositive.le (uniform index)
      have first : ‖gradient (time index)‖ ^ 2 ≤
          ∑ epoch ∈ Finset.Ico (time index) (time (index + 1)), ‖gradient epoch‖ ^ 2 :=
        Finset.single_le_sum (fun epoch _ => sq_nonneg ‖gradient epoch‖)
          (Finset.mem_Ico.mpr ⟨le_refl _, advances index⟩)
      have paid := le_trans (mul_le_mul_of_nonneg_left first allowed) (progress index)
      rw [split] at paid
      have increase := reciprocalProfileGain (positive index) (positive (index + 1))
        allowed nonnegative paid angle size
      rw [Finset.sum_range_succ]
      linarith only [increase, inductionHypothesis earlier.le]
  obtain ⟨test, lost⟩ := failure blocks (le_refl _)
  have limited : 1 / loss (time blocks) ≤ ceiling :=
    (div_le_iff₀ (positive blocks)).mpr (by linarith only [transfer test, lost])
  linarith only [enough, limited, cumulative blocks (le_refl _)]

private def fallingLoss (epoch : ℕ) : ℝ := if epoch = 0 then 2 else 1
private def fallingGradient (epoch : ℕ) : ℝ := if epoch = 0 then 1 else 0
private noncomputable def answerProbability (epoch : ℕ) (offset : ℕ) : ℝ :=
  if epoch = 0 ∧ offset = 0 then 1 / 4 else 9 / 10

/-- One failed boundary with two positive gradient contributions. -/
example : (∃ epoch, epoch ≤ 1 ∧ ∀ offset, 1 - answerProbability epoch offset <
      answerProbability epoch offset) ∧ Summable (fun epoch => ‖fallingGradient epoch‖ ^ 2) ∧
      Tendsto fallingGradient atTop (𝓝 0) := by
  apply profileBlockSolution (rival := fun epoch offset => 1 - answerProbability epoch offset)
    (time := id) (blocks := 1) (loss := fallingLoss) (minimum := 1)
    (coefficient := fun _ => 1) (gain := fun _ => 1 / 8) (ceiling := 3 / 5)
    (by rfl) strictMono_id (by decide)
  · intro index
    simp only [fallingLoss, id]
    split <;> norm_num
  · norm_num
  · intro index
    norm_num
  · intro index
    by_cases first : index = 0
    · norm_num [first, Nat.Ico_succ_singleton, fallingGradient, fallingLoss, Real.norm_eq_abs]
    have other : ¬0 = index := by omega
    simp [Nat.Ico_succ_singleton, fallingGradient, fallingLoss, first, other]
  · intro index before
    have first : index = 0 := by omega
    refine fun _ => ⟨3 / 4, 1 / 4, 0, ?_⟩
    norm_num [first, fallingGradient, fallingLoss, Real.norm_eq_abs, Real.inner_apply]
  · intro test
    norm_num [fallingLoss, answerProbability]
  · norm_num [fallingLoss]

end Transformer.Rotate90.CapriNanoVersionTwo
