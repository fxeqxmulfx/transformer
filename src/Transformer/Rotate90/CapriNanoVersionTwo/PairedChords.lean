module

public import Mathlib.Analysis.InnerProductSpace.Basic
public import Transformer.Rotate90.CapriNanoVersionTwo.VariableBlocks

/-!
# Combining two-step and three-step GD chords

Source `experiments/capri_nano/paired_chords.md`, equations (1)–(5).
Two consecutive unit steps have displacement minus the sum of the
two gradients. Both chords used below end at the same state.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

open Filter
open scoped Topology

variable {Space : Type*} [NormedAddCommGroup Space]

/-- Paired chords note, (1). The next two losses enter symmetrically.
The squared gradient is taken at the middle of the three states. -/
noncomputable def threeStepEnergy (loss : ℕ → ℝ) (gradient : ℕ → Space) (epoch : ℕ) : ℝ :=
  loss epoch + 4 * (loss (epoch + 1) + loss (epoch + 2)) -
    3 / 2 * ‖gradient (epoch + 1)‖ ^ 2

section Geometry

variable [InnerProductSpace ℝ Space]

/-- Paired chords note, (2). The signed difference from the quadratic
model for movement by minus the displacement, with a specified curvature. -/
noncomputable def chordSurplus (before after curvature : ℝ)
    (gradient displacement : Space) : ℝ :=
  before - after - inner ℝ gradient displacement + curvature / 2 * ‖displacement‖ ^ 2

/-- Paired chords note, (3). The last square is the exact slack after
paying one quarter of the initial squared gradient norm. -/
theorem pairedChordIdentity (loss : ℕ → ℝ) (gradient : ℕ → Space) (epoch : ℕ) :
    let first := gradient epoch
    let second := gradient (epoch + 1)
    let pair := second + gradient (epoch + 2)
    threeStepEnergy loss gradient epoch - threeStepEnergy loss gradient (epoch + 1) =
      1 / 4 * ‖first‖ ^ 2 + 1 / 8 * ‖first - pair‖ ^ 2 +
      3 * chordSurplus (loss (epoch + 1)) (loss (epoch + 3)) (1 / 2) second pair +
      chordSurplus (loss epoch) (loss (epoch + 3)) (5 / 4) first (first + pair) := by
  simp only [threeStepEnergy, chordSurplus, norm_add_sq_real, norm_sub_sq_real,
    inner_add_right, real_inner_self_eq_norm_sq]
  ring

/-- Paired chords note, (4)–(5). A cumulative lower bound on the
combined signed surplus allows steep individual steps and even intervals
on which the energy increases. -/
theorem pairedChordStationarity {loss : ℕ → ℝ} {gradient : ℕ → Space}
    {minimumLoss maximumSquare budget : ℝ}
    (bounded : ∀ epoch, minimumLoss ≤ loss epoch)
    (controlled : ∀ epoch, ‖gradient epoch‖ ^ 2 ≤ maximumSquare)
    (cumulative : ∀ count, -budget ≤ ∑ epoch ∈ Finset.range count,
      let first := gradient epoch
      let second := gradient (epoch + 1)
      let pair := second + gradient (epoch + 2)
      3 * chordSurplus (loss (epoch + 1)) (loss (epoch + 3)) (1 / 2) second pair +
        chordSurplus (loss epoch) (loss (epoch + 3)) (5 / 4) first (first + pair)) :
    Summable (fun epoch => ‖gradient epoch‖ ^ 2) ∧ Tendsto gradient atTop (𝓝 0) := by
  let surplus := fun epoch =>
    let first := gradient epoch
    let second := gradient (epoch + 1)
    let pair := second + gradient (epoch + 2)
    3 * chordSurplus (loss (epoch + 1)) (loss (epoch + 3)) (1 / 2) second pair +
      chordSurplus (loss epoch) (loss (epoch + 3)) (5 / 4) first (first + pair)
  let adjusted := fun count => threeStepEnergy loss gradient count +
    ∑ epoch ∈ Finset.range count, surplus epoch
  have below (epoch : ℕ) : 9 * minimumLoss - 3 / 2 * maximumSquare - budget ≤ adjusted epoch := by
    have accumulated : -budget ≤ ∑ position ∈ Finset.range epoch, surplus position := cumulative epoch
    dsimp only [adjusted, threeStepEnergy]
    linarith only [bounded epoch, bounded (epoch + 1), bounded (epoch + 2), controlled (epoch + 1),
      accumulated]
  have decrease (epoch : ℕ) :
      1 / 4 * ‖gradient epoch‖ ^ 2 ≤ adjusted epoch - adjusted (epoch + 1) := by
    dsimp only [adjusted]
    rw [Finset.sum_range_succ]
    have identity := pairedChordIdentity loss gradient epoch
    dsimp only [surplus]
    dsimp only at identity
    have slack := sq_nonneg ‖gradient epoch - (gradient (epoch + 1) + gradient (epoch + 2))‖
    linarith only [identity, slack]
  refine (variableBlockStationarity (gradient := gradient) (energy := adjusted)
    (coefficient := 1 / 4) (boundary := fun epoch => 0 ≤ epoch)
    (by norm_num) (by omega) (fun epoch _ => below epoch) ?_).2
  intro epoch _
  refine ⟨epoch + 1, by omega, by omega, ?_⟩
  rw [Nat.Ico_succ_singleton, Finset.sum_singleton]
  exact decrease epoch

end Geometry

/-- Paired chords note, (5). A direct check requiring only the losses
and gradient norms. This version allows part of the slack to cover a
negative surplus on the same step. -/
theorem threeStepEnergyStationarity {loss : ℕ → ℝ} {gradient : ℕ → Space}
    {minimumLoss maximumSquare : ℝ}
    (bounded : ∀ epoch, minimumLoss ≤ loss epoch)
    (controlled : ∀ epoch, ‖gradient epoch‖ ^ 2 ≤ maximumSquare)
    (progress : ∀ epoch, 1 / 4 * ‖gradient epoch‖ ^ 2 ≤
      threeStepEnergy loss gradient epoch - threeStepEnergy loss gradient (epoch + 1)) :
    Summable (fun epoch => ‖gradient epoch‖ ^ 2) ∧ Tendsto gradient atTop (𝓝 0) := by
  refine (variableBlockStationarity (gradient := gradient) (energy := threeStepEnergy loss gradient)
    (coefficient := 1 / 4) (boundary := fun epoch => 0 ≤ epoch)
    (lowerBound := 9 * minimumLoss - 3 / 2 * maximumSquare)
    (by norm_num) (by omega) ?_ ?_).2
  · intro epoch _
    unfold threeStepEnergy
    linarith only [bounded epoch, bounded (epoch + 1), bounded (epoch + 2), controlled (epoch + 1)]
  · intro epoch _
    refine ⟨epoch + 1, by omega, by omega, ?_⟩
    rw [Nat.Ico_succ_singleton, Finset.sum_singleton]
    exact progress epoch

-- A scalar unit GD trajectory with losses 1, 4, 0, 0, ... .
private def risingLoss (epoch : ℕ) : ℝ :=
  if epoch = 0 then 1 else if epoch = 1 then 4 else 0

private noncomputable def risingGradient (epoch : ℕ) : ℝ :=
  if epoch = 0 then 1 else if epoch = 1 then -1 / 2 else 0

example : Summable (fun epoch => ‖risingGradient epoch‖ ^ 2) ∧
    Tendsto risingGradient atTop (𝓝 0) := by
  apply pairedChordStationarity (loss := risingLoss)
    (minimumLoss := 0) (maximumSquare := 1) (budget := 0)
  · intro epoch
    unfold risingLoss
    split_ifs <;> norm_num
  · intro epoch
    unfold risingGradient
    split_ifs <;> norm_num [Real.norm_eq_abs]
  · intro count
    rw [neg_zero]
    apply Finset.sum_nonneg
    intro epoch _
    rcases epoch with _ | ⟨_ | epoch⟩
    all_goals norm_num [risingLoss, risingGradient, chordSurplus, Real.inner_apply, Real.norm_eq_abs]

example : Summable (fun epoch => ‖risingGradient epoch‖ ^ 2) ∧
    Tendsto risingGradient atTop (𝓝 0) := by
  apply threeStepEnergyStationarity (loss := risingLoss)
    (minimumLoss := 0) (maximumSquare := 1)
  · intro epoch
    unfold risingLoss
    split_ifs <;> norm_num
  · intro epoch
    unfold risingGradient
    split_ifs <;> norm_num [Real.norm_eq_abs]
  · intro epoch
    rcases epoch with _ | ⟨_ | epoch⟩
    all_goals norm_num [risingLoss, risingGradient, threeStepEnergy, Real.norm_eq_abs]

end Transformer.Rotate90.CapriNanoVersionTwo
