module

public import Mathlib.Analysis.Normed.Module.Basic
public import Mathlib.Analysis.Normed.Group.Real
public import Mathlib.Algebra.Order.Archimedean.Basic
public import Mathlib.Tactic.Abel
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.NormNum

/-!
# Variation of the gradient along unit-step gradient descent

Source: `experiments/capri_nano/convergence.md`, "Can a large gradient persist
without turning?" Apply the result to each raw group. Normalization gives a
bound on the product of the group norm and its gradient norm. There is no
assumption of a bounded trajectory or of monotone loss.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

open Filter
open scoped Topology

variable {Space : Type*} [NormedAddCommGroup Space] [NormedSpace ℝ Space]
variable {weight gradient : ℕ → Space} {bound : ℝ}

/-- Total change of one group's gradient over the next `steps` updates. -/
def gradientVariation (gradient : ℕ → Space) (start steps : ℕ) : ℝ :=
  ∑ offset ∈ Finset.range steps, ‖gradient (start + offset + 1) - gradient (start + offset)‖

/-- Finite variation bound in "Can a large gradient persist without turning?"
of the CAPRI Nano v2 convergence note. If the initial norm exceeds the entire
variation by at least a positive amount, the block length times the square
of that amount is at most twice the product bound. -/
theorem gradientVariationBound
    (update : ∀ epoch, weight (epoch + 1) = weight epoch - gradient epoch)
    (bounded : ∀ epoch, ‖weight epoch‖ * ‖gradient epoch‖ ≤ bound)
    (start steps : ℕ) {amount : ℝ} (positive : 0 < amount)
    (large : amount + gradientVariation gradient start steps ≤ ‖gradient start‖) :
    (steps : ℝ) * amount ^ 2 ≤ 2 * bound := by
  have deviations : ∀ count : ℕ,
      ‖gradient start - gradient (start + count)‖ ≤ gradientVariation gradient start count ∧
      ‖weight (start + count) - weight start + (count : ℝ) • gradient start‖ ≤
        (count : ℝ) * gradientVariation gradient start count := by
    intro count
    induction count with
    | zero => simp [gradientVariation]
    | succ count inductionHypothesis =>
      obtain ⟨difference, displacement⟩ := inductionHypothesis
      have next : gradientVariation gradient start (count + 1) =
          gradientVariation gradient start count +
            ‖gradient (start + count + 1) - gradient (start + count)‖ :=
        Finset.sum_range_succ _ count
      rw [next, Nat.cast_succ, ← Nat.add_assoc start count 1]
      constructor
      · have split : gradient start - gradient (start + count + 1) =
            (gradient start - gradient (start + count)) -
              (gradient (start + count + 1) - gradient (start + count)) := by abel
        rw [split]
        exact le_trans (norm_sub_le _ _) (by linarith only [difference])
      · have split : weight (start + count + 1) - weight start +
              ((count : ℝ) + 1) • gradient start =
            (weight (start + count) - weight start + (count : ℝ) • gradient start) +
              (gradient start - gradient (start + count)) := by
          rw [update, add_smul, one_smul]
          abel
        rw [split]
        apply le_trans (norm_add_le _ _)
        have extra := mul_le_mul_of_nonneg_left
          (norm_nonneg (gradient (start + count + 1) - gradient (start + count)))
          (show (0 : ℝ) ≤ count + 1 by positivity)
        linarith only [displacement, difference, extra]
  obtain ⟨difference, displacement⟩ := deviations steps
  have changeNonnegative : 0 ≤ gradientVariation gradient start steps :=
    Finset.sum_nonneg fun _ _ => norm_nonneg _
  have first : amount ≤ ‖gradient start‖ := by linarith only [large, changeNonnegative]
  have last : amount ≤ ‖gradient (start + steps)‖ := by
    linarith only [large, difference, norm_sub_norm_le (gradient start) (gradient (start + steps))]
  have distance : (steps : ℝ) * amount ≤ ‖weight start‖ + ‖weight (start + steps)‖ := by
    have split : (steps : ℝ) • gradient start =
        (weight (start + steps) - weight start + (steps : ℝ) • gradient start) -
          (weight (start + steps) - weight start) := by abel
    have upper := norm_sub_le
      (weight (start + steps) - weight start + (steps : ℝ) • gradient start)
      (weight (start + steps) - weight start)
    rw [← split, norm_smul, Real.norm_natCast] at upper
    linarith only [upper, displacement, norm_sub_le (weight (start + steps)) (weight start),
      mul_le_mul_of_nonneg_left large (Nat.cast_nonneg steps)]
  linarith only [mul_le_mul_of_nonneg_right distance positive.le,
    mul_le_mul_of_nonneg_left first (norm_nonneg (weight start)),
    mul_le_mul_of_nonneg_left last (norm_nonneg (weight (start + steps))),
    bounded start, bounded (start + steps)]

/-- The stationarity criterion in "Can a large gradient persist without
turning?" of the CAPRI Nano v2 convergence note. For a group with bounded
norm product, the gradient vanishes exactly when successive differences do. -/
theorem stationarityIffGradientChangesVanish
    (update : ∀ epoch, weight (epoch + 1) = weight epoch - gradient epoch)
    (bounded : ∀ epoch, ‖weight epoch‖ * ‖gradient epoch‖ ≤ bound) :
    Tendsto gradient atTop (𝓝 0) ↔
      Tendsto (fun epoch => gradient (epoch + 1) - gradient epoch) atTop (𝓝 0) := by
  constructor
  · intro stationary
    simpa only [sub_self, Function.comp_apply] using
      (stationary.comp (tendsto_add_atTop_nat 1)).sub stationary
  intro vanishing
  have small : ∀ steps, Tendsto (fun start => gradientVariation gradient start steps)
      atTop (𝓝 0) := by
    intro steps
    induction steps with
    | zero => simp [gradientVariation]
    | succ steps inductionHypothesis =>
      have next := inductionHypothesis.add (vanishing.comp (tendsto_add_atTop_nat steps)).norm
      simpa only [gradientVariation, Finset.sum_range_succ, Function.comp_apply,
        norm_zero, add_zero] using next
  apply NormedAddGroup.tendsto_nhds_zero.mpr
  intro tolerance positive
  have half : 0 < tolerance / 2 := by linarith
  obtain ⟨steps, long⟩ := exists_nat_gt (2 * bound / (tolerance / 2) ^ 2)
  have greater := (div_lt_iff₀ (show 0 < (tolerance / 2) ^ 2 by positivity)).mp long
  apply (NormedAddGroup.tendsto_nhds_zero.mp (small steps) _ half).mono
  intro start little
  rw [Real.norm_eq_abs] at little
  by_contra failed
  have large : tolerance / 2 + gradientVariation gradient start steps ≤ ‖gradient start‖ := by
    linarith only [little, le_abs_self (gradientVariation gradient start steps), le_of_not_gt failed]
  exact greater.not_ge (gradientVariationBound update bounded start steps half large)

private def movingWeight (epoch : ℕ) : ℝ := if epoch ≤ 2 then 1 - (epoch : ℝ) else -2

private def movingGradient (epoch : ℕ) : ℝ := if epoch ≤ 2 then 1 else 0

private theorem movingUpdate : ∀ epoch, movingWeight (epoch + 1) =
    movingWeight epoch - movingGradient epoch := by
  intro epoch
  by_cases early : epoch ≤ 1
  · have next : epoch + 1 ≤ 2 := by omega
    have before : epoch ≤ 2 := by omega
    simp [movingWeight, movingGradient, before, next]
  by_cases last : epoch = 2
  · norm_num [movingWeight, movingGradient, last]
  have later : ¬epoch ≤ 2 := by omega
  have after : ¬epoch + 1 ≤ 2 := by omega
  simp [movingWeight, movingGradient, later, after]

private theorem movingBound : ∀ epoch, ‖movingWeight epoch‖ * ‖movingGradient epoch‖ ≤ 1 := by
  intro epoch
  by_cases early : epoch ≤ 2
  · have cases : epoch = 0 ∨ epoch = 1 ∨ epoch = 2 := by omega
    rcases cases with first | middle | last <;>
      norm_num [movingWeight, movingGradient, *, Real.norm_eq_abs]
  simp [movingGradient, early]

/-- Two steps achieve equality in the finite bound. -/
example : (2 : ℝ) * 1 ^ 2 ≤ 2 * 1 := by
  apply gradientVariationBound movingUpdate movingBound 0 2 (by norm_num)
  norm_num [gradientVariation, Finset.sum_range_succ, movingGradient, Real.norm_eq_abs]

example := stationarityIffGradientChangesVanish movingUpdate movingBound

end Transformer.Rotate90.CapriNanoVersionTwo
