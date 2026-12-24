module

public import Transformer.CapriMilli.V3.ExistsReadings

/-!
# Weights that answer: the attention of the later blocks

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, on the checkpoint of
`ExistsWeights.lean`. In blocks `1` and `2` the attention reads the letter that stands in the third
row and writes a negative multiple of it, before RMSNorm (`attentionWrite_letters`). Two heads carry
each index of a letter, and their mixture leaves out the rows of the first two positions exactly.
The attention of the blocks after that writes nothing (`attentionWrite_eq_zero`), and no write
touches the channel of the constant (`attentionWrite_constant`, `feedForwardWrite_constant`).
-/

@[expose] public section

namespace Transformer.CapriMilli.V3.Plan

open Capri (Channel Head HeadChannel Layer Row rowEps)
open Landscape.Neural (dense rmsNorm)

variable {shape : Shape} (plan : Plan shape) (activationBound scale : ℝ)
  {block : Layer (divisionShape shape).toShape}

/-- The value that a head carries for an index of a letter. -/
private theorem projected_letter {head : Head (divisionShape shape).toShape}
    {row : Row (divisionShape shape).toShape ℝ} (later : block.val ≠ 0) {index : Fin 49}
    (pair : (plan.site index).1.val = head.val / 2) :
    projected (plan.weights activationBound scale) block 2 row (head, (plan.site index).2) =
      row (plan.channels (.inl index)) := by
  have here (input : Channel (divisionShape shape).toShape) (other : Fin 49) :
      (input = plan.channels (.inl other) ∧ (plan.site other).1.val = head.val / 2 ∧
        (plan.site other).2 = (plan.site index).2) ↔
          input = plan.channels (.inl index) ∧ other = index := by
    constructor
    · rintro ⟨place, pairs, channels⟩
      have same : other = index :=
        plan.site.injective (Prod.ext (Fin.ext (pairs.trans pair.symm)) channels)
      exact ⟨same ▸ place, same⟩
    · rintro ⟨place, rfl⟩
      exact ⟨place, pair, rfl⟩
  have matrix (input : Channel (divisionShape shape).toShape) :
      plan.weights activationBound scale (.projection block 2 input (head, (plan.site index).2)) =
        if input = plan.channels (.inl index) then 1 else 0 := by
    simp only [weights, later, ite_false, here, show (2 : Fin 3) ≠ 0 by decide,
      show (2 : Fin 3) ≠ 1 by decide]
    by_cases place : input = plan.channels (.inl index) <;> simp [place]
  simp only [projected, dense, matrix]
  simp

/-- A sum over the heads of one pair. -/
private theorem sum_pair {count pair : ℕ} (four : 4 ≤ count) (pair_lt : pair < 2)
    (term : Fin 2 → ℝ) : ∑ head : Fin count, (if pair = head.val / 2 then
      term ⟨head.val % 2, Nat.mod_lt _ two_pos⟩ else 0) = ∑ look, term look := by
  obtain ⟨rest, rfl⟩ := Nat.exists_eq_add_of_le four
  rw [Fin.sum_univ_add, Fin.sum_univ_four, Fin.sum_univ_two,
    Finset.sum_eq_zero fun (other : Fin rest) _ => ite_eq_right (by
      simp only [Fin.val_natAdd]
      omega), add_zero]
  interval_cases pair <;> simp

/-- **The attention of blocks `1` and `2`** reads the letter in the third row and writes a negative
multiple of it, before RMSNorm. The mixture is that of `exists_last_mix`. -/
theorem attentionWrite_letters (four : 4 ≤ (shape.heads : ℕ))
    (mixes : ∀ value : Fin 3 → ℝ, ∑ look, plan.lastMix look * ∑ position,
      gazeWeight (sharpness (divisionShape shape) 2) (lastGaze look) position *
        value position = value 2)
    {visible : Fin (2 + 1) → Row (divisionShape shape).toShape ℝ}
    (one : ∀ key, visible key (plan.channels (.inr .constant)) = 1) (later : block.val ≠ 0)
    (early : block.val < 3) :
    attentionWrite (plan.weights activationBound scale) block 2 visible =
      rmsNorm rowEps (spread plan.channels (Sum.elim
        (fun index => -plan.eraser block * visible 2 (plan.channels (.inl index))) 0)) := by
  rw [attentionWrite]
  congr 1
  funext output
  by_cases letter : ∃ index, output = plan.channels (.inl index)
  · obtain ⟨index, rfl⟩ := letter
    rw [spread_apply, Sum.elim_inl, ← mixes fun key => visible key (plan.channels (.inl index)),
      Finset.mul_sum, ← sum_pair four (plan.site index).1.isLt, dense, Fintype.sum_prod_type]
    refine Finset.sum_congr rfl fun head _ => ?_
    have matrix (input : HeadChannel (divisionShape shape).toShape) :
        plan.weights activationBound scale (.out block (head, input) (plan.channels (.inl index))) =
          if input = (plan.site index).2 then if (plan.site index).1.val = head.val / 2 then
            -plan.eraser block * plan.lastMix ⟨head.val % 2, Nat.mod_lt _ two_pos⟩ else 0
          else 0 := by
      simp only [weights, later, early, ite_true, ite_false, plan.channels.injective.eq_iff,
        Sum.inl.injEq, ite_and, Finset.sum_ite_eq, Finset.mem_univ, eq_comm (b := input)]
      split_ifs <;> rfl
    simp only [matrix, mul_ite, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
    split_ifs with pair
    · have gaze : gazeOf block head = lastGaze ⟨head.val % 2, Nat.mod_lt _ two_pos⟩ := by
        rcases Nat.mod_two_eq_zero_or_one head.val with even | odd
        · simp [gazeOf, later, even, lastGaze]
        · simp [gazeOf, later, odd, lastGaze]
      simp only [mixedValues, attentionWeight_weights plan activationBound scale one, gaze,
        projected_letter plan activationBound scale later pair]
      ring
    · rfl
  · have silent : spread plan.channels (Sum.elim
        (fun index => -plan.eraser block * visible 2 (plan.channels (.inl index))) 0) output =
        0 := by
      by_cases named : ∃ name, plan.channels name = output
      · obtain ⟨name | slot, rfl⟩ := named
        · exact absurd ⟨name, rfl⟩ letter
        · simp
      · exact Function.extend_apply' _ _ _ named
    have away (index : Fin 49) : output ≠ plan.channels (.inl index) := fun same =>
      letter ⟨index, same⟩
    rw [silent]
    simp [dense, weights, later, away]

variable {position : ℕ} (visible : Fin (position + 1) → Row (divisionShape shape).toShape ℝ)

/-- The attention of the blocks after `2` writes nothing. -/
theorem attentionWrite_eq_zero (late : 3 ≤ block.val) :
    attentionWrite (plan.weights activationBound scale) block position visible = 0 := by
  rw [attentionWrite, ← rmsNorm_zero rowEps]
  congr 1
  funext output
  simp [dense, weights, late.not_gt, show block.val ≠ 0 by omega]

/-- No attention writes to the channel of the constant. -/
theorem attentionWrite_constant : attentionWrite (plan.weights activationBound scale) block position
    visible (plan.channels (.inr .constant)) = 0 := by
  simp [attentionWrite, rmsNorm, dense, weights]

/-- No feed-forward network writes to the channel of the constant. -/
theorem feedForwardWrite_constant (row : Row (divisionShape shape).toShape ℝ) :
    feedForwardWrite activationBound (plan.weights activationBound scale) block row
      (plan.channels (.inr .constant)) = 0 := by
  have matrix (unit : Capri.Inner (divisionShape shape).toShape) :
      plan.weights activationBound scale (.down block unit (plan.channels (.inr .constant))) =
        0 := by
    have silent (place : ℕ) : unnormalize rowEps (spread plan.channels (plan.stage block place))
        (plan.channels (.inr .constant)) = 0 := by
      rw [unnormalize, spread_apply, stage_slot plan (by decide), mul_zero]
    simp only [weights, staircaseStep, silent]
    cases unit.val <;> simp [climb]
  simp [feedForwardWrite, rmsNorm, dense, matrix]

end Transformer.CapriMilli.V3.Plan
