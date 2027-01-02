module

public import Transformer.Rotate90.CapriNanoVersionTwo.AdditionVelocity

/-!
# A finite displacement of a normalized table row

Source `experiments/capri_nano/basis_growth.md`, §2, equation (3).
Split a finite change of the raw weights while keeping both endpoint
radii. The same linear map must act on the input and classifier terms.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

variable {Channel : Type*} [Fintype Channel]

/-- The vector $m$ in (3), with the radii of the whole step. -/
noncomputable def groupSecantMean (offset : ℝ) (before after : Channel → ℝ)
    (channel : Channel) : ℝ :=
  (before channel + after channel) /
    (groupRadius offset before + groupRadius offset after)

/-- The linear action on one part of the raw displacement in (3). -/
noncomputable def groupSecantPart (offset : ℝ) (before after motion : Channel → ℝ)
    (channel : Channel) : ℝ :=
  ((groupRadius offset before)⁻¹ + (groupRadius offset after)⁻¹) / 2 *
    (motion channel - groupSecantMean offset before after channel *
      ∑ index, groupSecantMean offset before after index * motion index)

/-- Basis growth note §2. Subtraction of the squares replaces the change
of radius by the scalar product with the common vector. -/
theorem groupSecantRadial {offset : ℝ} (positive : 0 < offset)
    (before after : Channel → ℝ) :
    (∑ index, groupSecantMean offset before after index * (after index - before index)) =
      groupRadius offset after - groupRadius offset before := by
  have inside (row : Channel → ℝ) : 0 < offset + ∑ index, row index ^ 2 :=
    add_pos_of_pos_of_nonneg positive (Finset.sum_nonneg fun _ _ => sq_nonneg _)
  have radius (row : Channel → ℝ) : 0 < groupRadius offset row :=
    Real.sqrt_pos.mpr (inside row)
  have square (row : Channel → ℝ) : groupRadius offset row ^ 2 =
      offset + ∑ index, row index ^ 2 := Real.sq_sqrt (inside row).le
  calc
    _ = (∑ index, (after index ^ 2 - before index ^ 2)) /
        (groupRadius offset before + groupRadius offset after) := by
      rw [Finset.sum_div]
      apply Finset.sum_congr rfl
      intro index _
      unfold groupSecantMean
      ring
    _ = _ := by
      rw [Finset.sum_sub_distrib, div_eq_iff (add_pos (radius before) (radius after)).ne']
      linear_combination square before - square after

example := groupSecantRadial (offset := 1 / 100000) (by norm_num)
  (fun index : Fin 32 => (index.val : ℝ)) (fun _ => (1 : ℝ))

/-- Basis growth note (3). The finite change of a normalized row is
exactly the secant action on the raw change, including at the origin. -/
theorem groupSecantDisplacement {offset : ℝ} (positive : 0 < offset)
    (before after : Channel → ℝ) (channel : Channel) :
    groupDirection offset after channel - groupDirection offset before channel =
      groupSecantPart offset before after (fun index => after index - before index) channel := by
  have radius (row : Channel → ℝ) : 0 < groupRadius offset row :=
    Real.sqrt_pos.mpr (add_pos_of_pos_of_nonneg positive (Finset.sum_nonneg fun _ _ => sq_nonneg _))
  have first := radius before
  have last := radius after
  have joint := add_pos first last
  unfold groupSecantPart
  rw [groupSecantRadial positive]
  unfold groupSecantMean groupDirection
  field_simp
  ring

example := groupSecantDisplacement (offset := 32 / 100000) (by norm_num)
  (fun _ : Fin 32 => (0 : ℝ)) (fun index => (index.val : ℝ)) 3

/-- Basis growth note (3). Apply the common secant to two arbitrary
contributions to the same change of weights. -/
theorem groupSecantSplit {offset : ℝ} (positive : 0 < offset)
    {before after input classifier : Channel → ℝ}
    (split : ∀ index, after index - before index = input index + classifier index)
    (channel : Channel) :
    groupDirection offset after channel - groupDirection offset before channel =
      groupSecantPart offset before after input channel +
      groupSecantPart offset before after classifier channel := by
  rw [groupSecantDisplacement positive]
  have combined : (fun index => after index - before index) =
      fun index => input index + classifier index := funext split
  rw [combined]
  unfold groupSecantPart
  simp only [mul_add, Finset.sum_add_distrib]
  ring

example := groupSecantSplit (offset := 32 / 100000) (by norm_num)
  (before := fun _ : Fin 32 => (1 : ℝ)) (after := fun _ => 2)
  (input := fun _ => -1) (classifier := fun _ => 2) (by intro index; norm_num) 7

/-- All rows of the normalized addition table before the fixed readout scale. -/
abbrev AdditionTable := AdditionToken → AdditionState

/-- Basis growth note §1. Discard the projection groups, keeping all the
raw table rows after their positive-offset normalization. -/
noncomputable def additionTable (weight : AdditionWeights) : AdditionTable :=
  fun token => effectiveWeights additionOffset weight (.inl token)

/-- Basis growth note (3). The exact displacement from the full gradient
of the tied model, at any constant rate. -/
noncomputable def additionTableStep (rate : ℝ) (training : AdditionTraining)
    (weight : AdditionWeights) : AdditionTable :=
  fun token =>
    let group : AdditionGroup := .inl token
    let direction := gradient (additionLoss training) weight
    groupSecantPart (additionOffset group) (additionGroupRow weight group)
      (additionGroupRow (weight - rate • direction) group)
      (fun channel => -(rate * direction (group, channel)))

/-- Basis growth note (3), instantiated on all 97 tokens. Each displacement
uses the two radii of the same actual step of fixed-rate GD. -/
theorem additionTableStepIdentity (rate : ℝ) (training : AdditionTraining)
    (weight : AdditionWeights) :
    additionTable (weight - rate • gradient (additionLoss training) weight) =
      additionTable weight + additionTableStep rate training weight := by
  funext token channel
  let group : AdditionGroup := .inl token
  let direction := gradient (additionLoss training) weight
  have change := groupSecantDisplacement (additionOffsetPositive group)
    (additionGroupRow weight group)
    (additionGroupRow (weight - rate • direction) group) channel
  have coordinate :
      (fun index => additionGroupRow (weight - rate • direction) group index -
        additionGroupRow weight group index) =
        fun index => -(rate * direction (group, index)) := by
    funext index
    simp only [additionGroupRow, PiLp.sub_apply, PiLp.smul_apply, smul_eq_mul,
      sub_sub_cancel_left]
  rw [coordinate] at change
  change groupDirection (additionOffset group)
    (additionGroupRow (weight - rate • direction) group) channel =
    groupDirection (additionOffset group) (additionGroupRow weight group) channel +
      groupSecantPart (additionOffset group) (additionGroupRow weight group)
        (additionGroupRow (weight - rate • direction) group)
        (fun index => -(rate * direction (group, index))) channel
  linear_combination change

example := additionTableStepIdentity (1 / 10) (fun _ => (1, 2)) 0

end Transformer.Rotate90.CapriNanoVersionTwo
