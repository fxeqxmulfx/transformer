module

public import Transformer.CapriMilli.Renaming.GlanceSlope

/-!
# Capri-Milli v3: the checkpoint that sees the number `1`, with the gains of the start

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, for the network, and
`initial_parameters` for the gains and offsets of the start. The checkpoint is written by hand, and
the theorems are not in the source.

`glancePoint` is `glanceWeights` with all gains `1`. At the program's start the gains are `1` and
the offsets `0`, and all other numbers are Gaussian, so the program can start near this checkpoint
(`glancePoint_agrees`). When one gain moves, what the network adds to the logit of the number `2`
moves in the same direction as the head's reading (`hasDerivAt_glanceSum`).
-/

@[expose] public section

open Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Renaming

open Capri (Channel Layer rowEps)
open Grokking.Protocol.AdamConvergence (undecayedStart)

variable {shape : Shape}

/-- The checkpoint `glanceWeights` with the gains `1`, as they are at the start. -/
noncomputable abbrev glancePoint (shape : Shape) : Weights (divisionShape shape) :=
  glanceWeights shape 1

/-- It has the values of the start where the start is not random: offsets `0` and gains `1`. -/
theorem glancePoint_agrees (place : Coordinate (divisionShape shape)) (undecayed : ¬ decays place) :
    glancePoint shape place = undecayedStart _ place := by
  cases place with
  | gain => exact ite_self _
  | offset => rfl
  | _ => exact absurd rfl undecayed

/-- When one gain moves, the checkpoint is `glanceWeights` with that gain. -/
theorem update_glancePoint (block : Layer (divisionShape shape).toShape) (gain : ℝ) :
    Function.update (glancePoint shape) (.gain block (firstHead _)) gain =
      glanceWeights shape (Function.update 1 block gain) := by
  funext place
  cases place with
  | gain other head =>
    by_cases first : head = firstHead _
    · subst first
      by_cases same : other = block
      · subst same
        simp [glanceWeights]
      · simp [glanceWeights, same]
    · simp [glanceWeights, first]
  | _ => rfl

/-- What the network adds for the number `2` moves with a gain as the head's reading does. -/
theorem hasDerivAt_glanceSum (block : Layer shape.toShape) (marks : Fin 3 → ℝ) :
    ∃ factor > 0, ∀ slope, HasDerivAt (fun gain => glance shape gain marks) slope 1 →
      HasDerivAt (fun gain => glanceSum shape (Function.update 1 block gain) marks)
        (factor * slope) 1 := by
  have width_pos : (0 : ℝ) < Fintype.card (Channel shape.toShape) :=
    Nat.cast_pos.2 (Fintype.card_pos_iff.2 ⟨markPlace shape⟩)
  obtain ⟨rise, rise_pos, squashed⟩ := exists_hasDerivAt_squash (epsilon := rowEps)
    (by norm_num [rowEps]) width_pos (glance shape 1 marks)
  have scale_pos := writeScale_pos shape
  have passes_pos : (0 : ℝ) < (shape.passes : ℕ) := by exact_mod_cast shape.passes.pos
  refine ⟨shape.passes * (writeScale shape * rise), by positivity, fun slope derivative => ?_⟩
  have each (other : Layer shape.toShape) : HasDerivAt (fun gain =>
      glanceWrite shape ((Function.update 1 block gain : Layer shape.toShape → ℝ) other) marks)
        (if other = block then writeScale shape * (rise * slope) else 0) 1 := by
    by_cases same : other = block
    · subst same
      simp only [Function.update_self, ite_true]
      exact (squashed.comp (1 : ℝ) derivative).const_mul _
    · simp only [Function.update_of_ne same, same, ite_false]
      exact hasDerivAt_const _ _
  refine ((HasDerivAt.fun_sum fun other _ => each other).const_mul _).congr_deriv ?_
  rw [Finset.sum_ite_eq' Finset.univ block, ite_eq_left (Finset.mem_univ _)]
  ring

/-- A sum of nonnegative numbers of which one is positive. -/
theorem sum_pos_of_pos {index : Type*} [Fintype index] {values : index → ℝ}
    (nonneg : ∀ one, values one ≥ 0) {one : index} (positive : 0 < values one) :
    0 < ∑ one, values one :=
  positive.trans_le (Finset.single_le_sum (fun other _ => nonneg other) (Finset.mem_univ one))

/-! The witnesses: the gain of the first head of a block, and three numbers of which one is
positive. -/

example (block : Layer trainedShape.toShape) := glancePoint_agrees (shape := trainedShape)
  (.gain block (firstHead _)) Bool.false_ne_true

example := sum_pos_of_pos (values := ![0, 3, 0]) (fun one => by fin_cases one <;> norm_num)
  (one := 1) (by norm_num)

end Transformer.CapriMilli.Renaming
