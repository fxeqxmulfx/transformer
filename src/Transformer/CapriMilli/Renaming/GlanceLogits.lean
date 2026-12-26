module

public import Transformer.CapriMilli.Renaming.Glance

/-!
# Capri-Milli v3: the logits of the checkpoint whose heads see the number `1`

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, for the network, at any
shape and number of passes. The theorems are not in the source.

No block of `glanceWeights` changes the channel that its heads read, so all blocks and passes read
the rows of the table and add their writes (`passes_glance`). The logit of a number is that of the
table alone, and for the number `2` also `glanceSum`, which depends on which of `a`, `b` and `c` are
`1` and on the gains (`lessonLogits_glance`). The activation does not occur.
-/

@[expose] public section

open Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Renaming

open Capri (Channel Layer Row Token qkEps rowEps)
open Grokking.FlatSpectrum.DivisionSum (Question)
open Landscape.Neural (dense rmsNorm tiedReadout)

variable {shape : Shape} {gains : Layer (divisionShape shape).toShape → ℝ} {length : ℕ}

/-- What a block writes at a position to the channel of the number `2`. -/
noncomputable def glanceWrite (shape : Shape) (gain : ℝ) {position : ℕ}
    (marks : Fin (position + 1) → ℝ) : ℝ :=
  writeScale shape * squash rowEps (Fintype.card (Channel shape.toShape)) (glance shape gain marks)

/-- A block adds its write to the channel of the number `2`. -/
theorem visitWith_glance (activation : ℝ → ℝ) (block : Layer (divisionShape shape).toShape)
    (rows : Fin length → Row (divisionShape shape).toShape ℝ) (position : Fin length)
    (channel : Channel (divisionShape shape).toShape) :
    visitWith activation (glanceWeights shape gains) block rows position channel =
      rows position channel + if channel = replyPlace _ then
        glanceWrite (divisionShape shape) (gains block) (fun key : Fin (position + 1) =>
          rows (key.castLE position.isLt) (markPlace _)) else 0 := by
  have silent (row : Row (divisionShape shape).toShape ℝ) :
      feedForwardWriteWith activation (glanceWeights shape gains) block row = 0 := by
    funext channel
    simp [feedForwardWriteWith, dense, rmsNorm, glanceWeights]
  simp only [visitWith, afterAttention, addScaled, silent, attentionWrite_glance, Pi.zero_apply,
    mul_zero, add_zero, mul_ite, glanceWrite]

theorem markPlace_ne_replyPlace (shape : Shape) : markPlace shape ≠ replyPlace shape := fun same =>
  absurd (congrArg (fun channel : Channel shape.toShape => channel.2.1) same) (by
    simp [markPlace, replyPlace])

/-- No block changes the channel of the number `1`. -/
theorem visitWith_glance_mark (activation : ℝ → ℝ) (block : Layer (divisionShape shape).toShape)
    (rows : Fin length → Row (divisionShape shape).toShape ℝ) (position : Fin length) :
    visitWith activation (glanceWeights shape gains) block rows position (markPlace _) =
      rows position (markPlace _) :=
  (visitWith_glance activation block rows position _).trans (by
    rw [ite_eq_right (markPlace_ne_replyPlace _), add_zero])

/-- The blocks of a pass add their writes: they read a channel that none of them changes. -/
theorem foldl_glance (activation : ℝ → ℝ) (blocks : List (Layer (divisionShape shape).toShape))
    (rows : Fin length → Row (divisionShape shape).toShape ℝ) (position : Fin length)
    (channel : Channel (divisionShape shape).toShape) :
    blocks.foldl (fun current block =>
        visitWith activation (glanceWeights shape gains) block current) rows position channel =
      rows position channel + if channel = replyPlace _ then
        (blocks.map fun block => glanceWrite (divisionShape shape) (gains block)
          fun key : Fin (position + 1) => rows (key.castLE position.isLt) (markPlace _)).sum
            else 0 := by
  induction blocks generalizing rows with
  | nil => simp
  | cons block blocks step =>
    rw [List.foldl_cons, step, visitWith_glance]
    simp only [visitWith_glance_mark activation block rows, List.map_cons, List.sum_cons]
    split_ifs <;> ring

/-- One pass. -/
theorem passWith_glance (activation : ℝ → ℝ)
    (rows : Fin length → Row (divisionShape shape).toShape ℝ) (position : Fin length)
    (channel : Channel (divisionShape shape).toShape) :
    passWith activation (glanceWeights shape gains) rows position channel =
      rows position channel + if channel = replyPlace _ then
        ∑ block, glanceWrite (divisionShape shape) (gains block) (fun key : Fin (position + 1) =>
          rows (key.castLE position.isLt) (markPlace _)) else 0 := by
  rw [passWith, foldl_glance, ← Fin.sum_univ_def]

/-- **All passes add their writes.** -/
theorem passes_glance (activation : ℝ → ℝ) (passes : ℕ)
    (rows : Fin length → Row (divisionShape shape).toShape ℝ) (position : Fin length)
    (channel : Channel (divisionShape shape).toShape) :
    (passWith activation (glanceWeights shape gains))^[passes] rows position channel =
      rows position channel + if channel = replyPlace _ then
        passes * ∑ block, glanceWrite (divisionShape shape) (gains block)
          (fun key : Fin (position + 1) => rows (key.castLE position.isLt) (markPlace _))
            else 0 := by
  have mark (place : Fin length) :
      passWith activation (glanceWeights shape gains) rows place (markPlace _) =
        rows place (markPlace _) :=
    (passWith_glance activation rows place _).trans (by
      rw [ite_eq_right (markPlace_ne_replyPlace _), add_zero])
  induction passes generalizing rows with
  | zero => simp
  | succ passes step =>
    rw [Function.iterate_succ_apply, step _ fun place =>
      (passWith_glance activation _ place _).trans (by
        rw [ite_eq_right (markPlace_ne_replyPlace _), add_zero]), passWith_glance]
    simp only [mark, Nat.cast_succ]
    split_ifs <;> ring

/-- What the network adds at `c` to the channel of the number `2`, by the marks of `a`, `b`, `c`. -/
noncomputable def glanceSum (shape : Shape) (gains : Layer shape.toShape → ℝ)
    (marks : Fin 3 → ℝ) : ℝ :=
  shape.passes * ∑ block, glanceWrite shape (gains block) marks

/-- The size of the rows of the numbers `1` and `2` after the norm. -/
noncomputable def glanceSize (shape : Shape) : ℝ :=
  squash rowEps (Fintype.card (Channel shape.toShape)) 1

/-- The rows of the table after the norm. -/
theorem tableRow_glance (residue : ZMod 97) (channel : Channel (divisionShape shape).toShape) :
    tableRow (glanceWeights shape gains) (residueToken residue) channel =
      if residue = 1 ∧ channel = markPlace _ ∨ residue = 2 ∧ channel = replyPlace _ then
        glanceSize (divisionShape shape) else 0 := by
  have entry (channel : Channel (divisionShape shape).toShape) :
      glanceWeights shape gains (.table (residueToken residue) channel) =
        if residue = 1 ∧ channel = markPlace _ ∨ residue = 2 ∧ channel = replyPlace _ then 1
          else 0 := by
    simp only [glanceWeights, residueToken_injective.eq_iff]
  have single (place : Channel (divisionShape shape).toShape)
      (alone : ∀ channel, (residue = 1 ∧ channel = markPlace _ ∨
        residue = 2 ∧ channel = replyPlace _) ↔ channel = place) :
      tableRow (glanceWeights shape gains) (residueToken residue) channel =
        if residue = 1 ∧ channel = markPlace _ ∨ residue = 2 ∧ channel = replyPlace _ then
          glanceSize (divisionShape shape) else 0 := by
    have row : (fun channel => glanceWeights shape gains (.table (residueToken residue) channel)) =
        fun channel => if channel = place then 1 else 0 :=
      funext fun channel => (entry channel).trans (by simp only [alone])
    rw [tableRow, row, rmsNorm_single]
    simp only [alone, glanceSize]
  by_cases one : residue = 1
  · exact single (markPlace _) fun channel => by simp [one, show (1 : ZMod 97) ≠ 2 by decide]
  · by_cases two : residue = 2
    · exact single (replyPlace _) fun channel => by simp [two, show (2 : ZMod 97) ≠ 1 by decide]
    · simp only [tableRow, rmsNorm, entry, one, two, false_and, or_self, ite_false, zero_div]

theorem tableRow_mark (residue : ZMod 97) :
    tableRow (glanceWeights shape gains) (residueToken residue) (markPlace _) =
      if residue = 1 then glanceSize (divisionShape shape) else 0 :=
  (tableRow_glance residue _).trans (ite_congr (propext ⟨fun either => either.elim And.left
    fun other => absurd other.2 (markPlace_ne_replyPlace _), fun one => .inl ⟨one, rfl⟩⟩)
      (fun _ => rfl) fun _ => rfl)

theorem tableRow_reply (residue : ZMod 97) :
    tableRow (glanceWeights shape gains) (residueToken residue) (replyPlace _) =
      if residue = 2 then glanceSize (divisionShape shape) else 0 :=
  (tableRow_glance residue _).trans (ite_congr (propext ⟨fun either => either.elim
    (fun other => absurd other.2.symm (markPlace_ne_replyPlace _)) And.left,
      fun two => .inr ⟨two, rfl⟩⟩) (fun _ => rfl) fun _ => rfl)

/-- The marks of the three numbers of a question: which of them are `1`. -/
noncomputable def questionMarks (shape : Shape) (question : Question) : Fin 3 → ℝ :=
  ![if question.1.1 = 1 then glanceSize shape else 0,
    if (question.1.2 : ZMod 97) = 1 then glanceSize shape else 0,
    if question.2 = 1 then glanceSize shape else 0]

/-- **The logits of this checkpoint**: what the table alone gives, and `glanceSum` for the number
`2`. The gains stand in `glanceSum` only, and the activation nowhere. -/
theorem lessonLogits_glance (activation : ℝ → ℝ) (target : Question → ZMod 97)
    (question : Question) (candidate : ZMod 97) :
    lessonLogits activation (glanceWeights shape gains) (questionLesson target question)
        (residueToken candidate) =
      tiedReadout (tableRow (glanceWeights shape 1)) (tableRow (glanceWeights shape 1)
        (residueToken question.2)) (residueToken candidate) +
          if candidate = 2 then glanceSum (divisionShape shape) gains
            (questionMarks (divisionShape shape) question) * glanceSize (divisionShape shape)
              else 0 := by
  have marks : (fun key : Fin 3 => tableRow (glanceWeights shape gains)
      (questionTokens question key) (markPlace _)) =
        questionMarks (divisionShape shape) question := by
    funext key
    fin_cases key <;> exact tableRow_mark _
  have stream (channel : Channel (divisionShape shape).toShape) :
      (passWith activation (glanceWeights shape gains))^[(shape.passes : ℕ)]
        (fun place => tableRow (glanceWeights shape gains) (questionTokens question place))
          (Fin.last 2) channel = tableRow (glanceWeights shape gains) (residueToken question.2)
            channel + if channel = replyPlace _ then glanceSum (divisionShape shape) gains
              (questionMarks (divisionShape shape) question) else 0 :=
    (passes_glance activation _ _ _ _).trans (congrArg (fun values => _ +
      if channel = replyPlace _ then glanceSum (divisionShape shape) gains values else 0) marks)
  refine (Finset.sum_congr rfl fun channel _ => congrArg (· * _) (stream channel)).trans ?_
  simp only [add_mul, ite_mul, zero_mul, Finset.sum_add_distrib, Finset.sum_ite_eq',
    Finset.mem_univ, ite_true, tableRow_reply, mul_ite, mul_zero]
  rfl

end Transformer.CapriMilli.Renaming
