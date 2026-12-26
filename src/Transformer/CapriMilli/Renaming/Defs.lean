module

public import Transformer.CapriMilli.V3.ActivationTraining

/-!
# Capri-Milli v3: the tokens under other names

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `train_division`, and
`experiments/capri_milli_mixed/src/model.rs` and `data.rs`: the network has one table with a row for
each of the `97` tokens. The row of a token is read wherever the token stands, as `a`, as `b` or as
`c`, and the same rows read the answer off. The statements are not in the source.

A renaming is a permutation `names` of the tokens. `renamed names weights` is the checkpoint that
holds at the token `names v` the row that `weights` hold at `v`; no other number moves. With the
tokens of a window renamed as well, the network gives the token `names v` the logit that it gave `v`
(`logitsWith_renamed`), so the loss of a renamed batch at the renamed checkpoint is the old one
(`batchLoss_renamed`). This holds for every permutation, every window and every activation.

A renaming has to use the same names at all places of a window, for the table is one. A map that
renames `a`, `c` and `q` and leaves `b` alone is therefore no renaming of this network;
`Tasks` has what follows from that.

`RightOn` asks that the right token has a strictly largest logit. The program counts an answer when
the right token is the first of the largest logits (`answer_hits` in
`experiments/capri_milli_v2/capri_milli_v2.cu`), and its network computes in 16 bits. So on the same
logits an answer that is right here counts for the program, and with a tie the program may count one
that is not right here. A rule that takes the first token does not commute with new names.

`Lesson` is a window with its right token, and `batchLoss` the mean cross-entropy over any finite
family of lessons, so a window drawn twice counts twice, as in the program. The loss over a set of
triples (`meanLossWith`) is the case of `batchLoss_questions`.
-/

@[expose] public section

open Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Renaming

open Capri (Row Token)
open Grokking.FlatSpectrum.DivisionSum (Question answer)
open Landscape.Neural (crossEntropy meanCrossEntropy silu tiedReadout)

variable {shape : Shape} {length : ℕ} {position : Type*} [Fintype position]

/-- Where a number of the network goes under new names: the row of `token` becomes the row of
`names token`, and nothing else moves. -/
def renamedPlace (names : Equiv.Perm (Token shape.toShape)) : Coordinate shape → Coordinate shape
  | .table token channel => .table (names token) channel
  | coordinate => coordinate

/-- The move of the numbers is a permutation. -/
def placeOrder (names : Equiv.Perm (Token shape.toShape)) : Equiv.Perm (Coordinate shape) where
  toFun := renamedPlace names
  invFun := renamedPlace names.symm
  left_inv coordinate := by cases coordinate <;> simp [renamedPlace]
  right_inv coordinate := by cases coordinate <;> simp [renamedPlace]

/-- **The checkpoint under new names**: the row of `names token` is the old row of `token`. -/
def renamed (names : Equiv.Perm (Token shape.toShape)) (weights : Weights shape) : Weights shape :=
  weights ∘ (placeOrder names).symm

/-- A window of tokens and the right token at its last position. -/
structure Lesson (shape : Shape) (length : ℕ) where
  /-- The tokens of the window. -/
  tokens : Fin (length + 1) → Token shape.toShape
  /-- The token that is asked at the last position. -/
  right : Token shape.toShape

/-- The lesson with every token under its new name, the asked one too. -/
def Lesson.renamed (names : Equiv.Perm (Token shape.toShape)) (lesson : Lesson shape length) :
    Lesson shape length :=
  ⟨names ∘ lesson.tokens, names lesson.right⟩

/-- The logits at the last position of the window. -/
noncomputable def lessonLogits (activation : ℝ → ℝ) (weights : Weights shape)
    (lesson : Lesson shape length) : Token shape.toShape → ℝ :=
  logitsWith activation weights lesson.tokens (Fin.last length)

/-- The loss of a batch: the mean cross-entropy over its lessons. -/
noncomputable def batchLoss (activation : ℝ → ℝ) (batch : position → Lesson shape length)
    (parameters : EuclideanSpace ℝ (Coordinate shape)) : ℝ :=
  meanCrossEntropy Finset.univ
    (fun place => lessonLogits activation (WithLp.ofLp parameters) (batch place))
    fun place => (batch place).right

variable (names : Equiv.Perm (Token shape.toShape)) (weights : Weights shape)

theorem renamed_table (token : Token shape.toShape) (channel : Capri.Channel shape.toShape) :
    renamed names weights (.table (names token) channel) = weights (.table token channel) := by
  change weights (.table (names.symm (names token)) channel) = _
  rw [names.symm_apply_apply]

/-- Renaming twice is renaming once by the product. -/
theorem renamed_renamed (first second : Equiv.Perm (Token shape.toShape)) :
    renamed second (renamed first weights) = renamed (first.trans second) weights := by
  funext coordinate
  cases coordinate <;> rfl

theorem renamed_refl : renamed (Equiv.refl _) weights = weights := by
  funext coordinate
  cases coordinate <;> rfl

theorem renamed_symm_renamed : renamed names.symm (renamed names weights) = weights := by
  rw [renamed_renamed, Equiv.self_trans_symm, renamed_refl]

/-- A token's row under its new name is its old row. -/
theorem tableRow_renamed (token : Token shape.toShape) :
    tableRow (renamed names weights) (names token) = tableRow weights token := by
  simp only [tableRow, renamed_table]

/-- The blocks do not read the table. -/
theorem passWith_renamed (activation : ℝ → ℝ) :
    passWith (length := length) activation (renamed names weights) =
      passWith activation weights := rfl

/-- **The network does not see the names**: with all tokens and the rows of the table renamed, the
token `names candidate` has the logit that `candidate` had. -/
theorem logitsWith_renamed (activation : ℝ → ℝ) (tokens : Fin length → Token shape.toShape)
    (place : Fin length) (candidate : Token shape.toShape) :
    logitsWith activation (renamed names weights) (names ∘ tokens) place (names candidate) =
      logitsWith activation weights tokens place candidate := by
  simp only [logitsWith, tiedReadout, passWith_renamed, tableRow_renamed, Function.comp_apply]

theorem lessonLogits_renamed (activation : ℝ → ℝ) (lesson : Lesson shape length)
    (candidate : Token shape.toShape) :
    lessonLogits activation (renamed names weights) (lesson.renamed names) (names candidate) =
      lessonLogits activation weights lesson candidate :=
  logitsWith_renamed names weights activation lesson.tokens _ candidate

/-- **The loss does not see the names.** -/
theorem batchLoss_renamed (activation : ℝ → ℝ) (batch : position → Lesson shape length) :
    batchLoss activation (fun place => (batch place).renamed names)
        (WithLp.toLp 2 (renamed names weights)) =
      batchLoss activation batch (WithLp.toLp 2 weights) := by
  unfold batchLoss meanCrossEntropy
  refine congrArg (· / _) (Finset.sum_congr rfl fun place _ => ?_)
  unfold crossEntropy
  rw [← Equiv.sum_comp names]
  exact congrArg₂ (fun total own => Real.log total - own)
    (Finset.sum_congr rfl fun candidate _ => congrArg Real.exp
      (lessonLogits_renamed names weights activation (batch place) candidate))
    (lessonLogits_renamed names weights activation (batch place) (batch place).right)

/-- The lesson is answered right: the asked token has a strictly largest logit. The program also
counts it when other tokens, all of them later, have the same largest logit. -/
def RightOn (activation : ℝ → ℝ) (weights : Weights shape) (lesson : Lesson shape length) : Prop :=
  ∀ token, token ≠ lesson.right →
    lessonLogits activation weights lesson token <
      lessonLogits activation weights lesson lesson.right

/-- **A renamed checkpoint is right on the renamed lesson exactly when the old one was right.** -/
theorem rightOn_renamed (activation : ℝ → ℝ) (lesson : Lesson shape length) :
    RightOn activation (renamed names weights) (lesson.renamed names) ↔
      RightOn activation weights lesson := by
  unfold RightOn
  rw [← names.forall_congr_right]
  refine forall_congr' fun token => imp_congr names.injective.ne_iff ?_
  change lessonLogits _ _ _ _ < lessonLogits _ _ _ (names lesson.right) ↔ _
  rw [lessonLogits_renamed, lessonLogits_renamed]

/-- The lesson of a triple when `target` says which residue is asked. For the task of the program
`target` is `answer`. -/
def questionLesson (target : Question → ZMod 97) (question : Question) :
    Lesson (divisionShape shape) 2 :=
  ⟨questionTokens question, residueToken (target question)⟩

/-- **The training loss of `Activation` over a set of triples is a batch loss**: that of the batch
with each triple of the set once. -/
theorem batchLoss_questions (activation : ℝ → ℝ) (seen : Finset Question)
    (parameters : EuclideanSpace ℝ (Coordinate (divisionShape shape))) :
    batchLoss activation (fun question : seen => questionLesson answer question) parameters =
      meanLossWith activation seen parameters := by
  unfold batchLoss meanLossWith meanCrossEntropy
  rw [Finset.card_univ, Fintype.card_coe]
  exact congrArg (· / _) (Finset.sum_coe_sort seen fun question => crossEntropy
    (questionLogitsWith activation (WithLp.ofLp parameters) question)
    (residueToken (answer question)))

/-! The witnesses: the trained shape with SiLU, and the names `0` and `1` exchanged. -/

example (weights : Weights trainedShape) (question : Question)
    (candidate : Token trainedShape.toShape) :=
  lessonLogits_renamed (Equiv.swap 0 1) weights silu
    (questionLesson (shape := trainedShape) answer question) candidate

end Transformer.CapriMilli.Renaming
