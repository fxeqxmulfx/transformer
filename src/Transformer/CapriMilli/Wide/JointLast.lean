module

public import Transformer.CapriMilli.Wide.Defs
public import Transformer.CapriMilli.V3.Division
public import Transformer.CapriMilli.V3.Basic
public import Transformer.CapriMilli.V3.ExistsPass

/-!
# A much wider Capri-Milli, all weights trained together: the last block of the network

At one pass the matrix `Down` of the last block is read once, after everything else: the stream that
enters the last feed-forward layer (`lastStream`), the features of that layer (`lastFeatures`) and
the table do not depend on it. So the logits of a question are the scores after one normalized write
on fixed features (`questionLogits_eq_scoresAfter`), and replacing the last matrix (`withLast`)
changes only this write (`questionLogits_withLast`).

With more passes the last block is also visited before, and its features depend on its own `Down`.
Then nothing here applies.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, in the real arithmetic
of `CapriMilli.V3.Defs`, whose forward pass is used unchanged.
-/

@[expose] public section

open Transformer.Capri (Channel Inner Layer Row Token rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question)
open Transformer.Landscape.Neural (dense rmsNorm tiedReadout)

namespace Transformer.CapriMilli.Wide

/-- A fold over all indices ends with the last one. -/
theorem foldl_finRange_last {state : Type*} {count : ℕ} (positive : 0 < count)
    (step : state → Fin count → state) (initial : state) :
    (List.finRange count).foldl step initial =
      step ((List.finRange (count - 1)).foldl
        (fun current block => step current (block.castLE (Nat.sub_le count 1))) initial)
          ⟨count - 1, Nat.sub_lt positive one_pos⟩ := by
  obtain ⟨before, rfl⟩ := Nat.exists_eq_succ_of_ne_zero positive.ne'
  rw [List.finRange_succ_last, List.foldl_append, List.foldl_map]
  rfl

variable {shape : Shape}

/-- The last block. -/
def lastBlock (shape : Shape) : Layer shape.toShape :=
  ⟨(shape.layers : ℕ) - 1, Nat.sub_lt shape.layers.pos one_pos⟩

/-- The stream of a window after all blocks but the last. -/
noncomputable def beforeLast (activationBound : ℝ) (weights : Weights shape) {length : ℕ}
    (rows : Fin length → Row shape.toShape ℝ) : Fin length → Row shape.toShape ℝ :=
  (List.finRange ((shape.layers : ℕ) - 1)).foldl (fun current block =>
    visit activationBound weights (block.castLE (Nat.sub_le (shape.layers : ℕ) 1)) current) rows

/-- The row at the position of `c` that enters the last feed-forward layer. -/
noncomputable def lastStream (activationBound : ℝ) (weights : Weights (divisionShape shape))
    (question : Question) : Row (divisionShape shape).toShape ℝ :=
  afterAttention weights (lastBlock (divisionShape shape)) (beforeLast activationBound weights
    fun position => tableRow weights (questionTokens question position)) 2

/-- The units of the last feed-forward layer at the position of `c`. -/
noncomputable def lastFeatures (activationBound : ℝ) (weights : Weights (divisionShape shape))
    (question : Question) : Inner (divisionShape shape).toShape → ℝ :=
  fun unit => boundedSilu activationBound (dense (fun input output =>
    weights (.up (lastBlock (divisionShape shape)) input output))
      (lastStream activationBound weights question) unit)

/-- The matrix `Down` of the last block, as a point of Euclidean space. -/
def lastDown (weights : Weights shape) :
    EuclideanSpace ℝ (Inner shape.toShape × Channel shape.toShape) :=
  WithLp.toLp 2 fun entry => weights (.down (lastBlock shape) entry.1 entry.2)

/-- The weights with another matrix `Down` in the last block. -/
def withLast (weights : Weights shape)
    (down : EuclideanSpace ℝ (Inner shape.toShape × Channel shape.toShape)) : Weights shape
  | .down block input output =>
    if block = lastBlock shape then down (input, output) else weights (.down block input output)
  | other => weights other

/-- **At one pass the logits are the scores after the last write.** -/
theorem questionLogits_eq_scoresAfter (one_pass : shape.passes = 1) (activationBound : ℝ)
    (weights : Weights (divisionShape shape)) (question : Question) :
    questionLogits activationBound weights question =
      scoresAfter (writeScale (divisionShape shape)) (tableRow weights)
        (lastStream activationBound weights question)
          (written rowEps (lastFeatures activationBound weights) (lastDown weights) question) := by
  have passes : ((divisionShape shape).passes : ℕ) = 1 := by
    rw [show (divisionShape shape).passes = 1 from one_pass, PNat.one_coe]
  funext answer
  rw [questionLogits, logits, V3.hidden, passes, Function.iterate_one, pass,
    foldl_finRange_last (divisionShape shape).layers.pos]
  rfl

theorem withLast_lastDown (weights : Weights shape) :
    withLast weights (lastDown weights) = weights := by
  funext coordinate
  cases coordinate with
  | down block input output =>
    by_cases last : block = lastBlock shape
    · subst last
      simp [withLast, lastDown]
    · simp [withLast, last]
  | _ => rfl

variable (weights : Weights shape)
  (down : EuclideanSpace ℝ (Inner shape.toShape × Channel shape.toShape))

theorem lastDown_withLast : lastDown (withLast weights down) = down := by
  ext entry
  simp [withLast, lastDown]

/-- A block before the last one does not read the last matrix. -/
theorem visit_withLast (activationBound : ℝ) {block : Layer shape.toShape}
    (earlier : block ≠ lastBlock shape) {length : ℕ} (rows : Fin length → Row shape.toShape ℝ) :
    visit activationBound (withLast weights down) block rows =
      visit activationBound weights block rows := by
  have matrix : (fun input output => withLast weights down (.down block input output)) =
      fun input output => weights (.down block input output) := by
    funext input output
    exact ite_eq_right earlier
  funext position
  change addScaled shape (afterAttention weights block rows position) (rmsNorm rowEps (dense
    (fun input output => withLast weights down (.down block input output)) _)) = _
  rw [matrix]
  rfl

theorem beforeLast_withLast (activationBound : ℝ) {length : ℕ}
    (rows : Fin length → Row shape.toShape ℝ) :
    beforeLast activationBound (withLast weights down) rows =
      beforeLast activationBound weights rows := by
  unfold beforeLast
  congr 1
  funext current block
  refine visit_withLast weights down activationBound (fun last => ?_) current
  have value : (block : ℕ) = (shape.layers : ℕ) - 1 := congrArg Fin.val last
  exact block.isLt.ne value

/-- **Another last matrix changes only the last write.** -/
theorem questionLogits_withLast (one_pass : shape.passes = 1) (activationBound : ℝ)
    (weights : Weights (divisionShape shape)) (down : EuclideanSpace ℝ
      (Inner (divisionShape shape).toShape × Channel (divisionShape shape).toShape))
    (question : Question) :
    questionLogits activationBound (withLast weights down) question =
      scoresAfter (writeScale (divisionShape shape)) (tableRow weights)
        (lastStream activationBound weights question)
          (written rowEps (lastFeatures activationBound weights) down question) := by
  have stream (question : Question) : lastStream activationBound (withLast weights down) question =
      lastStream activationBound weights question := by
    unfold lastStream
    rw [beforeLast_withLast]
    rfl
  have features : lastFeatures activationBound (withLast weights down) =
      lastFeatures activationBound weights := by
    funext question unit
    unfold lastFeatures
    rw [stream]
    rfl
  rw [questionLogits_eq_scoresAfter one_pass, stream, features, lastDown_withLast]
  rfl

/-! The witnesses, at the trained shape, which has one pass. -/

example := foldl_finRange_last (count := 3) (by norm_num) (fun sum index => sum + index.val) 0

example (weights : Weights trainedShape) (question : Question) :=
  questionLogits_eq_scoresAfter (shape := trainedShape) rfl 6 weights question

example (weights : Weights trainedShape) (rows : Fin 3 → Row trainedShape.toShape ℝ) :=
  visit_withLast weights (lastDown weights) 6 (block := 0) (by decide) rows

example (weights : Weights trainedShape) (question : Question) :=
  questionLogits_withLast (shape := trainedShape) rfl 6 weights (lastDown weights) question

end Transformer.CapriMilli.Wide
