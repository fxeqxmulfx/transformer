module

public import Transformer.CapriMilli.Renaming.Multiplied
public import Transformer.CapriMilli.V3.ExistsAttention

/-!
# Capri-Milli v3: a checkpoint whose heads see the number `1`, by hand

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, for the network, at any
shape. The checkpoint `glanceWeights` is not from a run, and the theorems are not in the source.

The checkpoint is as plain as one can be in which `a`, `b` and `c` act together. The numbers `1` and
`2` have a row each, in a channel of its own, and all other rows are zero. In every block the first
head reads the channel of the number `1` (`markPlace`) and writes to that of the number `2`
(`replyPlace`). `Down` is zero, so the activation has no effect. The offsets are `0`, and the gains
are an argument.

A query is not zero only if `c = 1`. Its score for a key that is the number `1` too, `d` positions
before it, is a positive factor times the gain times `sin d` (`score_glance`), and its score for any
other key is `0`. So the head looks more at an `a` or `b` that is `1`, and the more so the larger
the gain is. `glance` is what it reads, and `attentionWrite_glance` what it writes.
`GlanceLogits` has the logits, `GlanceSlope` and `GlanceTasks` their change with a gain, and `Field`
uses them.
-/

@[expose] public section

open Transformer.CapriMilli.V3

namespace Transformer.CapriMilli.Renaming

open Capri (Channel HeadChannel Head Layer Row Token qkEps rowEps ssmaxRowLog)
open Landscape.Neural (dense meanSquare rmsNorm)

variable {shape : Shape}

/-- The first head. -/
def firstHead (shape : Shape) : Head shape.toShape := ⟨0, shape.heads.pos⟩

/-- The channel in which the row of the number `1` is not zero. -/
def markPlace (shape : Shape) : Channel shape.toShape := (firstHead shape, 0, firstBand shape)

/-- The channel in which the row of the number `2` is not zero. -/
def replyPlace (shape : Shape) : Channel shape.toShape := (firstHead shape, 1, firstBand shape)

/-- **A checkpoint whose heads see the number `1`.** The numbers `1` and `2` have a row each, all
other rows are zero. In every block the first head reads the channel of the number `1` and writes to
that of the number `2`. The feed-forward networks write nothing. -/
noncomputable def glanceWeights (shape : Shape) (gains : Layer (divisionShape shape).toShape → ℝ) :
    Weights (divisionShape shape)
  | .table token channel =>
    if token = residueToken 1 ∧ channel = markPlace _ ∨ token = residueToken 2 ∧
      channel = replyPlace _ then 1 else 0
  | .projection _ role input output =>
    if input = markPlace _ ∧ output.1 = firstHead _ then
      aim (divisionShape shape) (if role = 0 then -(Real.pi / 2) else 0) output.2 else 0
  | .out _ input output => if input = markPlace _ ∧ output = replyPlace _ then 1 else 0
  | .up _ _ _ | .down _ _ _ | .offset _ => 0
  | .gain block head => if head = firstHead _ then gains block else 1

/-- The norm of a vector with one nonzero channel. -/
theorem rmsNorm_single {index : Type*} [Fintype index] [DecidableEq index] (epsilon : ℝ)
    (place : index) (value : ℝ) :
    rmsNorm epsilon (fun other => if other = place then value else 0) =
      fun other => if other = place then squash epsilon (Fintype.card index) value else 0 := by
  have square : meanSquare (fun other => if other = place then value else 0) =
      value ^ 2 / Fintype.card index := by
    simp [meanSquare, ite_pow]
  funext other
  rw [rmsNorm, square, squash]
  split_ifs
  · rfl
  · exact zero_div _

/-- The norm of a query or key that points in one direction. -/
theorem rmsNorm_scaled_aim (value phase : ℝ) (channel : HeadChannel shape.toShape) :
    rmsNorm qkEps (fun other => value * aim shape phase other) channel =
      squash qkEps (Fintype.card (HeadChannel shape.toShape)) value * aim shape phase channel := by
  have square : ∑ channel, (value * aim shape phase channel) ^ 2 = value ^ 2 := by
    have one : ∑ channel, aim shape phase channel ^ 2 = 1 := by
      simp only [pow_two, sum_aim_mul, sub_self, Real.cos_zero]
    simp only [mul_pow, ← Finset.mul_sum, one, mul_one]
  rw [rmsNorm, meanSquare, square, squash]
  ring

variable {gains : Layer (divisionShape shape).toShape → ℝ}
  {block : Layer (divisionShape shape).toShape}

/-- The first head takes the channel of the number `1` and turns it into a direction. -/
theorem projected_glance (role : Fin 3) (row : Row (divisionShape shape).toShape ℝ)
    (channel : HeadChannel (divisionShape shape).toShape) :
    projected (glanceWeights shape gains) block role row (firstHead _, channel) =
      row (markPlace _) *
        aim (divisionShape shape) (if role = 0 then -(Real.pi / 2) else 0) channel := by
  rw [projected, dense, Finset.sum_eq_single (markPlace _) (fun input _ other => by
    simp only [glanceWeights, other, false_and, ite_false, mul_zero])
      (fun out => absurd (Finset.mem_univ _) out)]
  simp only [glanceWeights, true_and, ite_true]

/-- The turn adds the position to the phase of a query or a key of any size. -/
theorem turnedHead_glance (role : Fin 3) (row : Row (divisionShape shape).toShape ℝ)
    (position : ℕ) (channel : HeadChannel (divisionShape shape).toShape) :
    turnedHead (glanceWeights shape gains) block role (firstHead _) position row channel =
      squash qkEps (Fintype.card (HeadChannel (divisionShape shape).toShape)) (row (markPlace _)) *
        aim (divisionShape shape) ((if role = 0 then -(Real.pi / 2) else 0) + position)
          channel := by
  have part (other : HeadChannel (divisionShape shape).toShape) :
      rmsNorm qkEps (fun channel => projected (glanceWeights shape gains) block role row
        (firstHead _, channel)) other =
          squash qkEps (Fintype.card (HeadChannel (divisionShape shape).toShape))
            (row (markPlace _)) * aim (divisionShape shape)
              (if role = 0 then -(Real.pi / 2) else 0) other :=
    (congrArg (fun vector => rmsNorm qkEps vector other)
      (funext (projected_glance role row))).trans (rmsNorm_scaled_aim _ _ other)
  obtain ⟨side, band⟩ := channel
  simp only [turnedHead, part]
  by_cases first : band = firstBand (divisionShape shape)
  · subst first
    rw [turnAngle_firstBand rfl]
    by_cases left : side = 0
    · simp only [left, aim, ite_true, one_ne_zero, ite_false, Real.cos_add]
      ring
    · simp only [left, aim, ite_true, one_ne_zero, ite_false, Real.sin_add]
      ring
  · simp [aim, first]

/-- The score at the last position of the key at `earlier`, by the marks of the two rows. -/
noncomputable def glanceScore (shape : Shape) (query key : ℝ) (position earlier : ℕ) : ℝ :=
  ssmaxRowLog position / √shape.headWidth *
    (squash qkEps (Fintype.card (HeadChannel shape.toShape)) query *
      squash qkEps (Fintype.card (HeadChannel shape.toShape)) key *
        Real.sin (position - earlier))

/-- **The scores of the first head**, by the marks of the query and the key. -/
theorem score_glance {position : ℕ}
    (visible : Fin (position + 1) → Row (divisionShape shape).toShape ℝ)
    (key : Fin (position + 1)) :
    score (glanceWeights shape gains) block (firstHead _) position visible key =
      gains block * glanceScore (divisionShape shape) (visible (Fin.last position) (markPlace _))
        (visible key (markPlace _)) position key := by
  have gain : glanceWeights shape gains (.gain block (firstHead _)) = gains block := ite_eq_left rfl
  have terms (first second firstPhase secondPhase : ℝ) :
      ∑ channel, first * aim (divisionShape shape) firstPhase channel *
        (second * aim (divisionShape shape) secondPhase channel) =
          first * second * Real.cos (firstPhase - secondPhase) := by
    rw [← sum_aim_mul (shape := divisionShape shape), Finset.mul_sum]
    exact Finset.sum_congr rfl fun channel _ => by ring
  have angle (first second : ℝ) :
      Real.cos (-(Real.pi / 2) + first - (0 + second)) = Real.sin (first - second) := by
    rw [← Real.cos_sub_pi_div_two]
    congr 1
    ring
  rw [score, gain]
  simp only [turnedHead_glance, terms, ite_true, one_ne_zero, ite_false, angle, glanceScore]
  ring

/-- What the first head mixes: the mean of the marks with the weights of its scores. -/
noncomputable def glance (shape : Shape) (gain : ℝ) {position : ℕ}
    (marks : Fin (position + 1) → ℝ) : ℝ :=
  ∑ key, Real.exp (gain * glanceScore shape (marks (Fin.last position)) (marks key) position key) /
    (∑ other, Real.exp (gain *
      glanceScore shape (marks (Fin.last position)) (marks other) position other)) * marks key

/-- **What the attention writes**: the reading `glance`, squashed by the norm, in the channel of the
number `2`. -/
theorem attentionWrite_glance {position : ℕ}
    (visible : Fin (position + 1) → Row (divisionShape shape).toShape ℝ) :
    attentionWrite (glanceWeights shape gains) block position visible = fun channel =>
      if channel = replyPlace _ then
        squash rowEps (Fintype.card (Channel (divisionShape shape).toShape))
          (glance (divisionShape shape) (gains block) fun key => visible key (markPlace _))
        else 0 := by
  have mixed : dense (fun input output => glanceWeights shape gains (.out block input output))
      (mixedValues (glanceWeights shape gains) block position visible) = fun channel =>
        if channel = replyPlace _ then glance (divisionShape shape) (gains block)
          (fun key => visible key (markPlace _)) else 0 := by
    funext channel
    rw [dense, Finset.sum_eq_single (markPlace _) (fun input _ other => by
      simp only [glanceWeights, other, false_and, ite_false, mul_zero])
        (fun out => absurd (Finset.mem_univ _) out)]
    by_cases same : channel = replyPlace _
    · simp only [glanceWeights, same, true_and, ite_true, mul_one]
      refine Finset.sum_congr rfl fun key _ => ?_
      rw [attentionWeight]
      simp only [score_glance]
      refine congrArg _ ((projected_glance 2 (visible key) _).trans ?_)
      simp [aim]
    · simp only [glanceWeights, same, and_false, ite_false, mul_zero]
  rw [attentionWrite, mixed, rmsNorm_single]

end Transformer.CapriMilli.Renaming
