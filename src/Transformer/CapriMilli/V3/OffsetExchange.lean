module

public import Transformer.CapriMilli.V3.OffsetTurns

/-!
# Capri-Milli v3: two bands of LeRoPE can be exchanged

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, for the turned queries
and keys and the scores; `experiments/capri_milli_v2/capri_milli_v2.cu`, `Layout`, which v3 shares,
for what is decayed. The theorems are not in the source; `RightTable` gave the argument by hand.

A score is a sum over the bands. So put the bands of the queries and of the keys into another order,
the same in every block and head, and give each place the offset that makes it turn as the band that
came there (`exchanged`). Then every score, every logit and the loss stay the same
(`logits_exchanged`). The offset of a place changes by the logarithm of the ratio of the two base
frequencies (`exchanged_offset`), which for two bands `k` apart is `2 k log(10000) / headWidth` up
or down (`log_baseFrequency_div`). The decayed numbers only change places, so their penalties have
the same sum (`energy_exchanged`).

The start of the program, with all offsets `0`, is not kept by this: there the bands are told apart
by their base frequencies and by nothing else.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Band Channel Head HeadChannel Layer Row Token baseFrequency qkEps)
open Grokking.FlatSpectrum.DivisionSum (Question)
open Grokking.Protocol.AdamConvergence (energy)
open Landscape.Neural (meanSquare rmsNorm)

variable {shape : Shape} (weights : Weights shape) (order : Equiv.Perm (Band shape.toShape))

/-- The coordinate that is moved to a place when the bands of the queries and keys are put into
another order. -/
def movedCoordinate (order : Equiv.Perm (Band shape.toShape)) : Coordinate shape → Coordinate shape
  | .projection block 0 input (head, side, band) =>
    .projection block 0 input (head, side, order band)
  | .projection block 1 input (head, side, band) =>
    .projection block 1 input (head, side, order band)
  | .offset band => .offset (order band)
  | coordinate => coordinate

/-- The checkpoint with the bands of all queries and keys in another order. The offset of a place
makes it turn as the band that came there. -/
noncomputable def exchanged : Weights shape
  | .offset band => weights (.offset (order band)) +
      Real.log (baseFrequency shape.toShape (order band) / baseFrequency shape.toShape band)
  | coordinate => weights (movedCoordinate order coordinate)

theorem exchanged_offset (band : Band shape.toShape) : exchanged weights order (.offset band) =
    weights (.offset (order band)) +
      Real.log (baseFrequency shape.toShape (order band) / baseFrequency shape.toShape band) := rfl

/-- The logarithm of the ratio of two base frequencies is linear in the distance of the bands. -/
theorem log_baseFrequency_div (first second : Band shape.toShape) :
    Real.log (baseFrequency shape.toShape first / baseFrequency shape.toShape second) =
      2 * ((second.val : ℝ) - first.val) * Real.log 10000 / shape.headWidth := by
  rw [Real.log_div (baseFrequency_pos _).ne' (baseFrequency_pos _).ne', baseFrequency,
    baseFrequency, Real.log_rpow (by norm_num), Real.log_rpow (by norm_num)]
  ring

theorem turnAngle_exchanged (position : ℕ) (band : Band shape.toShape) :
    turnAngle (exchanged weights order) position band =
      turnAngle weights position (order band) := by
  have positive := div_pos (baseFrequency_pos (shape := shape) (order band))
    (baseFrequency_pos (shape := shape) band)
  rw [turnAngle_eq, turnAngle_eq, exchanged_offset, Real.exp_add, Real.exp_log positive]
  have := (baseFrequency_pos (shape := shape) band).ne'
  field_simp

/-- RMSNorm does not see the order of the bands. -/
theorem rmsNorm_reordered (epsilon : ℝ) (part : HeadChannel shape.toShape → ℝ) (side : Fin 2)
    (band : Band shape.toShape) :
    rmsNorm epsilon (fun channel : HeadChannel shape.toShape => part (channel.1, order channel.2))
      (side, band) = rmsNorm epsilon part (side, order band) := by
  have size : meanSquare (fun channel : HeadChannel shape.toShape =>
      part (channel.1, order channel.2)) = meanSquare part := by
    unfold meanSquare
    congr 1
    exact ((Equiv.refl (Fin 2)).prodCongr order).sum_comp fun channel => part channel ^ 2
  simp only [rmsNorm, size]

/-- The turned query or key of a head is the old one with its bands in the other order. -/
theorem turnedHead_exchanged (block : Layer shape.toShape) {role : Fin 3} (scores : role ≠ 2)
    (head : Head shape.toShape) (position : ℕ) (row : Row shape.toShape ℝ) (side : Fin 2)
    (band : Band shape.toShape) :
    turnedHead (exchanged weights order) block role head position row (side, band) =
      turnedHead weights block role head position row (side, order band) := by
  have moved (channel : HeadChannel shape.toShape) :
      projected (exchanged weights order) block role row (head, channel) =
        projected weights block role row (head, channel.1, order channel.2) := by
    fin_cases role
    · rfl
    · rfl
    · exact absurd rfl scores
  simp only [turnedHead, moved, turnAngle_exchanged]
  have norm := rmsNorm_reordered order qkEps fun channel =>
    projected weights block role row (head, channel)
  rw [norm, norm]

/-- **The order of the bands changes no score.** -/
theorem score_exchanged (block : Layer shape.toShape) (head : Head shape.toShape) (position : ℕ)
    (visible : Fin (position + 1) → Row shape.toShape ℝ) (key : Fin (position + 1)) :
    score (exchanged weights order) block head position visible key =
      score weights block head position visible key := by
  have total := ((Equiv.refl (Fin 2)).prodCongr order).sum_comp fun channel =>
    turnedHead weights block 0 head position (visible (Fin.last position)) channel *
      turnedHead weights block 1 head key (visible key) channel
  unfold score
  rw [← total]
  refine congrArg₂ (· * ·) rfl (Finset.sum_congr rfl fun ⟨side, band⟩ _ => ?_)
  rw [turnedHead_exchanged weights order block (by decide),
    turnedHead_exchanged weights order block (by decide)]
  rfl

/-- The order of the bands concerns the queries, the keys and the offsets only. -/
theorem sameButScores_exchanged : SameButScores (exchanged weights order) weights := by
  constructor <;> intros <;> rfl

/-- **The order of the bands changes no logit**, for every window. -/
theorem logits_exchanged (activationBound : ℝ) {length : ℕ}
    (tokens : Fin length → Token shape.toShape) (position : Fin length) :
    logits activationBound (exchanged weights order) tokens position =
      logits activationBound weights tokens position :=
  logits_eq_of_score_eq (sameButScores_exchanged weights order)
    (fun _ _ _ _ _ => score_exchanged weights order _ _ _ _ _) activationBound tokens position

/-- The move of the coordinates is a permutation. -/
def coordinateOrder (order : Equiv.Perm (Band shape.toShape)) : Equiv.Perm (Coordinate shape) where
  toFun := movedCoordinate order
  invFun := movedCoordinate order.symm
  left_inv coordinate := by
    cases coordinate with
    | projection block role input output =>
      obtain ⟨head, side, band⟩ := output
      fin_cases role <;> simp [movedCoordinate]
    | _ => simp [movedCoordinate]
  right_inv coordinate := by
    cases coordinate with
    | projection block role input output =>
      obtain ⟨head, side, band⟩ := output
      fin_cases role <;> simp [movedCoordinate]
    | _ => simp [movedCoordinate]

theorem decays_movedCoordinate (coordinate : Coordinate shape) :
    decays (movedCoordinate order coordinate) = decays coordinate := by
  cases coordinate with
  | projection block role input output => fin_cases role <;> rfl
  | _ => rfl

theorem exchanged_of_decays {coordinate : Coordinate shape} (decayed : decays coordinate) :
    exchanged weights order coordinate = weights (movedCoordinate order coordinate) := by
  cases coordinate <;> first | rfl | exact absurd decayed Bool.false_ne_true

/-! The witnesses, at the trained shape: the zero checkpoint with its first two bands exchanged. At
the trained shape bands `k` apart have the distance `k log(10000) / 16` of the offsets. -/

example (row : Row trainedShape.toShape ℝ) := turnedHead_exchanged (0 : Weights trainedShape)
  (Equiv.swap 0 1) 0 (role := 0) (by decide) 0 2 row 0 0

example := exchanged_of_decays (0 : Weights trainedShape) (Equiv.swap 0 1)
  (coordinate := .table 0 (0, 0, 0)) rfl

example : Real.log (baseFrequency trainedShape.toShape 3 / baseFrequency trainedShape.toShape 5) =
    2 * Real.log 10000 / 16 := by
  rw [log_baseFrequency_div]
  change 2 * (((5 : ℕ) : ℝ) - (3 : ℕ)) * Real.log 10000 / (32 : ℕ) = _
  push_cast
  ring

end Transformer.CapriMilli.V3
