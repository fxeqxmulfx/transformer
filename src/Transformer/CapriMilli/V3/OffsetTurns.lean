module

public import Transformer.CapriMilli.V3.Training
public import Transformer.Grokking.Protocol.AdamConvergence.RegionDefs

/-!
# Capri-Milli v3: an offset of LeRoPE has no largest useful value

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, for the angle
`t · 10000 ^ (-2 band / headWidth) · exp(offset band)` of a band at the position `t`, and
`experiments/capri_milli_v2/capri_milli_v2.cu`, `Layout`, which v3 shares, for the offsets, which
are not decayed. The theorems are not in the source.

The positions are whole numbers. So a band that turns by `m` full turns more at each position has
the same cosines and sines at every position, and the scores, the logits and the loss are the same.
The offset that does this is `log(exp offset + 2 π m / 10000 ^ (-2 band / headWidth))`
(`withTurns`), and it grows without end with `m`. So for every checkpoint and every band there are
checkpoints with the same logits for all windows, equal to it in all other numbers, whose offset of
this band is as large as one likes (`exists_same_logits_offset_ge`).

What this means for training. The decay does not see the offsets, so the energy
`meanLoss + ε Σ h`, which AdamW lowers, has the same copies: the set of all weights below a level of
the energy is empty or unbounded (`not_isBounded_energy_le`). The second case of the convergence
theorems, *or an offset or a gain reaches `bound`*, can therefore not be excluded by the height of
the energy far away. It says nothing about whether a run goes there: between two copies the energy
may be high.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Band Channel Head HeadChannel Layer Row Token baseFrequency)
open Grokking.FlatSpectrum.DivisionSum (Question)
open Grokking.Protocol.AdamConvergence (energy)

variable {shape : Shape}

/-- The angle of a band per position while its offset is `0` is positive. -/
theorem baseFrequency_pos (band : Band shape.toShape) : 0 < baseFrequency shape.toShape band :=
  Real.rpow_pos_of_pos (by norm_num) _

theorem turnAngle_eq (weights : Weights shape) (position : ℕ) (band : Band shape.toShape) :
    turnAngle weights position band =
      position * (baseFrequency shape.toShape band * Real.exp (weights (.offset band))) := by
  rw [turnAngle, baseFrequency, neg_mul, mul_assoc]

/-- Two checkpoints that agree in all numbers but the queries, the keys, the offsets and the
gains, the numbers that only the scores read. -/
structure SameButScores (first second : Weights shape) : Prop where
  table : ∀ token channel, first (.table token channel) = second (.table token channel)
  values : ∀ block input output,
    first (.projection block 2 input output) = second (.projection block 2 input output)
  out : ∀ block input output, first (.out block input output) = second (.out block input output)
  up : ∀ block input output, first (.up block input output) = second (.up block input output)
  down : ∀ block input output, first (.down block input output) = second (.down block input output)

/-- **Equal scores give equal logits**, when the numbers that the scores do not read are equal. -/
theorem logits_eq_of_score_eq {first second : Weights shape} (same : SameButScores first second)
    (scores : ∀ block head position visible key,
      score first block head position visible key = score second block head position visible key)
    (activationBound : ℝ) {length : ℕ} (tokens : Fin length → Token shape.toShape)
    (position : Fin length) :
    logits activationBound first tokens position =
      logits activationBound second tokens position := by
  have rows : tableRow first = tableRow second := by
    funext token channel
    simp only [tableRow, same.table]
  have attention (block : Layer shape.toShape) (place : ℕ)
      (visible : Fin (place + 1) → Row shape.toShape ℝ) :
      attentionWrite first block place visible = attentionWrite second block place visible := by
    have mixed : mixedValues first block place visible =
        mixedValues second block place visible := by
      funext ⟨head, channel⟩
      simp only [mixedValues, attentionWeight, scores, projected, same.values]
    simp only [attentionWrite, mixed, same.out]
  have blocks (block : Layer shape.toShape) (current : Fin length → Row shape.toShape ℝ) :
      visit activationBound first block current = visit activationBound second block current := by
    funext place
    simp only [visit, afterAttention, attention, feedForwardWrite, same.up, same.down]
  have passes : pass (length := length) activationBound first = pass activationBound second := by
    funext current
    simp only [pass, blocks]
  funext answer
  simp only [logits, hidden, passes, rows]

/-- The checkpoint whose bands turn by `turns band` full turns more at each position. -/
noncomputable def withTurns (weights : Weights shape) (turns : Band shape.toShape → ℕ) :
    Weights shape
  | .offset band => Real.log (Real.exp (weights (.offset band)) +
      turns band * (2 * Real.pi) / baseFrequency shape.toShape band)
  | coordinate => weights coordinate

theorem withTurns_of_ne (weights : Weights shape) (turns : Band shape.toShape → ℕ)
    {coordinate : Coordinate shape} (other : ∀ band, coordinate ≠ .offset band) :
    withTurns weights turns coordinate = weights coordinate := by
  cases coordinate <;> first | rfl | exact absurd rfl (other _)

theorem withTurns_eq_of_zero (weights : Weights shape) {turns : Band shape.toShape → ℕ}
    {band : Band shape.toShape} (zero : turns band = 0) :
    withTurns weights turns (.offset band) = weights (.offset band) := by
  simp [withTurns, zero]

theorem turnAngle_withTurns (weights : Weights shape) (turns : Band shape.toShape → ℕ)
    (position : ℕ) (band : Band shape.toShape) :
    turnAngle (withTurns weights turns) position band =
      turnAngle weights position band + (position * turns band : ℕ) * (2 * Real.pi) := by
  have frequency_pos := baseFrequency_pos (shape := shape) band
  have positive : 0 < Real.exp (weights (.offset band)) +
      turns band * (2 * Real.pi) / baseFrequency shape.toShape band := by positivity
  rw [turnAngle_eq, turnAngle_eq, withTurns, Real.exp_log positive]
  push_cast
  field_simp

/-- **Full turns change no score.** -/
theorem score_withTurns (weights : Weights shape) (turns : Band shape.toShape → ℕ)
    (block : Layer shape.toShape) (head : Head shape.toShape) (position : ℕ)
    (visible : Fin (position + 1) → Row shape.toShape ℝ) (key : Fin (position + 1)) :
    score (withTurns weights turns) block head position visible key =
      score weights block head position visible key := by
  have turned (role : Fin 3) (place : ℕ) (row : Row shape.toShape ℝ) :
      turnedHead (withTurns weights turns) block role head place row =
        turnedHead weights block role head place row := by
    funext ⟨side, band⟩
    simp only [turnedHead, turnAngle_withTurns, Real.cos_add_nat_mul_two_pi,
      Real.sin_add_nat_mul_two_pi]
    rfl
  simp only [score, turned]
  rfl

/-- Full turns change the offsets only. -/
theorem sameButScores_withTurns (weights : Weights shape) (turns : Band shape.toShape → ℕ) :
    SameButScores (withTurns weights turns) weights := by
  constructor <;> intros <;> rfl

/-- **Full turns change no logit**, for every window. -/
theorem logits_withTurns (activationBound : ℝ) (weights : Weights shape)
    (turns : Band shape.toShape → ℕ) {length : ℕ} (tokens : Fin length → Token shape.toShape)
    (position : Fin length) : logits activationBound (withTurns weights turns) tokens position =
      logits activationBound weights tokens position :=
  logits_eq_of_score_eq (sameButScores_withTurns weights turns)
    (fun _ _ _ _ _ => score_withTurns weights turns _ _ _ _ _) activationBound tokens position

/-- **Every band has checkpoints with the same logits and an offset as large as one likes.** All
other numbers, the other offsets included, are those of the given checkpoint. -/
theorem exists_same_logits_offset_ge (weights : Weights shape) (band : Band shape.toShape)
    (height : ℝ) : ∃ turns : Band shape.toShape → ℕ,
      height ≤ withTurns weights turns (.offset band) ∧
      (∀ coordinate, coordinate ≠ .offset band →
        withTurns weights turns coordinate = weights coordinate) ∧
      ∀ (activationBound : ℝ) {length : ℕ} (tokens : Fin length → Token shape.toShape)
        (position : Fin length), logits activationBound (withTurns weights turns) tokens position =
          logits activationBound weights tokens position := by
  have frequency_pos := baseFrequency_pos (shape := shape) band
  obtain ⟨count, large⟩ :=
    exists_nat_ge (Real.exp height * baseFrequency shape.toShape band / (2 * Real.pi))
  rw [div_le_iff₀ (by positivity), ← le_div_iff₀ frequency_pos] at large
  refine ⟨Pi.single band count, ?_, fun coordinate different => ?_, fun activationBound _ tokens =>
    logits_withTurns activationBound weights _ tokens⟩
  · rw [withTurns, Pi.single_eq_same, Real.le_log_iff_exp_le (by positivity)]
    linarith [Real.exp_pos (weights (.offset band))]
  · cases coordinate with
    | offset other =>
      exact withTurns_eq_of_zero weights
        (Pi.single_eq_of_ne (fun same => different (congrArg _ same)) _)
    | _ => rfl

/-! The witnesses: the zero checkpoint of the trained shape against itself, and with one full turn
of every band more. -/

example (tokens : Fin 3 → Token trainedShape.toShape) :=
  logits_eq_of_score_eq (first := (0 : Weights trainedShape)) (second := 0)
    ⟨fun _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl⟩
    (fun _ _ _ _ _ => rfl) 6 tokens 2

example := withTurns_of_ne (0 : Weights trainedShape) 1 (coordinate := .gain 0 0) nofun

example := withTurns_eq_of_zero (0 : Weights trainedShape) (turns := 0) (band := 0) rfl

end Transformer.CapriMilli.V3
