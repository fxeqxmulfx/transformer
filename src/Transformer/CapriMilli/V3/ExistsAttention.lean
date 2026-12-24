module

public import Transformer.CapriMilli.V3.ExistsNorm

/-!
# Weights that answer: heads that look at a position

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, the scores
`gain · ln(t + e) / √headWidth · ⟨query, key⟩` of RMS-normalized and turned queries and keys. The
offsets of LeRoPE are `0` and the gains `1`, the values they have before training.

The first band turns by one radian a position. If a head's query and key put all their size into
that band, the same for every token, with the query turned back by a phase, the score of the key at
position `t` for the query at position `n` is `S cos(phase + n - t)` with a fixed `S > 0`
(`score_of_aim`): the head looks at one position, whatever the tokens are. A head with a zero query
weighs all positions alike (`score_of_zero`).

The gains are fixed, so no head looks at one position alone; `ExistsMix.lean` separates the
positions with three heads.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Capri (Band Channel Head HeadChannel Layer Row qkEps ssmaxRowLog)
open Landscape.Neural (meanSquare rmsNorm)

/-- The band whose base frequency is `1`. -/
def firstBand (shape : Shape) : Band shape.toShape := ⟨0, shape.bands.pos⟩

variable {shape : Shape}

/-- A head's vector of length `1` in the first band. -/
noncomputable def aim (shape : Shape) (phase : ℝ) : HeadChannel shape.toShape → ℝ :=
  fun (side, band) =>
    if band = firstBand shape then if side = 0 then Real.cos phase else Real.sin phase else 0

theorem sum_aim_mul (phase other : ℝ) :
    ∑ channel, aim shape phase channel * aim shape other channel = Real.cos (phase - other) := by
  simp [aim, Fintype.sum_prod_type, Real.cos_sub]

theorem sum_scaled_aim_mul (size phase other : ℝ) :
    ∑ channel, size * aim shape phase channel * (size * aim shape other channel) =
      size ^ 2 * Real.cos (phase - other) := by
  rw [← sum_aim_mul (shape := shape), Finset.mul_sum]
  exact Finset.sum_congr rfl fun channel _ => by ring

/-- The factor that RMSNorm puts on `aim`. -/
noncomputable def aimSize (shape : Shape) : ℝ :=
  1 / √(qkEps + 1 / Fintype.card (HeadChannel shape.toShape))

theorem aimSize_pos (shape : Shape) : 0 < aimSize shape := by
  have epsilon_pos : 0 < qkEps := by norm_num [qkEps]
  unfold aimSize
  positivity

theorem rmsNorm_aim (phase : ℝ) (channel : HeadChannel shape.toShape) :
    rmsNorm qkEps (aim shape phase) channel = aimSize shape * aim shape phase channel := by
  have square : ∑ channel, aim shape phase channel ^ 2 = 1 := by
    simp only [pow_two, sum_aim_mul, sub_self, Real.cos_zero]
  rw [rmsNorm, meanSquare, square, aimSize]
  ring

variable {weights : Weights shape} {block : Layer shape.toShape} {head : Head shape.toShape}

theorem turnAngle_firstBand (offset_zero : weights (.offset (firstBand shape)) = 0)
    (position : ℕ) : turnAngle weights position (firstBand shape) = position := by
  rw [turnAngle, offset_zero]
  simp [firstBand]

/-- The turn of LeRoPE adds the position to the phase. -/
theorem turnedHead_of_aim (offset_zero : weights (.offset (firstBand shape)) = 0) {role : Fin 3}
    {row : Row shape.toShape ℝ} {phase : ℝ}
    (aimed : ∀ channel, projected weights block role row (head, channel) = aim shape phase channel)
    (position : ℕ) (channel : HeadChannel shape.toShape) :
    turnedHead weights block role head position row channel =
      aimSize shape * aim shape (phase + position) channel := by
  obtain ⟨side, band⟩ := channel
  simp only [turnedHead, aimed, rmsNorm_aim]
  by_cases first : band = firstBand shape
  · subst first
    rw [turnAngle_firstBand offset_zero]
    by_cases left : side = 0
    · simp only [left, aim, ite_true, one_ne_zero, ite_false, Real.cos_add]
      ring
    · simp only [left, aim, ite_true, one_ne_zero, ite_false, Real.sin_add]
      ring
  · simp [aim, first]

/-- The size `S` of the scores of a head that looks at a position. -/
noncomputable def sharpness (shape : Shape) (position : ℕ) : ℝ :=
  ssmaxRowLog position / √shape.headWidth * aimSize shape ^ 2

theorem sharpness_pos (shape : Shape) (position : ℕ) : 0 < sharpness shape position := by
  have log_pos : 0 < ssmaxRowLog position :=
    one_pos.trans_le (Capri.one_le_ssmaxRowLog position)
  have width_pos : (0 : ℝ) < shape.headWidth := by
    exact_mod_cast Nat.mul_pos two_pos shape.bands.pos
  have size_pos := aimSize_pos shape
  unfold sharpness
  positivity

/-- **A head that looks at one position**, whatever the tokens are: the scores of its keys are
`S cos(phase + n - t)`. -/
theorem score_of_aim (offset_zero : weights (.offset (firstBand shape)) = 0)
    (gain_one : weights (.gain block head) = 1) {position : ℕ}
    {visible : Fin (position + 1) → Row shape.toShape ℝ} {phase : ℝ}
    (query : ∀ channel, projected weights block 0 (visible (Fin.last position)) (head, channel) =
      aim shape phase channel)
    (key : ∀ earlier channel, projected weights block 1 (visible earlier) (head, channel) =
      aim shape 0 channel) (earlier : Fin (position + 1)) :
    score weights block head position visible earlier =
      sharpness shape position * Real.cos (phase + position - (earlier : ℕ)) := by
  rw [score, gain_one]
  simp only [turnedHead_of_aim offset_zero query, turnedHead_of_aim offset_zero (key earlier),
    sum_scaled_aim_mul, zero_add, sharpness]
  ring

/-- A head with a zero query looks nowhere. -/
theorem score_of_zero {position : ℕ} {visible : Fin (position + 1) → Row shape.toShape ℝ}
    (query : ∀ channel, projected weights block 0 (visible (Fin.last position)) (head, channel) = 0)
    (earlier : Fin (position + 1)) : score weights block head position visible earlier = 0 := by
  have silent : rmsNorm qkEps (fun channel : HeadChannel shape.toShape =>
      projected weights block 0 (visible (Fin.last position)) (head, channel)) = 0 := by
    rw [show (fun channel : HeadChannel shape.toShape =>
      projected weights block 0 (visible (Fin.last position)) (head, channel)) = 0 from
        funext query, rmsNorm_zero]
  simp [score, turnedHead, silent]

/-! The witness: one head of one band, a row that is `1` in its first channel, and a query and a key
that read this channel. -/

/-- One block, one head of one band, one unit. -/
private def oneHead : Shape := ⟨⟨2, 1, 1, 1, 3, some 1⟩, 1⟩

private noncomputable def aimed : Weights oneHead
  | .projection _ _ _ output => aim oneHead 0 output.2
  | .gain _ _ => 1
  | _ => 0

private theorem projected_aimed (role : Fin 3) (channel : HeadChannel oneHead.toShape) :
    projected aimed 0 role (Pi.single (0, 0, 0) 1) (0, channel) = aim oneHead 0 channel := by
  simp only [projected, Landscape.Neural.dense, aimed, ← Finset.sum_mul]
  simp

example := turnAngle_firstBand (shape := oneHead) (weights := aimed) rfl 2

example := turnedHead_of_aim (weights := aimed) rfl (projected_aimed 0) 2

example := score_of_aim (weights := aimed) (block := 0) (head := 0) (position := 2)
  (visible := fun _ => Pi.single (0, 0, 0) 1) rfl rfl (projected_aimed 0)
  fun _ => projected_aimed 1

example := score_of_zero (shape := oneHead) (weights := 0) (block := 0) (head := 0) (position := 2)
  (visible := 0) fun _ => by simp [projected, Landscape.Neural.dense]

end Transformer.CapriMilli.V3
