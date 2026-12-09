module

public import Transformer.CapriCenti.TwoPass.Layout

/-!
# Two-pass Capri-Centi: the two passes and their losses

Source: the capri_centi notes, `model_en.md` §2, §4, §5 and §9, and `encode` and `stream` in
`experiments/capri_centi_image_recognize/two_pass_model.cpp`. Pass 1 reads every tile alone and
keeps the normalized output of its last pixel as the tile's row. Pass 2 runs the Capri stack
over the main stream, and for every tile a fork over the main rows before the tile's row
followed by the tile's own pixels. Every row scores the next token against the normalized table:
main rows the first pixel of a tile, a control or the digit; fork pixel `p` the tile's pixel
`p + 1`. The stack is the one of `Stream.hidden`: LeRoPE with paired bands, a shared Q/K RMS and
a score RMS with ε = 10⁻⁵.
-/

@[expose] public section

namespace Transformer.CapriCenti.TwoPass

open Capri
open CapriMilli.V1 (embeddingRow)
open Landscape.Neural (rmsNorm crossEntropy)

/-- §0 and §11, with `Config` of `two_pass.hpp`: 270 tokens, four heads of eight bands (16 channels),
four blocks, an FFN of 128. The context bound 512 holds the longest causal list, a fork of
4 + 255 rows and 81 pixels; the code has no such bound. -/
def shape : Shape := ⟨270, 4, 8, 4, 512, some 128⟩

/-- §0: bytes 0–255, digits 256–265, then TEXT, END_TEXT, IMAGE and END_IMAGE. -/
def byteToken (b : Fin 256) : Token shape := b.castLE (by decide)
def digitToken (d : Fin 10) : Token shape := ⟨256 + d, by change _ < 270; omega⟩
def controlToken (c : Fin 4) : Token shape := ⟨266 + c, by change _ < 270; omega⟩

/-- The Capri stack over causal rows `0..t`, the last of which is read. -/
noncomputable def hiddenAt (stack : StackConfig) (w : Weights shape) (t : ℕ) (point : ℕ → AxialPoint 2)
    (input : ℕ → Row shape ℝ) : Row shape ℝ :=
  lastHiddenWith (pairedBaseFrequency shape) rowEps rowEps stack w t point input

/-- Pixel `i` of a tile at its in-tile row and column. -/
def localPoint (i : ℕ) : AxialPoint 2 :=
  if h : i < 81 then #v[((offset ⟨i, h⟩).1 : ℤ), ((offset ⟨i, h⟩).2 : ℤ)] else Stream.globalPoint 0

theorem localPoint_sub (n : ℕ) (b : Bool) (j : Fin (n * n)) (k k' : Fin 81) :
    (pixelPoint n b j k).get 0 - (pixelPoint n b j k').get 0 = (localPoint k).get 0 - (localPoint k').get 0 ∧
      (pixelPoint n b j k).get 1 - (pixelPoint n b j k').get 1 = (localPoint k).get 1 - (localPoint k').get 1 := by
  obtain ⟨h0, h1⟩ := pixelPoint_sub n b j j k k'
  rw [h0, h1]
  simp only [localPoint, pixel, k.isLt, k'.isLt, ↓reduceDIte, Nat.cast_add, Nat.cast_mul]
  exact ⟨by ring_nf; rfl, by ring_nf; rfl⟩

/-- Pass 1 (§5, `enc`): the 81 pixels of one tile alone; the tile's row is the RMS-normalized
output of its last pixel. The code places the pixels at in-tile coordinates and the notes at
image coordinates: within a tile the two differ by one translation (`localPoint_sub`), and
rotary scores see only differences of positions. -/
noncomputable def tileRow (stack : StackConfig) (w : Weights shape) (bytes : Fin 81 → Fin 256) : Row shape ℝ :=
  rmsNorm rowEps (hiddenAt stack w 80 localPoint
    (fun i => if h : i < 81 then embeddingRow w (byteToken (bytes ⟨i, h⟩)) else 0))

/-- One training example: the bytes of its tiles, its digit and its order. -/
structure Example (n : ℕ) where
  bytes : Fin (n * n) → Fin 81 → Fin 256
  label : Fin 10
  labelFirst : Bool

variable {n : ℕ} (stack : StackConfig) (w : Weights shape) (ex : Example n)

/-- The input of a main-stream slot: a normalized table row for a token, the pass-1 row for a tile. -/
noncomputable def slotRow : Slot (n * n) → Row shape ℝ
  | .control c => embeddingRow w (controlToken c)
  | .digit => embeddingRow w (digitToken ex.label)
  | .tile j => tileRow stack w (ex.bytes j)

noncomputable def mainInput (t : ℕ) : Row shape ℝ :=
  (((slots (n * n) ex.labelFirst)[t]?).map (slotRow stack w ex)).getD 0

/-- Pass 2, the main stream (§2): the hidden row of main row `t`. -/
noncomputable def mainHidden (t : ℕ) : Row shape ℝ :=
  hiddenAt stack w t (mainPoint n ex.labelFirst) (mainInput stack w ex)

/-- Pass 2, fork `j` (§2): the main rows before tile `j`'s row, then the tile's pixels up to `p`.
The code computes the main rows once and lends their keys and values to every fork; here each
fork runs the causal stack over the same rows again. -/
noncomputable def forkHidden (j : Fin (n * n)) (p : ℕ) : Row shape ℝ :=
  let m := opening ex.labelFirst + 1 + j
  hiddenAt stack w (m + p)
    (fun i => if i < m then mainPoint n ex.labelFirst i
      else if h : i - m < 81 then pixelPoint n ex.labelFirst j ⟨i - m, h⟩ else Stream.globalPoint 0)
    (fun i => if i < m then mainInput stack w ex i
      else if h : i - m < 81 then embeddingRow w (byteToken (ex.bytes j ⟨i - m, h⟩)) else 0)

/-- Mask 675, bit 64 off: a raw hidden row against the normalized rows of one kind of token. -/
noncomputable def byteLogits (h : Row shape ℝ) (b : Fin 256) : ℝ := tiedLogit w h (byteToken b)
noncomputable def digitLogits (h : Row shape ℝ) (d : Fin 10) : ℝ := tiedLogit w h (digitToken d)
noncomputable def controlLogits (h : Row shape ℝ) (c : Fin 4) : ℝ := tiedLogit w h (controlToken c)

/-- §4: main row `t` predicting slot `σ`: a tile's first pixel among 256 bytes, or a control
among the four. The digit is scored apart, by `digitLoss`. -/
noncomputable def slotLoss (t : ℕ) : Slot (n * n) → ℝ
  | .tile j => crossEntropy (byteLogits w (mainHidden stack w ex t)) (ex.bytes j 0)
  | .control c => crossEntropy (controlLogits w (mainHidden stack w ex t)) c
  | .digit => 0

/-- §4: fork pixel `p` predicts pixel `p + 1` of its tile. -/
noncomputable def forkLoss (j : Fin (n * n)) (p : Fin 80) : ℝ :=
  crossEntropy (byteLogits w (forkHidden stack w ex j p)) (ex.bytes j p.succ)

/-- `StreamLoss::image`: the main stream's pixel and control predictions, row `t` predicting
slot `t + 1`, and the 80 fork predictions of every tile. -/
noncomputable def imageLoss : ℝ :=
  (((List.range (n * n + 4)).zip (slots (n * n) ex.labelFirst).tail).map
      fun tσ => slotLoss stack w ex tσ.1 tσ.2).sum + ∑ j, ∑ p, forkLoss stack w ex j p

/-- §9: the digit, predicted by the TEXT row against the ten digit rows. -/
noncomputable def digitLoss : ℝ :=
  crossEntropy (digitLogits w (mainHidden stack w ex (textRow (n * n) ex.labelFirst))) ex.label

theorem tiedLogit_zero (h : Row shape ℝ) (q : Token shape) : tiedLogit 0 h q = 0 := by
  simp [tiedLogit, dot, realOps, embeddingRow, embedRow, rmsNorm]

theorem byteLogits_zero (h : Row shape ℝ) : byteLogits 0 h = 0 := funext fun _ => tiedLogit_zero h _
theorem digitLogits_zero (h : Row shape ℝ) : digitLogits 0 h = 0 := funext fun _ => tiedLogit_zero h _
theorem controlLogits_zero (h : Row shape ℝ) : controlLogits 0 h = 0 := funext fun _ => tiedLogit_zero h _

theorem crossEntropy_zero {V : Type} [Fintype V] (c : V) :
    crossEntropy (0 : V → ℝ) c = Real.log (Fintype.card V) := by
  simp [crossEntropy]

/-- At the zero checkpoint every prediction is uniform. -/
theorem slotLoss_zero (t : ℕ) (σ : Slot (n * n)) :
    slotLoss stack 0 ex t σ = match σ with
      | .tile _ => Real.log 256
      | .control _ => Real.log 4
      | .digit => 0 := by
  cases σ <;> simp [slotLoss, byteLogits_zero, controlLogits_zero, crossEntropy_zero]

theorem forkLoss_zero (j : Fin (n * n)) (p : Fin 80) : forkLoss stack 0 ex j p = Real.log 256 := by
  simp [forkLoss, byteLogits_zero, crossEntropy_zero]

/-- At the zero checkpoint a picture costs `81 T ln 256 + 3 ln 4` in either order:
`T` main and `80 T` fork predictions of a byte, and three of a control. -/
theorem imageLoss_zero : imageLoss stack 0 ex = n * n * 81 * Real.log 256 + 3 * Real.log 4 := by
  have hmain : ((List.range (n * n + 4)).zip (slots (n * n) ex.labelFirst).tail).map
      (fun tσ => slotLoss stack 0 ex tσ.1 tσ.2) = (slots (n * n) ex.labelFirst).tail.map (slotLoss stack 0 ex 0) :=
    calc _ = ((List.range (n * n + 4)).zip (slots (n * n) ex.labelFirst).tail).map
          (slotLoss stack 0 ex 0 ∘ Prod.snd) := List.map_congr_left fun tσ _ => by simp [slotLoss_zero]
      _ = _ := by rw [← List.map_map, List.map_snd_zip (by simp [slots_length])]
  have htiles : ((List.finRange (n * n)).map (slotLoss stack 0 ex 0 ∘ Slot.tile)).sum = n * n * Real.log 256 := by
    rw [show slotLoss stack 0 ex 0 ∘ Slot.tile = fun _ => Real.log 256 from funext fun j => slotLoss_zero stack ex 0 (.tile j),
      List.map_const', List.sum_replicate, List.length_finRange, nsmul_eq_mul]
    push_cast
    ring
  rw [imageLoss, hmain]
  simp only [forkLoss_zero, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  cases ex.labelFirst <;> simp [slots, slotLoss_zero, List.sum_append, htiles] <;> ring

theorem digitLoss_zero : digitLoss stack 0 ex = Real.log 10 := by
  simp [digitLoss, digitLogits_zero, crossEntropy_zero]

/-- The zero checkpoint on a 16 × 16 grid: 20,736 byte predictions and three of a control. -/
example (ex : Example 16) : imageLoss stack 0 ex = 20736 * Real.log 256 + 3 * Real.log 4 := by
  rw [imageLoss_zero]
  norm_num

end Transformer.CapriCenti.TwoPass
