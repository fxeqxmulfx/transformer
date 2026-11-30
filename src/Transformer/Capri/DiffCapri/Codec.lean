module

public import Transformer.Capri.Grid.Defs
public import Transformer.Grokking.FiniteRecovery.SeriesCodec

/-!
# DiffCapri series boundary

Use the first-difference level grid from the pinned native DiffGPT codec
(`Capri` experiment, `engine/diffcapri/data.rs`). Rows are cycles and the
fast axis is phase. Carry the reconstructed last history level into the
forecast, including any clipping. The native benchmark uses a fixed zero
anchor for its periodic fixture.
-/

@[expose] public section

namespace Transformer.Capri.DiffCapri

open Transformer.Grokking.FiniteRecovery

variable {s : Shape}

structure Codec (s : Shape) where
  grid : FirstDifferenceGrid
  vocab : ℕ+
  fits : (vocab : ℕ) ≤ (s.vocab : ℕ)

def Codec.token (codec : Codec s) (q : Fin (codec.vocab : ℕ)) : Token s :=
  q.castLE codec.fits

noncomputable def historyCells (codec : Codec s) (history : Grid.Size)
    (raw : Fin (history.area + 1) → ℝ) : Grid.Cells history (Token s) :=
  fun r c => codec.token (codec.grid.contextWord codec.vocab.pos raw (finProdFinEquiv (r, c)))

noncomputable def decodeLevels (grid : FirstDifferenceGrid) (time : ℕ) (previous : ℤ) :
    List ℤ → List ℝ
  | [] => []
  | q :: tail =>
    let z := grid.decodeLevel time previous q
    grid.valueAtLevel (time + 1) z :: decodeLevels grid (time + 1) z tail

noncomputable def reconstruct (codec : Codec s) {count : ℕ} (raw : Fin (count + 1) → ℝ)
    (word : List (Fin (codec.vocab : ℕ))) : List ℝ :=
  decodeLevels codec.grid count (codec.grid.prefixLevel codec.vocab.pos raw) (word.map fun q => q.val)

theorem decodeLevels_length (grid : FirstDifferenceGrid) (time : ℕ) (previous : ℤ)
    (word : List ℤ) : (decodeLevels grid time previous word).length = word.length := by
  induction word generalizing time previous with
  | nil => rfl
  | cons q tail ih => simp [decodeLevels, ih]

theorem reconstruct_length (codec : Codec s) {count : ℕ} (raw : Fin (count + 1) → ℝ)
    (word : List (Fin (codec.vocab : ℕ))) : (reconstruct codec raw word).length = word.length := by
  simp [reconstruct, decodeLevels_length]

noncomputable def steps (grid : FirstDifferenceGrid) (time : ℕ) (previous : ℝ) : List ℝ → List ℤ
  | [] => []
  | y :: tail => grid.step time previous y :: steps grid (time + 1) y tail

noncomputable def quantizedLevels (grid : FirstDifferenceGrid) (time : ℕ) : List ℝ → List ℝ
  | [] => []
  | y :: tail => grid.valueAtLevel (time + 1) (grid.level (time + 1) y) ::
    quantizedLevels grid (time + 1) tail

/-- An unclipped forecast word of true steps, decoded from the correct
carry, gives the level-grid rounding of the entire future series. -/
theorem decodeLevels_steps (grid : FirstDifferenceGrid) (time : ℕ) (previous : ℝ)
    (future : List ℝ) :
    decodeLevels grid time (grid.level time previous) (steps grid time previous future) =
      quantizedLevels grid time future := by
  induction future generalizing time previous with
  | nil => rfl
  | cons y tail ih => simp [decodeLevels, steps, quantizedLevels, grid.decodeLevel_step, ih]

/-- When neither the observed differences nor the specified forecast
steps clip, reconstruction gives the rounded future levels across the
history boundary. -/
theorem reconstruct_steps (codec : Codec s) {count : ℕ} (raw : Fin (count + 1) → ℝ)
    (word : List (Fin (codec.vocab : ℕ))) (future : List ℝ)
    (h : ∀ j : Fin count, 0 ≤ codec.grid.step j.val (raw j.castSucc) (raw j.succ) ∧
      codec.grid.step j.val (raw j.castSucc) (raw j.succ) < (codec.vocab : ℕ))
    (hw : (word.map fun q => (q.val : ℤ)) = steps codec.grid count (raw (Fin.last count)) future) :
    reconstruct codec raw word = quantizedLevels codec.grid count future := by
  rw [reconstruct, codec.grid.prefixLevel_eq_of_no_clip codec.vocab.pos raw h, hw, decodeLevels_steps]

private def toyGrid : FirstDifferenceGrid := ⟨.mashHalf, 1, 16, 0⟩

example : decodeLevels toyGrid 2 (toyGrid.level 2 0) (steps toyGrid 2 0 [1, 0, -1]) =
    quantizedLevels toyGrid 2 [1, 0, -1] :=
  decodeLevels_steps toyGrid 2 0 [1, 0, -1]

private def toy : Shape := ⟨40, 1, 16, 2, 8, none⟩
private def codec : Codec toy := ⟨toyGrid, 32, by decide⟩

example : reconstruct codec (count := 0) (fun _ => 0) [] = [] :=
  reconstruct_steps codec (count := 0) (fun _ => 0) [] [] (fun i => Fin.elim0 i) rfl

end Transformer.Capri.DiffCapri
