module

public import Transformer.Capri.Image.Defs
public import Transformer.Capri.YaRN2D

/-!
# Rectangular token grids and their patches

Images and tables use the same row-major grid of discrete cell tokens. Divide
the rows and columns by the patch side with rounding up. Edge patches use a
caller-supplied padding token. The last axis advances first both within a patch
and across the grid of patches.
-/

@[expose] public section

namespace Transformer.Capri.Grid

structure Size where
  rows : ℕ+
  columns : ℕ+

def Size.extent (d : Size) : GridExtent := fun axis => if axis = 0 then d.rows else d.columns

def Size.area (d : Size) : ℕ := (d.rows : ℕ) * (d.columns : ℕ)

abbrev Cells (d : Size) (A : Type) := Fin (d.rows : ℕ) → Fin (d.columns : ℕ) → A

abbrev Patch (side : ℕ+) (A : Type) := Fin (Image.pixels side) → A

def axisPatches (n side : ℕ+) : ℕ+ := ⟨((n : ℕ) - 1) / (side : ℕ) + 1, Nat.succ_pos _⟩

def Size.patched (d : Size) (side : ℕ+) : Size :=
  ⟨axisPatches d.rows side, axisPatches d.columns side⟩

structure Layout where
  history : Size
  forecastRows : ℕ+

def Layout.future (layout : Layout) : Size := ⟨layout.forecastRows, layout.history.columns⟩

/-- The first forecast patch occupies the first patch row after the
observed history. A partial final history patch row is padded first. -/
def Layout.region (layout : Layout) (side : ℕ+) : Size :=
  let past := layout.history.patched side
  let next := layout.future.patched side
  ⟨past.rows + next.rows, past.columns⟩

def patchPosition (columns : ℕ+) (length : ℕ) : Position :=
  .leRoPE2D ((List.range length).map (Image.pixelPoint columns))

/-- Convert a linear patch and cell index into an original row and column. -/
def cellPosition (d : Size) (side : ℕ+) (tile pixel : ℕ) : ℕ × ℕ :=
  let width := ((d.patched side).columns : ℕ)
  let k := (side : ℕ)
  (tile / width * k + pixel / k, tile % width * k + pixel % k)

def cellInBounds (d : Size) (side : ℕ+) (tile pixel : ℕ) : Bool :=
  let (row, column) := cellPosition d side tile pixel
  decide (row < (d.rows : ℕ) ∧ column < (d.columns : ℕ))

variable {d : Size} {A : Type}

def extractPatch (data : Cells d A) (padding : A) (side : ℕ+) (tile : ℕ) : Patch side A :=
  fun pixel =>
    let (row, column) := cellPosition d side tile pixel
    if h : row < (d.rows : ℕ) ∧ column < (d.columns : ℕ) then
      data ⟨row, h.1⟩ ⟨column, h.2⟩
    else padding

def split (data : Cells d A) (padding : A) (side : ℕ+) : List (Patch side A) :=
  (List.range (d.patched side).area).map (extractPatch data padding side)

def patchIndex (d : Size) (side : ℕ+) (row column : ℕ) : ℕ :=
  row / (side : ℕ) * ((d.patched side).columns : ℕ) + column / (side : ℕ)

def localIndex (side : ℕ+) (row column : ℕ) : Fin (Image.pixels side) := by
  let k := (side : ℕ)
  refine ⟨row % k * k + column % k, ?_⟩
  have h := Nat.add_lt_add_left (Nat.mod_lt column side.pos) (row % k * k)
  rw [← Nat.succ_mul] at h
  exact h.trans_le (Nat.mul_le_mul_right k (Nat.mod_lt row side.pos))

def assemble (d : Size) (padding : A) (side : ℕ+) (tiles : List (Patch side A)) : Cells d A :=
  fun row column =>
    (tiles[patchIndex d side row column]?.map fun p => p (localIndex side row column)).getD padding

/-- There is one local call for each patch position in the rectangular grid. -/
theorem split_length (data : Cells d A) (padding : A) (side : ℕ+) :
    (split data padding side).length = (d.patched side).area := by
  simp [split]

private theorem axisIndex_lt {n side : ℕ+} (i : Fin (n : ℕ)) :
    (i : ℕ) / (side : ℕ) < (axisPatches n side : ℕ) :=
  Nat.lt_succ_of_le (Nat.div_le_div_right (by omega : (i : ℕ) ≤ (n : ℕ) - 1))

private theorem patchIndex_lt (side : ℕ+) (row : Fin (d.rows : ℕ)) (column : Fin (d.columns : ℕ)) :
    patchIndex d side row column < (d.patched side).area := by
  let w := ((d.patched side).columns : ℕ)
  have hc : (column : ℕ) / (side : ℕ) < w := axisIndex_lt column
  have h := Nat.add_lt_add_left hc ((row : ℕ) / (side : ℕ) * w)
  rw [← Nat.succ_mul] at h
  exact h.trans_le (Nat.mul_le_mul_right w (axisIndex_lt row))

private theorem cellPosition_indices (side : ℕ+) (row : Fin (d.rows : ℕ))
    (column : Fin (d.columns : ℕ)) :
    cellPosition d side (patchIndex d side row column) (localIndex side row column) =
      (row.val, column.val) := by
  let w := (d.patched side).columns
  have hc : (column : ℕ) / (side : ℕ) < (w : ℕ) := axisIndex_lt column
  have hm := Nat.mod_lt (column : ℕ) side.pos
  simp only [cellPosition, patchIndex, localIndex, Fin.val_mk]
  rw [Nat.add_comm ((row : ℕ) / (side : ℕ) * (w : ℕ)),
    Nat.add_mul_div_right _ _ w.pos, Nat.div_eq_of_lt hc,
    Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hc,
    Nat.add_comm ((row : ℕ) % (side : ℕ) * (side : ℕ)),
    Nat.add_mul_div_right _ _ side.pos, Nat.div_eq_of_lt hm,
    Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hm]
  simpa [Nat.mul_comm] using And.intro
    (Nat.div_add_mod (row : ℕ) (side : ℕ)) (Nat.div_add_mod (column : ℕ) (side : ℕ))

/-- Cutting and reassembling a rectangular grid preserves every original cell,
including cells in partial edge patches. -/
theorem assemble_split (data : Cells d A) (padding : A) (side : ℕ+) :
    assemble d padding side (split data padding side) = data := by
  funext row column
  simp only [assemble, split, List.getElem?_map, List.getElem?_range (patchIndex_lt side row column),
    Option.map_some, Option.getD_some, extractPatch, cellPosition_indices]
  rw [dite_eq_left ⟨row.isLt, column.isLt⟩]

example : ((⟨1024, 1024⟩ : Size).patched 16).area = 4096 := by decide

example : ((⟨65, 31⟩ : Size).patched 16).area = 10 := by decide

example : extractPatch (d := ⟨3, 3⟩) (fun r c => 10 * r.val + c.val) 99 2 3 ⟨3, by decide⟩ =
    99 := by decide

example : assemble ⟨3, 5⟩ 99 2
    (split (d := ⟨3, 5⟩) (fun r c => 10 * r.val + c.val) 99 2) 2 4 = 24 := by decide

end Transformer.Capri.Grid
