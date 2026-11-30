module

public import Transformer.Capri.NDInput

/-!
# Rectangular tiling in any positive number of dimensions

Generalize the padded partition of `Capri.Grid.Defs` to a separate extent
on each axis. Use the mixed-radix order of `finPiFinEquiv`, with the last
axis changing fastest. A continuation extends the first axis, so its tile
sites follow the history in that same causal order.
-/

@[expose] public section

namespace Transformer.Capri.ND

variable {axes : ℕ+} {A : Type}

abbrev Index (d : AxialExtent axes) := ∀ a, Fin (d a : ℕ)
abbrev Tensor (d : AxialExtent axes) (A : Type) := Index d → A

def ordinal (d : AxialExtent axes) : Index d ≃ Fin (gridVolume d : ℕ) := finPiFinEquiv

def latticePoint (d : AxialExtent axes) (i : ℕ) : AxialPoint axes :=
  if h : i < (gridVolume d : ℕ) then
    Vector.ofFn fun a => ((ordinal d).symm ⟨i, h⟩ a).val
  else Vector.ofFn fun _ => 0

def blocksOf (d block : AxialExtent axes) : AxialExtent axes :=
  fun a => ⟨((d a : ℕ) - 1) / (block a : ℕ) + 1, Nat.succ_pos _⟩

def blockIndex (d block : AxialExtent axes) (i : Index d) : Index (blocksOf d block) :=
  fun a => ⟨(i a).val / (block a : ℕ), by
    apply Nat.lt_succ_of_le
    apply Nat.div_le_div_right
    have hi := (i a).isLt
    omega⟩

def localIndex (d block : AxialExtent axes) (i : Index d) : Index block :=
  fun a => ⟨(i a).val % (block a : ℕ), Nat.mod_lt _ (block a).pos⟩

def original (d block : AxialExtent axes) (p : Index (blocksOf d block)) (q : Index block)
    (a : Fin (axes : ℕ)) : ℕ :=
  (block a : ℕ) * (p a).val + (q a).val

abbrev validCell (d block : AxialExtent axes) (p : Index (blocksOf d block)) (q : Index block) : Prop :=
  ∀ a, original d block p q a < (d a : ℕ)

def extract (d block : AxialExtent axes) (cells : Tensor d A) (padding : A)
    (p : Index (blocksOf d block)) : Tensor block A :=
  fun q => if h : validCell d block p q then cells (fun a => ⟨original d block p q a, h a⟩)
    else padding

def split (d block : AxialExtent axes) (cells : Tensor d A) (padding : A) :
    Tensor (blocksOf d block) (Tensor block A) :=
  extract d block cells padding

def join (d block : AxialExtent axes) (tiles : Tensor (blocksOf d block) (Tensor block A)) :
    Tensor d A :=
  fun cell => tiles (blockIndex d block cell) (localIndex d block cell)

private theorem original_indices (d block : AxialExtent axes) (cell : Index d)
    (a : Fin (axes : ℕ)) :
    original d block (blockIndex d block cell) (localIndex d block cell) a = (cell a).val :=
  Nat.div_add_mod (cell a).val (block a : ℕ)

/-- The block split and its inverse recover every cell at every axis, even
for partial edge blocks. -/
theorem join_split (d block : AxialExtent axes) (cells : Tensor d A) (padding : A) :
    join d block (split d block cells padding) = cells := by
  funext cell
  have valid : validCell d block (blockIndex d block cell) (localIndex d block cell) := by
    intro a
    rw [original_indices]
    exact (cell a).isLt
  simp only [join, split, extract, dite_eq_left valid]
  congr 1
  funext a
  apply Fin.ext
  exact original_indices d block cell a

structure Layout (axes : ℕ+) where
  history : AxialExtent axes
  firstAxisForecast : ℕ+
  block : AxialExtent axes

def Layout.future (layout : Layout axes) : AxialExtent axes :=
  fun a => if a.val = 0 then layout.firstAxisForecast else layout.history a

def Layout.region (layout : Layout axes) : AxialExtent axes :=
  fun a =>
    let past := blocksOf layout.history layout.block a
    if a.val = 0 then past + blocksOf layout.future layout.block a else past

def Layout.futurePoint (layout : Layout axes)
    (i : Fin (gridVolume (blocksOf layout.future layout.block) : ℕ)) : AxialPoint axes :=
  let q := latticePoint (blocksOf layout.future layout.block) i
  Vector.ofFn fun a =>
    q.get a + if a.val = 0 then (blocksOf layout.history layout.block a : ℕ) else 0

private def volume : AxialExtent 3 := ![3, 4, 5]
private def patch : AxialExtent 3 := ![2, 3, 2]

example : (gridVolume (blocksOf volume patch) : ℕ) = 12 := by decide

example : (latticePoint (axes := 4) (fun _ => 2) 9).get 0 = 1 := by decide

example : (latticePoint (axes := 5) (fun _ => 2) 17).get 4 = 1 := by decide

end Transformer.Capri.ND
