module

public import Transformer.CapriCenti.Blocks
public import Transformer.Landscape.Neural.Loss

/-!
# Teacher-forced ND block loss for Capri-Centi

Generalizes `Capri.Grid.Training` to arbitrary positive rank and rectangular
blocks. The upper context contains the observed blocks and the earlier true
forecast blocks. The lower prefix contains the earlier true cells of the
current padded block. The outer sum runs directly over real forecast cells.
-/

@[expose] public section

namespace Transformer.CapriCenti

open Capri

variable {s : Shape} {axes : ℕ+}

structure Example (s : Shape) {axes : ℕ+} (layout : ND.Layout axes) where
  history : ND.Tensor layout.history (Token s)
  future : ND.Tensor layout.future (Token s)

/-- At block i, teacher forcing has observed the history and precisely the i
preceding forecast blocks. Each will go through the shared block encoder. -/
def teacherPast (layout : ND.Layout axes) (ex : Example s layout) (padding : Token s)
    (i : BlockNumber layout) : List (LocatedBlock s layout.block) :=
  historyBlocks layout ex.history padding ++ List.ofFn fun k : Fin i.val =>
    forecastBlock layout ex.future padding (k.castLT (k.isLt.trans i.isLt))

/-- Ground-truth block feedback follows the same raster order as free rollout. -/
theorem teacherPast_succ (layout : ND.Layout axes) (ex : Example s layout) (padding : Token s)
    (i : BlockNumber layout) (h : i.val + 1 < (gridVolume (ND.blocksOf layout.future layout.block) : ℕ)) :
    teacherPast layout ex padding ⟨i.val + 1, h⟩ =
      teacherPast layout ex padding i ++ [forecastBlock layout ex.future padding i] := by
  unfold teacherPast
  rw [List.ofFn_succ', List.concat_eq_append, List.append_assoc]
  rfl

/-- Logits at one physical forecast cell. The regional query uses the block
position and the local query sees only the strict raster prefix. -/
noncomputable def teacherLogits (passes : MiddlePasses) (w : Weights s) (ids : Grid.Tokens s)
    (layout : ND.Layout axes) (ex : Example s layout) (cell : ND.Index layout.future) : Token s → ℝ :=
  let p := ND.blockIndex layout.future layout.block cell
  let i := ND.ordinal _ p
  let target := forecastBlock layout ex.future ids.padding i
  let latent := planBlock passes w ids (teacherPast layout ex ids.padding i)
    (encodeBlock passes w ids layout.block) target.1
  let j := ND.ordinal layout.block (ND.localIndex layout.future layout.block cell)
  cellLogits passes w ids layout.block latent (cellPrefix layout.block target.2 j)

/-- Teacher logits use the block raster first and the cell raster second.
With equal histories, earlier blocks and earlier cells of this block suffice. -/
theorem teacherLogits_agree (passes : MiddlePasses) (w : Weights s) (ids : Grid.Tokens s)
    (layout : ND.Layout axes) (x y : Example s layout) (cell : ND.Index layout.future)
    (history : x.history = y.history) :
    let i := ND.ordinal _ (ND.blockIndex layout.future layout.block cell)
    let j := ND.ordinal _ (ND.localIndex layout.future layout.block cell)
    let tile := fun (ex : Example s layout) k => forecastBlock layout ex.future ids.padding k
    (∀ k < i, tile x k = tile y k) →
    (∀ q, ND.ordinal layout.block q < j → (tile x i).2 q = (tile y i).2 q) →
    teacherLogits passes w ids layout x cell = teacherLogits passes w ids layout y cell := by
  intro i j tile earlier localCells
  have past : teacherPast layout x ids.padding i = teacherPast layout y ids.padding i := by
    unfold teacherPast
    rw [history]
    congr 1
    apply congrArg List.ofFn
    funext k
    exact earlier _ k.isLt
  unfold teacherLogits
  dsimp only
  rw [past]
  exact cellLogits_prefix passes w ids layout.block _ _ _ j localCells

/-- One full-vocabulary cross-entropy for each physical forecast cell. Edge
padding participates in the causal input but contributes no target terms. -/
noncomputable def exampleLoss (passes : MiddlePasses) (w : Weights s) (ids : Grid.Tokens s)
    (layout : ND.Layout axes) (ex : Example s layout) : ℝ :=
  ∑ cell : ND.Index layout.future,
    Landscape.Neural.crossEntropy (teacherLogits passes w ids layout ex cell) (ex.future cell)

/-- Mean loss over every real cell of every example, for a common batch layout. -/
noncomputable def objective (passes : MiddlePasses) (w : Weights s) (ids : Grid.Tokens s)
    (layout : ND.Layout axes) (batch : List (Example s layout)) : ℝ :=
  (batch.map (exampleLoss passes w ids layout)).sum / (batch.length * (gridVolume layout.future : ℕ) : ℕ)

/-- A zero tied table gives a uniform readout at every real target. The
total is the physical volume times log vocabulary size even for partial tiles. -/
theorem exampleLoss_zero (passes : MiddlePasses) (ids : Grid.Tokens s) (layout : ND.Layout axes)
    (ex : Example s layout) : exampleLoss passes 0 ids layout ex =
      (gridVolume layout.future : ℕ) * Real.log (s.vocab : ℕ) := by
  have uniform (cell : ND.Index layout.future) (q : Token s) :
      teacherLogits passes 0 ids layout ex cell q = 0 := by
    simp [teacherLogits, cellLogits, tiedLogit, dot, realOps, CapriMilli.V1.embeddingRow, embedRow,
      Landscape.Neural.rmsNorm]
  have count : Fintype.card (ND.Index layout.future) = (gridVolume layout.future : ℕ) :=
    (Fintype.card_congr (ND.ordinal layout.future)).trans (Fintype.card_fin _)
  simp [exampleLoss, Landscape.Neural.crossEntropy, uniform, count, nsmul_eq_mul]

private def exampleLayout : ND.Layout 3 := ⟨![2, 3, 1], 3, ![2, 2, 1]⟩

example (ex : Example s exampleLayout) (pad : Token s) :
    teacherPast exampleLayout ex pad 1 =
      teacherPast exampleLayout ex pad 0 ++ [forecastBlock exampleLayout ex.future pad 0] :=
  teacherPast_succ exampleLayout ex pad 0 (by decide)

-- Four 2-by-2-by-1 forecast blocks supply nine real target cells.
example (ex : Example s exampleLayout) (ids : Grid.Tokens s) :
    exampleLoss 1 0 ids exampleLayout ex = 9 * Real.log (s.vocab : ℕ) :=
  exampleLoss_zero 1 ids exampleLayout ex

-- Before the very first forecast cell, two completely different futures are admissible.
example (w : Weights s) (ids : Grid.Tokens s) (history : ND.Tensor exampleLayout.history (Token s))
    (u v : Token s) :
    teacherLogits 1 w ids exampleLayout ⟨history, fun _ => u⟩ ((ND.ordinal _).symm 0) =
      teacherLogits 1 w ids exampleLayout ⟨history, fun _ => v⟩ ((ND.ordinal _).symm 0) := by
  apply teacherLogits_agree _ _ _ _ _ _ _ rfl
  · intro k h
    exact (Nat.not_lt_zero k.val h).elim
  · intro q h
    exact (Nat.not_lt_zero (ND.ordinal exampleLayout.block q).val h).elim

end Transformer.CapriCenti
