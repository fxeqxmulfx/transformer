module

public import Transformer.CapriCenti.Input
public import Transformer.Capri.ND.Inference

/-!
# Capri-Centi block encoding, planning and local readout

Port of the three shared-weight calls in `Capri.ND.Inference` to the
Centi stack. Tile summaries use row RMSNorm. The local decoder receives
the raw final row of the regional planner. Every classifier uses the raw
final hidden row and the normalized tied table, following Capri-Norm mask 675 (bit 64 off).
Markers occupy sequence rows, including for the zero-based SSMax factor.
-/

@[expose] public section

namespace Transformer.CapriCenti

open Capri
open CapriMilli.V1 (embeddingRow)
open Landscape.Neural (rmsNorm)

variable {s : Shape} {axes : ℕ+}

/-- One typed stream, axial LeRoPE. Bands 2k and 2k+1 use the same base
angular frequency, with separate learned offsets for y and x. -/
noncomputable def pairedBaseFrequency (s : Shape) (j : Band s) : ℝ :=
  (10000 : ℝ) ^ (-(4 * ((j.val / 2 : ℕ) : ℝ)) / s.headWidth)

/-- One typed stream, axial LeRoPE. The two bands of every complete y/x pair
give equal phase increments for a unit step at zero learned offset. -/
theorem pairedBaseFrequency_eq (s : Shape) (k : Fin ((s.bands : ℕ) / 2)) :
    pairedBaseFrequency s ⟨2 * k.val, by omega⟩ =
      pairedBaseFrequency s ⟨2 * k.val + 1, by omega⟩ := by
  have h : 2 * k.val / 2 = (2 * k.val + 1) / 2 := by omega
  simp only [pairedBaseFrequency, h]

/-- Run Centi on row embeddings up to and including the query at n.
The axial point and the causal row can vary independently. -/
noncomputable def lastHiddenWith (base : Band s → ℝ) (qkε scoreε : ℝ) (stack : StackConfig) (w : Weights s) (n : ℕ)
    (point : ℕ → AxialPoint axes) (input : ℕ → Row s ℝ) : Row s ℝ :=
  let position (i : Fin (n + 1)) (j : Band s) : ℝ := (point i.val).get (axialBandAxis axes j)
  ringStack stack.turns (CapriMilli.V1.blockAtWithGain (document := ⟨n + 1, Nat.succ_pos n⟩) (stack.gamma s) base qkε scoreε position w)
    (fun i => input i.val) (Fin.last n)

/-- The isolated SUMMARY profiles use the original Milli v1 attention denominators. -/
noncomputable abbrev lastHidden := @lastHiddenWith s axes (baseFrequency s) qkEps (1 / 100000000)

/-- Read the summary marker after every token of the padded block. -/
noncomputable def encodeBlock (stack : StackConfig) (w : Weights s) (ids : Grid.Tokens s)
    (block : AxialExtent axes) (data : ND.Tensor block (Token s)) : Row s ℝ :=
  let input := ND.Input.ofTensor block data
  let volume := (gridVolume block : ℕ)
  let point := fun i => rasterPoint block (if i < volume then i else 0)
  -- The historical isolated division profile uses the RMS-normalized SUMMARY row.
  embeddingRow w ids.pastPatch + rmsNorm rowEps (lastHidden stack w volume point
    (fun i => embeddingRow w (input.tokenAt ids.summary i)))

/-- Capri-Centi WIP, regional query. Append NEXT at the supplied axial point
and take the last stack row, as in the Milli v1 readout. -/
noncomputable def regionalHidden {B : Type} (stack : StackConfig) (w : Weights s)
    (ids : Grid.Tokens s) (past : List (AxialPoint axes × B)) (read : B → Row s ℝ)
    (query : AxialPoint axes) : Row s ℝ :=
  let point := fun i => (past[i]?.map Prod.fst).getD query
  let input := fun i => (past[i]?.map (fun entry => read entry.2)).getD (embeddingRow w ids.nextPatch)
  lastHidden stack w past.length point input

/-- Capri-Centi WIP, tile planner. The conditioning latent is the final
regional NEXT row at the target tile's coordinate. -/
noncomputable abbrev planBlock {B : Type} (stack : StackConfig) (w : Weights s)
    (ids : Grid.Tokens s) (past : List (AxialPoint axes × B)) (read : B → Row s ℝ)
    (query : AxialPoint axes) : Row s ℝ :=
  regionalHidden stack w ids past read query

/-- Normalization order, Part 1, steps 7–8 (mask 675), as in Milli v1:
score a candidate by the raw hidden row and its normalized tied embedding. -/
noncomputable def tiedLogit (w : Weights s) (hidden : Row s ℝ) (q : Token s) : ℝ :=
  dot realOps hidden (embeddingRow w q)

/-- Normalization order, Part 1, step 7: scaling the final state scales
every candidate logit by the same factor before softmax. -/
theorem tiedLogit_scale (w : Weights s) (h : Row s ℝ) (c : ℝ) (q : Token s) :
    tiedLogit w (fun j => c * h j) q = c * tiedLogit w h q := by
  simp only [tiedLogit, dot, realOps, Finset.mul_sum, mul_assoc]

/-- Pre-encoding the context as in rollout or encoding its blocks on lookup
as in teacher forcing gives the same regional query result. -/
theorem planBlock_encoded {B : Type} (stack : StackConfig) (w : Weights s)
    (ids : Grid.Tokens s) (past : List (AxialPoint axes × B)) (read : B → Row s ℝ)
    (query : AxialPoint axes) :
    planBlock stack w ids (past.map (fun e => (e.1, read e.2))) id query =
      planBlock stack w ids past read query := by
  simp [planBlock, regionalHidden, Option.map_map, Function.comp_def]

/-- Given the already emitted cells, predict the next cell. The latent and
cell-start marker occupy the first two rows. In both generation and training
the query uses the coordinate of the cell to be predicted. -/
noncomputable def cellLogits (stack : StackConfig) (w : Weights s) (ids : Grid.Tokens s)
    (block : AxialExtent axes) (latent : Row s ℝ) (prior : List (Token s)) : Token s → ℝ :=
  let input : ℕ → Row s ℝ
    | 0 => embeddingRow w ids.drawLatent + latent
    | 1 => embeddingRow w ids.cellStart
    | k + 2 => embeddingRow w (prior[k]?.getD ids.padding)
  let row := lastHidden stack w (prior.length + 1) (fun i => rasterPoint block (i - 1)) input
  tiedLogit w row

abbrev BlockNumber (layout : ND.Layout axes) :=
  Fin (gridVolume (ND.blocksOf layout.future layout.block) : ℕ)

abbrev LocatedBlock (s : Shape) {axes : ℕ+} (block : AxialExtent axes) :=
  AxialPoint axes × ND.Tensor block (Token s)

/-- Tile the observed and forecast parts separately at their shared time boundary. -/
def historyBlocks (layout : ND.Layout axes) (history : ND.Tensor layout.history (Token s))
    (padding : Token s) : List (LocatedBlock s layout.block) :=
  let extent := ND.blocksOf layout.history layout.block
  let tiles := ND.split layout.history layout.block history padding
  List.ofFn fun i : Fin (gridVolume extent : ℕ) =>
    (rasterPoint extent i.val, tiles ((ND.ordinal extent).symm i))

def forecastBlock (layout : ND.Layout axes) (future : ND.Tensor layout.future (Token s))
    (padding : Token s) (i : BlockNumber layout) : LocatedBlock s layout.block :=
  (layout.futurePoint i, ND.split layout.future layout.block future padding
    ((ND.ordinal (ND.blocksOf layout.future layout.block)).symm i))

/-- Use the true prefix through row i-1 and reserve the target at i for loss. -/
def cellPrefix (block : AxialExtent axes) (data : ND.Tensor block (Token s))
    (i : Fin (gridVolume block : ℕ)) : List (Token s) :=
  List.ofFn fun k : Fin i.val => (ND.Input.ofTensor block data).tokens (k.castLT (k.isLt.trans i.isLt))

/-- Capri-Centi local teacher forcing. Any two tensors agreeing strictly
before a query yield identical next-cell distributions at a fixed latent. -/
theorem cellLogits_prefix (stack : StackConfig) (w : Weights s) (ids : Grid.Tokens s)
    (block : AxialExtent axes) (latent : Row s ℝ) (x y : ND.Tensor block (Token s))
    (i : Fin (gridVolume block : ℕ)) (h : ∀ q, ND.ordinal block q < i → x q = y q) :
    cellLogits stack w ids block latent (cellPrefix block x i) =
      cellLogits stack w ids block latent (cellPrefix block y i) := by
  apply congrArg (cellLogits stack w ids block latent)
  unfold cellPrefix
  congr 1
  funext k
  apply h
  change (ND.ordinal block) ((ND.ordinal block).symm (k.castLT (k.isLt.trans i.isLt))) < i
  rw [(ND.ordinal block).apply_symm_apply]
  exact k.isLt

example (stack : StackConfig) (w : Weights s) (ids : Grid.Tokens s)
    (block : AxialExtent axes) (latent : Row s ℝ) (x y : ND.Tensor block (Token s)) :
    cellLogits stack w ids block latent (cellPrefix block x 0) =
      cellLogits stack w ids block latent (cellPrefix block y 0) :=
  cellLogits_prefix _ _ _ _ _ _ _ _ (fun _ h => (Nat.not_lt_zero _ h).elim)

end Transformer.CapriCenti
