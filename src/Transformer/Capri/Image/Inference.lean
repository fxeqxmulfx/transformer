module

public import Transformer.Capri.Image.Defs
public import Transformer.Capri.YaRN2D

/-!
# Re-encoded image rollout with YaRN on both axes and on the stream

Source for the closed loop: `evaluate` in `experiments/capri/src/engine/image_tiles.rs`
at 93a815ef. Inference now always reads the checkpoint through full 1D YaRN
for the stream and full axial YaRN for the local encoder and drawer.
The coefficient is 0.1 as in LeRoPE Appendix D.2, arXiv:2607.10134v1.
The stream extension uses the entire command document even at an early query.
-/

@[expose] public section

namespace Transformer.Capri.Image

structure TrainingExtents where
  stream : ℕ+
  tile : GridExtent

/-- Each generated tile adds a command and one latent to the prefix.
The final planning query has the same length as that complete stream. -/
def streamExtent {s : Shape} (commands : List (Token s)) : ℕ+ :=
  ⟨2 * commands.length + 1, by omega⟩

variable {s : Shape}

structure Rollout (s : Shape) (side : ℕ+) where
  tiles : List (Tile side)
  context : List (Row s ℝ)

/-- After drawing a tile, retain its pixels in the image and feed the
re-encoded drawn pixels into the stream. -/
noncomputable def drawStep (passes : MiddlePasses) (streamWeights tileWeights : Weights s)
    (ids : TileTokens s) (side : ℕ+) (state : Rollout s side) (command : Token s) :
    Rollout s side :=
  let prior := state.context ++ [embedRow streamWeights command]
  let h := planTile realOps passes streamWeights ids prior
  let square := drawTile passes tileWeights ids side h
  let feedback := encodeTile realOps passes tileWeights ids side square
  ⟨state.tiles ++ [square], prior ++ [pastTileRow streamWeights ids feedback]⟩

noncomputable def rolloutFromViews (passes : MiddlePasses) (streamWeights tileWeights : Weights s)
    (ids : TileTokens s) (side : ℕ+) (first : Tile side) (commands : List (Token s)) :
    Rollout s side :=
  let initial := encodeTile realOps passes tileWeights ids side first
  let start : Rollout s side := ⟨[first], [pastTileRow streamWeights ids initial]⟩
  commands.foldl (drawStep passes streamWeights tileWeights ids side) start

/-- Inference applies full YaRN to both views of the same learned checkpoint.
The local document extents are set by the tile side. -/
noncomputable def generate (w : Weights s) (ids : TileTokens s) (training : TrainingExtents)
    (side : ℕ+) (first : Tile side) (commands : List (Token s))
    (passes : MiddlePasses := 1) : Rollout s side :=
  let stream := yarnInferenceWeights training.stream (streamExtent commands) (1 / 10) w
  let tile := axialYarnInferenceWeights training.tile (fun _ => side) (1 / 10) w
  rolloutFromViews passes stream tile ids side first commands

/-- The closed image loop adds one tile and two stream rows per command. -/
theorem generate_lengths (w : Weights s) (ids : TileTokens s) (training : TrainingExtents)
    (side : ℕ+) (first : Tile side) (commands : List (Token s)) (passes : MiddlePasses) :
    (generate w ids training side first commands passes).tiles.length = commands.length + 1 ∧
      (generate w ids training side first commands passes).context.length =
        (streamExtent commands : ℕ) := by
  have lengths (a b : Weights s) (cmds : List (Token s)) (start : Rollout s side) :
      (cmds.foldl (drawStep passes a b ids side) start).tiles.length =
        start.tiles.length + cmds.length ∧
      (cmds.foldl (drawStep passes a b ids side) start).context.length =
        start.context.length + 2 * cmds.length := by
    induction cmds generalizing start with
    | nil => simp
    | cons command rest ih =>
      simp only [List.foldl_cons, List.length_cons]
      rcases ih (drawStep passes a b ids side start command) with ⟨ht, hc⟩
      constructor
      · rw [ht]
        simp only [drawStep, List.length_append, List.length_cons, List.length_nil]
        omega
      · rw [hc]
        simp only [drawStep, List.length_append, List.length_cons, List.length_nil]
        omega
  let stream := yarnInferenceWeights training.stream (streamExtent commands) (1 / 10) w
  let tile := axialYarnInferenceWeights training.tile (fun _ => side) (1 / 10) w
  let start : Rollout s side :=
    ⟨[first], [pastTileRow stream ids (encodeTile realOps passes tile ids side first)]⟩
  rcases lengths stream tile commands start with ⟨ht, hc⟩
  constructor
  · change (commands.foldl (drawStep passes stream tile ids side) start).tiles.length = _
    rw [ht]
    simp [start, Nat.add_comm]
  · change (commands.foldl (drawStep passes stream tile ids side) start).context.length =
      2 * commands.length + 1
    rw [hc]
    simp [start, Nat.add_comm]

/-- Inside both training windows, the always-applied YaRN views reduce to
the same checkpoint for every call in the rollout. -/
theorem generate_of_le (w : Weights s) (ids : TileTokens s) (training : TrainingExtents)
    (side : ℕ+) (first : Tile side) (commands : List (Token s)) (passes : MiddlePasses)
    (hs : (streamExtent commands : ℕ) ≤ (training.stream : ℕ))
    (ht : ∀ a, (side : ℕ) ≤ (training.tile a : ℕ)) :
    generate w ids training side first commands passes =
      rolloutFromViews passes w w ids side first commands := by
  unfold generate
  rw [yarnInferenceWeights_of_le _ _ _ _ hs, axialYarnInferenceWeights_of_le _ _ _ _ ht]

private def toy : Shape := ⟨10, 1, 16, 2, 7, none⟩

private def binaryTokens : TileTokens toy :=
  ⟨fun b => if b then 1 else 0, 5, 6, 7, 8, 9⟩

private def training : TrainingExtents := ⟨7, fun _ => 2⟩

example (w : Weights toy) (first : Tile 2) :
    generate w binaryTokens training 2 first [2, 3, 4] =
      rolloutFromViews 1 w w binaryTokens 2 first [2, 3, 4] :=
  generate_of_le w binaryTokens training 2 first [2, 3, 4] 1
    (by decide) (fun _ => Nat.le_refl 2)

end Transformer.Capri.Image
