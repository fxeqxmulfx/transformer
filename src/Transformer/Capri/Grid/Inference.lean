module

public import Transformer.Capri.Grid.Basic

/-!
# Forecast by drawing and re-encoding token grid patches

Partition the observed history and the forecast rectangle separately at
their shared time boundary. Compress each observed patch once. Predict
patches in raster order with the global 2D LeRoPE coordinates, then draw
their cells autoregressively and re-encode them into the same context.
Both scales use full YaRN from LeRoPE Appendix D.2, arXiv:2607.10134v1,
with the axial extension in `Transformer.Capri.YaRN2D`.
-/

@[expose] public section

namespace Transformer.Capri.Grid

structure TrainingExtents where
  region : GridExtent
  patch : GridExtent

variable {s : Shape}

structure Rollout (s : Shape) (side : ℕ+) where
  generated : List (Patch side (Token s))
  context : List (Row s ℝ)

noncomputable def drawStep (passes : MiddlePasses) (regionWeights patchWeights : Weights s)
    (ids : Tokens s) (d : Size) (side : ℕ+) (state : Rollout s side) (tile : ℕ) : Rollout s side :=
  let latent := planPatch realOps passes regionWeights ids (d.patched side).columns state.context
  let drawn := drawPatch passes patchWeights ids d side tile latent
  let feedback := patchRow realOps passes regionWeights patchWeights ids side drawn
  ⟨state.generated ++ [drawn], state.context ++ [feedback]⟩

noncomputable def rolloutFromViews (passes : MiddlePasses) (regionWeights patchWeights : Weights s)
    (ids : Tokens s) (layout : Layout) (side : ℕ+) (history : Cells layout.history (Token s)) :
    Rollout s side :=
  let context := (split history ids.padding side).map
    (patchRow realOps passes regionWeights patchWeights ids side)
  (List.range (layout.future.patched side).area).foldl
    (drawStep passes regionWeights patchWeights ids layout.future side) ⟨[], context⟩

/-- The blockwise inference path for a rectangular token grid. The default
side is 16 cells. The full document extent stays fixed for the upper call
throughout rollout, including the as-yet-unpredicted patch positions. -/
noncomputable def rollout (w : Weights s) (ids : Tokens s) (training : TrainingExtents)
    (layout : Layout) (history : Cells layout.history (Token s))
    (side : ℕ+ := 16) (passes : MiddlePasses := trainedPasses) : Rollout s side :=
  let region := axialYarnInferenceWeights training.region (layout.region side).extent (1 / 10) w
  let patch := axialYarnInferenceWeights training.patch (fun _ => side) (1 / 10) w
  rolloutFromViews passes region patch ids layout side history

/-- Forecast the requested lower rectangle and crop any padded cells. This
entry point accepts table values and image pixels as the same token grid. -/
noncomputable def generate (w : Weights s) (ids : Tokens s) (training : TrainingExtents)
    (layout : Layout) (history : Cells layout.history (Token s))
    (side : ℕ+ := 16) (passes : MiddlePasses := trainedPasses) : Cells layout.future (Token s) :=
  assemble layout.future ids.padding side (rollout w ids training layout history side passes).generated

private theorem fold_draw_lengths (passes : MiddlePasses) (region patch : Weights s)
    (ids : Tokens s) (d : Size) (side : ℕ+) (tiles : List ℕ) (start : Rollout s side) :
    (tiles.foldl (drawStep passes region patch ids d side) start).generated.length =
      start.generated.length + tiles.length ∧
    (tiles.foldl (drawStep passes region patch ids d side) start).context.length =
      start.context.length + tiles.length := by
  induction tiles generalizing start with
  | nil => simp
  | cons i rest ih =>
    simp only [List.foldl_cons, List.length_cons, (ih _).1, (ih _).2, drawStep,
      List.length_append, List.length_cons, List.length_nil]
    omega

/-- One vector per observed or drawn patch is retained in the upper context.
The returned patch list contains just the newly generated portion. -/
theorem rollout_lengths (w : Weights s) (ids : Tokens s) (training : TrainingExtents)
    (layout : Layout) (history : Cells layout.history (Token s)) (side : ℕ+) (passes : MiddlePasses) :
    (rollout w ids training layout history side passes).generated.length =
      (layout.future.patched side).area ∧
    (rollout w ids training layout history side passes).context.length =
      (layout.history.patched side).area + (layout.future.patched side).area := by
  let region := axialYarnInferenceWeights training.region (layout.region side).extent (1 / 10) w
  let patch := axialYarnInferenceWeights training.patch (fun _ => side) (1 / 10) w
  let context := (split history ids.padding side).map (patchRow realOps passes region patch ids side)
  have lengths := fold_draw_lengths passes region patch ids layout.future side
    (List.range (layout.future.patched side).area) ⟨[], context⟩
  simpa [rollout, rolloutFromViews, region, patch, context, split_length] using lengths

/-- Full axial YaRN is the identity when both views fit their respective
training grids. -/
theorem rollout_of_le (w : Weights s) (ids : Tokens s) (training : TrainingExtents)
    (layout : Layout) (history : Cells layout.history (Token s)) (side : ℕ+) (passes : MiddlePasses)
    (hr : ∀ a, ((layout.region side).extent a : ℕ) ≤ (training.region a : ℕ))
    (hp : ∀ a, (side : ℕ) ≤ (training.patch a : ℕ)) :
    rollout w ids training layout history side passes =
      rolloutFromViews passes w w ids layout side history := by
  unfold rollout
  rw [axialYarnInferenceWeights_of_le _ _ _ _ hr, axialYarnInferenceWeights_of_le _ _ _ _ hp]

private def toy : Shape := ⟨10, 1, 16, 2, 8, none⟩
private def tokens : Tokens toy := ⟨4, 5, 6, 7, 8, 9, 0, [1, 2, 3]⟩
private def small : Layout := ⟨⟨3, 4⟩, 1⟩
private def training : TrainingExtents := ⟨(⟨3, 2⟩ : Size).extent, fun _ => 2⟩

example (w : Weights toy) (history : Cells small.history (Token toy)) :
    rollout w tokens training small history 2 1 = rolloutFromViews 1 w w tokens small 2 history :=
  rollout_of_le w tokens training small history 2 1
    (by intro a; fin_cases a <;> decide) (fun _ => Nat.le_refl 2)

example (w : Weights toy) (history : Cells small.history (Token toy)) :
    (rollout w tokens training small history 2 1).generated.length = 2 ∧
    (rollout w tokens training small history 2 1).context.length = 6 :=
  rollout_lengths w tokens training small history 2 1

private def large : Layout := ⟨⟨1024, 1024⟩, 1⟩

example (w : Weights toy) (history : Cells large.history (Token toy)) :
    (rollout w tokens training large history).generated.length = 64 ∧
    (rollout w tokens training large history).context.length = 4160 :=
  rollout_lengths w tokens training large history 16 trainedPasses

example (w : Weights toy) (history : Cells ⟨1, 3⟩ (Token toy)) :
    generate w { tokens with firstCell := 3, otherCells := [] } training ⟨⟨1, 3⟩, 1⟩ history 2 1
      0 2 = 3 := by
  rfl

end Transformer.Capri.Grid
