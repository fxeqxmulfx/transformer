module

public import Transformer.Capri.DiffCapri.Reuse
public import Transformer.Capri.Grid.Inference

/-!
# DiffCapri forecasting

Encode seasonal history as cycle-by-phase patches. The planner uses the
linear or axial geometry from `engine/diffcapri/calls.rs` and the full
YaRN view when the context grows (LeRoPE Appendix D.2, arXiv:2607.10134v1).
Each query draws the next strip of the first future cycle. Package it as
a padded tile and encode it with the same Capri stack before the next
query. The local calls use the trained patch geometry.
-/

@[expose] public section

namespace Transformer.Capri.DiffCapri

variable {s : Shape}

inductive Geometry where
  | linear
  | axial

structure ForecastLayout where
  history : Grid.Size
  horizon : ℕ+
  periodFits : (horizon : ℕ) ≤ (history.columns : ℕ)
  side : ℕ+ := 16

def ForecastLayout.grid (layout : ForecastLayout) : Grid.Layout := ⟨layout.history, 1⟩

structure TrainingExtents where
  linear : ℕ+
  axial : GridExtent

noncomputable def planStrip (w : Weights s) (ids : Grid.Tokens s) (training : TrainingExtents)
    (layout : ForecastLayout) (geometry : Geometry) (passes : MiddlePasses)
    (prior : List (Row s ℝ)) : Row s ℝ :=
  match geometry with
  | .linear =>
    let view := yarnInferenceWeights training.linear ⟨prior.length + 1, Nat.succ_pos _⟩ (1 / 10) w
    summaryRow realOps .leRoPE passes view
      (fun i => prior[i]?.getD (embedRow w ids.nextPatch)) prior.length
  | .axial =>
    let region := layout.grid.region layout.side
    let view := axialYarnInferenceWeights training.axial region.extent (1 / 10) w
    Grid.planPatch realOps passes view ids region.columns prior

noncomputable def bestStep (codec : Codec s) (z : Token s → ℝ) : Fin (codec.vocab : ℕ) := by
  classical
  exact (List.finRange (codec.vocab : ℕ)).foldl
    (fun best q => if z (codec.token best) < z (codec.token q) then q else best) ⟨0, codec.vocab.pos⟩

noncomputable def drawStrip (codec : Codec s) (w : Weights s) (ids : Grid.Tokens s)
    (side : ℕ+) (passes : MiddlePasses) (latent : Row s ℝ) : ℕ → List (Fin (codec.vocab : ℕ))
  | 0 => []
  | n + 1 =>
    let prior := drawStrip codec w ids side passes latent n
    let z := Grid.drawLogits realOps passes w ids side latent (prior.map codec.token) n
    prior ++ [bestStep codec z]

theorem drawStrip_length (codec : Codec s) (w : Weights s) (ids : Grid.Tokens s)
    (side : ℕ+) (passes : MiddlePasses) (latent : Row s ℝ) (n : ℕ) :
    (drawStrip codec w ids side passes latent n).length = n := by
  induction n with
  | zero => rfl
  | succ n ih => simp [drawStrip, ih]

def stripPatch (codec : Codec s) (ids : Grid.Tokens s) (side : ℕ+)
    (strip : List (Fin (codec.vocab : ℕ))) : Grid.Patch side (Token s) :=
  fun i => (strip[i.val]?.map codec.token).getD ids.padding

noncomputable def forecastFromContext (codec : Codec s) (w : Weights s) (ids : Grid.Tokens s)
    (training : TrainingExtents) (layout : ForecastLayout) (geometry : Geometry)
    (passes : MiddlePasses) (prior : List (Row s ℝ)) (remaining : ℕ) : List (Fin (codec.vocab : ℕ)) :=
  if remaining = 0 then [] else
    let latent := planStrip w ids training layout geometry passes prior
    let drawn := drawStrip codec w ids layout.side passes latent (min layout.side remaining)
    let feedback := Grid.patchRow realOps passes w w ids layout.side (stripPatch codec ids layout.side drawn)
    drawn ++ forecastFromContext codec w ids training layout geometry passes (prior ++ [feedback])
      (remaining - (layout.side : ℕ))
termination_by remaining
decreasing_by have := layout.side.pos; omega

theorem forecastFromContext_length (codec : Codec s) (w : Weights s) (ids : Grid.Tokens s)
    (training : TrainingExtents) (layout : ForecastLayout) (geometry : Geometry)
    (passes : MiddlePasses) (prior : List (Row s ℝ)) (remaining : ℕ) :
    (forecastFromContext codec w ids training layout geometry passes prior remaining).length = remaining := by
  rw [forecastFromContext]
  split
  · rename_i zero
    simp [zero]
  · rw [List.length_append, drawStrip_length, forecastFromContext_length]
    omega
termination_by remaining
decreasing_by have := layout.side.pos; omega

/-- Forecast raw scalar levels with the same grid, weights and vocabulary
across the history and both decoder scales. -/
noncomputable def forecast (codec : Codec s) (w : Weights s) (ids : Grid.Tokens s)
    (training : TrainingExtents) (layout : ForecastLayout) (geometry : Geometry)
    (raw : Fin (layout.history.area + 1) → ℝ) (passes : MiddlePasses := trainedPasses) : List ℝ :=
  let tiles := Grid.split (historyCells codec layout.history raw) ids.padding layout.side
  let prior := tiles.map (Grid.patchRow realOps passes w w ids layout.side)
  reconstruct codec raw (forecastFromContext codec w ids training layout geometry passes prior layout.horizon)

noncomputable def forecastCached (codec : Codec s) (w : Weights s) (ids : Grid.Tokens s)
    (training : TrainingExtents) (layout : ForecastLayout) (geometry : Geometry)
    (raw : Fin (layout.history.area + 1) → ℝ)
    (bank : PatchBank (Grid.Patch layout.side (Token s)) (layout.history.patched layout.side).area)
    (passes : MiddlePasses := trainedPasses) : List ℝ :=
  let prior := bank.encode (Grid.patchRow realOps passes w w ids layout.side)
  reconstruct codec raw (forecastFromContext codec w ids training layout geometry passes prior layout.horizon)

theorem forecast_length (codec : Codec s) (w : Weights s) (ids : Grid.Tokens s)
    (training : TrainingExtents) (layout : ForecastLayout) (geometry : Geometry)
    (raw : Fin (layout.history.area + 1) → ℝ) (passes : MiddlePasses) :
    (forecast codec w ids training layout geometry raw passes).length = (layout.horizon : ℕ) := by
  rw [forecast, reconstruct_length, forecastFromContext_length]

/-- A dictionary containing the original tiles in their original order
gives the same whole decoded forecast as separately encoding every tile. -/
theorem forecastCached_eq (codec : Codec s) (w : Weights s) (ids : Grid.Tokens s)
    (training : TrainingExtents) (layout : ForecastLayout) (geometry : Geometry)
    (raw : Fin (layout.history.area + 1) → ℝ)
    (bank : PatchBank (Grid.Patch layout.side (Token s)) (layout.history.patched layout.side).area)
    (passes : MiddlePasses)
    (h : bank.expanded = Grid.split (historyCells codec layout.history raw) ids.padding layout.side) :
    forecastCached codec w ids training layout geometry raw bank passes =
      forecast codec w ids training layout geometry raw passes := by
  rw [forecastCached, bank.encode_expanded, h, forecast]

private def toy : Shape := ⟨10, 1, 16, 2, 8, none⟩
private def codec : Codec toy := ⟨⟨.lgt, 1, 1, 0⟩, 4, by decide⟩
private def ids : Grid.Tokens toy := ⟨4, 5, 6, 7, 8, 9, 0, [1, 2, 3]⟩
private def layout : ForecastLayout := ⟨⟨2, 2⟩, 2, by decide, 2⟩
private def training : TrainingExtents := ⟨2, (⟨2, 1⟩ : Grid.Size).extent⟩

example (w : Weights toy) : (forecast codec w ids training layout .axial (fun _ => 0) 1).length = 2 :=
  forecast_length codec w ids training layout .axial (fun _ => 0) 1

private noncomputable def bank : PatchBank (Grid.Patch layout.side (Token toy))
    (layout.history.patched layout.side).area :=
  ⟨1, fun _ => Grid.extractPatch (historyCells codec layout.history (fun _ => 0)) ids.padding layout.side 0,
    fun _ => 0⟩

example (w : Weights toy) : forecastCached codec w ids training layout .linear (fun _ => 0) bank 1 =
    forecast codec w ids training layout .linear (fun _ => 0) 1 :=
  forecastCached_eq codec w ids training layout .linear (fun _ => 0) bank 1 rfl

end Transformer.Capri.DiffCapri
