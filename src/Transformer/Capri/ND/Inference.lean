module

public import Transformer.Capri.ND.Tiling
public import Transformer.Capri.Grid.Basic

/-!
# Full blockwise generation in N dimensions

Use the same shared encoder, planner, drawer and feedback as
`Capri.Grid.Inference`. Both scales use the axial YaRN recipe of
`Capri.AxialND` (LeRoPE Appendix D.2, arXiv:2607.10134v1).
The output covers a continuation along the first axis. The exact
position and fill of a partial block follow `Capri.ND.Tiling`.
-/

@[expose] public section

namespace Transformer.Capri.ND

variable {s : Shape} {axes : ℕ+}

structure TrainingExtents (axes : ℕ+) where
  region : AxialExtent axes
  block : AxialExtent axes

structure Rollout (s : Shape) (axes : ℕ+) (block : AxialExtent axes) where
  generated : List (Tensor block (Token s))
  context : List (AxialPoint axes × Row s ℝ)

noncomputable def encodeBlock (w : Weights s) (ids : Grid.Tokens s)
    (training block : AxialExtent axes) (passes : MiddlePasses)
    (data : Tensor block (Token s)) : Row s ℝ :=
  let input : Input s axes := ⟨block, fun i => data ((ordinal block).symm i)⟩
  embedRow w ids.pastPatch + input.summarize w training ids.summary passes

noncomputable def drawBlock (w : Weights s) (ids : Grid.Tokens s) (training d block : AxialExtent axes)
    (passes : MiddlePasses) (p : Index (blocksOf d block)) (latent : Row s ℝ) :
    Tensor block (Token s) := by
  classical
  let view := axialYarnWeights training block (1 / 10) w
  let mode : Position := .leRoPEND axes (rasterPoint block 0 :: rasterPoints block)
  let pick := fun (i : ℕ) (z : Token s → ℝ) =>
    if h : i < (gridVolume block : ℕ) then
      if validCell d block p ((ordinal block).symm ⟨i, h⟩) then Grid.chooseCell ids z else ids.padding
    else ids.padding
  let values := drawPrefixIndexed view mode ⟨ids.drawLatent, ids.cellStart⟩
    latent id pick passes (gridVolume block : ℕ)
  exact fun q => values[(ordinal block q).val]'(by
    rw [drawPrefixIndexed_length]
    exact (ordinal block q).isLt)

noncomputable def planBlock (w : Weights s) (ids : Grid.Tokens s)
    (training document : AxialExtent axes) (passes : MiddlePasses)
    (context : List (AxialPoint axes × Row s ℝ)) (query : AxialPoint axes) : Row s ℝ :=
  let mode : Position := .leRoPEND axes (context.map Prod.fst ++ [query])
  let view := axialYarnWeights training document (1 / 10) w
  summaryRow realOps mode passes view
    (fun i => (context[i]?.map Prod.snd).getD (embedRow w ids.nextPatch)) context.length

noncomputable def drawStep (w : Weights s) (ids : Grid.Tokens s) (training : TrainingExtents axes)
    (layout : Layout axes) (passes : MiddlePasses) (state : Rollout s axes layout.block)
    (i : Fin (gridVolume (blocksOf layout.future layout.block) : ℕ)) : Rollout s axes layout.block :=
  let point := layout.futurePoint i
  let latent := planBlock w ids training.region layout.region passes state.context point
  let data := drawBlock w ids training.block layout.future layout.block passes
    ((ordinal (blocksOf layout.future layout.block)).symm i) latent
  let feedback := encodeBlock w ids training.block layout.block passes data
  ⟨state.generated ++ [data], state.context ++ [(point, feedback)]⟩

noncomputable def initialContext (w : Weights s) (ids : Grid.Tokens s)
    (training : TrainingExtents axes) (layout : Layout axes) (passes : MiddlePasses)
    (data : Tensor layout.history (Token s)) : List (AxialPoint axes × Row s ℝ) :=
  let extent := blocksOf layout.history layout.block
  let patches := split layout.history layout.block data ids.padding
  List.ofFn fun i =>
    (latticePoint extent i, encodeBlock w ids training.block layout.block passes (patches ((ordinal extent).symm i)))

noncomputable def rollout (w : Weights s) (ids : Grid.Tokens s) (training : TrainingExtents axes)
    (layout : Layout axes) (history : Tensor layout.history (Token s))
    (passes : MiddlePasses := trainedPasses) : Rollout s axes layout.block :=
  (List.finRange (gridVolume (blocksOf layout.future layout.block) : ℕ)).foldl
    (drawStep w ids training layout passes) ⟨[], initialContext w ids training layout passes history⟩

/-- Join the generated blocks into the requested tensor, dropping edge
padding. Each earlier generated block was re-encoded for later queries. -/
noncomputable def generate (w : Weights s) (ids : Grid.Tokens s) (training : TrainingExtents axes)
    (layout : Layout axes) (history : Tensor layout.history (Token s))
    (passes : MiddlePasses := trainedPasses) : Tensor layout.future (Token s) :=
  let state := rollout w ids training layout history passes
  join layout.future layout.block fun p =>
    (state.generated[(ordinal _ p).val]?).getD (fun _ => ids.padding)

private theorem lengths (w : Weights s) (ids : Grid.Tokens s) (training : TrainingExtents axes)
    (layout : Layout axes) (passes : MiddlePasses)
    (tiles : List (Fin (gridVolume (blocksOf layout.future layout.block) : ℕ)))
    (start : Rollout s axes layout.block) :
    let r := tiles.foldl (drawStep w ids training layout passes) start
    r.generated.length = start.generated.length + tiles.length ∧
    r.context.length = start.context.length + tiles.length := by
  induction tiles generalizing start with
  | nil => simp
  | cons i rest ih =>
    simp only [List.foldl_cons, List.length_cons, (ih _).1, (ih _).2, drawStep,
      List.length_append, List.length_cons, List.length_nil]
    omega

/-- Every history or generated block occupies exactly one context site. -/
theorem rollout_lengths (w : Weights s) (ids : Grid.Tokens s) (training : TrainingExtents axes)
    (layout : Layout axes) (history : Tensor layout.history (Token s)) (passes : MiddlePasses) :
    let count := (gridVolume (blocksOf layout.future layout.block) : ℕ)
    let r := rollout w ids training layout history passes
    r.generated.length = count ∧
    r.context.length = (gridVolume (blocksOf layout.history layout.block) : ℕ) + count := by
  simpa [rollout, initialContext] using
    lengths w ids training layout passes (List.finRange _)
      ⟨[], initialContext w ids training layout passes history⟩

private def toy : Shape := ⟨10, 1, 16, 2, 8, none⟩
private def ids : Grid.Tokens toy := ⟨4, 5, 6, 7, 8, 9, 0, [1, 2, 3]⟩
private def layout : Layout 3 := ⟨![3, 4, 4], 1, ![2, 2, 2]⟩
private def training : TrainingExtents 3 := ⟨![3, 2, 2], ![2, 2, 2]⟩

example (w : Weights toy) (history : Tensor layout.history (Token toy)) :
    (rollout w ids training layout history 1).generated.length = 4 ∧
      (rollout w ids training layout history 1).context.length = 12 :=
  rollout_lengths w ids training layout history 1

end Transformer.Capri.ND
