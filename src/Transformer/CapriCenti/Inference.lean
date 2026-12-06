module

public import Transformer.CapriCenti.Blocks

/-!
# Capri-Centi blockwise ND inference

Port of `Capri.ND.Inference`, from the first-axis history/forecast boundary
to the cropped user tensor. The local and regional calls share a checkpoint,
with axial YaRN applied at the extent of each call. The regional context
receives the encoding of the very tokens returned to the user.
-/

@[expose] public section

namespace Transformer.CapriCenti

open Capri

variable {s : Shape} {axes : ℕ+}

noncomputable def drawPrefixWith (choose : ℕ → (Token s → ℝ) → Token s) (passes : MiddlePasses) (w : Weights s) (ids : Grid.Tokens s)
    (d block : AxialExtent axes) (p : ND.Index (ND.blocksOf d block)) (latent : Row s ℝ) :
    (n : ℕ) → Vector (Token s) n
  | 0 => #v[]
  | n + 1 =>
    let prior := drawPrefixWith choose passes w ids d block p latent n
    let next := if h : n < (gridVolume block : ℕ) then
      if ND.validCell d block p ((ND.ordinal block).symm ⟨n, h⟩) then
        choose n (cellLogits passes w ids block latent prior.toList)
      else ids.padding
    else ids.padding
    prior.push next

noncomputable abbrev drawPrefix (passes : MiddlePasses) (w : Weights s) (ids : Grid.Tokens s) :=
  drawPrefixWith (axes := axes) (fun _ => Grid.chooseCell ids) passes w ids

/-- Draw every valid cell from the permitted vocabulary. Padded cells are
fixed and occupy their ordinary raster rows in the local causal prefix. -/
noncomputable def drawBlock (passes : MiddlePasses) (w : Weights s) (ids : Grid.Tokens s)
    (d block : AxialExtent axes) (p : ND.Index (ND.blocksOf d block)) (latent : Row s ℝ) :
    ND.Tensor block (Token s) :=
  let data := drawPrefix passes w ids d block p latent (gridVolume block : ℕ)
  fun q => data[(ND.ordinal block q).val]

private theorem drawPrefix_agree (passes : MiddlePasses) (w : Weights s) (ids : Grid.Tokens s)
    (d block : AxialExtent axes) (p : ND.Index (ND.blocksOf d block)) (latent : Row s ℝ)
    {j m n : ℕ} (hj : j < m) (hmn : m ≤ n) :
    (drawPrefix passes w ids d block p latent n)[j]'(hj.trans_le hmn) =
      (drawPrefix passes w ids d block p latent m)[j] := by
  induction n, hmn using Nat.le_induction with
  | base => rfl
  | succ n h ih => simpa only [drawPrefix, drawPrefixWith, Vector.getElem_push_lt (hj.trans_le h)] using ih

/-- At every valid site the emitted token is the decoder's choice on the
actual emitted prefix, using the same local logits that enter teacher loss.
At every artificial site the returned block contains the specified padding. -/
theorem drawBlock_cell (passes : MiddlePasses) (w : Weights s) (ids : Grid.Tokens s)
    (d block : AxialExtent axes) (p : ND.Index (ND.blocksOf d block)) (latent : Row s ℝ)
    (q : ND.Index block) :
    let data := drawBlock passes w ids d block p latent
    data q = if ND.validCell d block p q then
      Grid.chooseCell ids (cellLogits passes w ids block latent (cellPrefix block data (ND.ordinal block q)))
    else ids.padding := by
  let i := ND.ordinal block q
  let data := drawBlock passes w ids d block p latent
  have prior : cellPrefix block data i = (drawPrefix passes w ids d block p latent i.val).toList := by
    apply List.ext_getElem (by simp [cellPrefix])
    intro k hk _
    have hk' : k < i.val := by simpa [cellPrefix] using hk
    simp only [cellPrefix, List.getElem_ofFn, ND.Input.ofTensor, data, drawBlock,
      Equiv.apply_symm_apply, Vector.getElem_toList]
    exact drawPrefix_agree passes w ids d block p latent hk' i.isLt.le
  change data q = if _ then Grid.chooseCell ids (cellLogits _ _ _ _ _ (cellPrefix block data i)) else _
  rw [prior]
  change (drawPrefix passes w ids d block p latent (gridVolume block : ℕ))[i.val] = _
  rw [drawPrefix_agree passes w ids d block p latent (Nat.lt_succ_self i.val) i.isLt]
  simp only [drawPrefix, drawPrefixWith, Vector.getElem_push_eq, dite_eq_left i.isLt]
  change (if ND.validCell d block p ((ND.ordinal block).symm (ND.ordinal block q)) then _ else _) = _
  rw [(ND.ordinal block).symm_apply_apply]

abbrev Context (s : Shape) (axes : ℕ+) := List (AxialPoint axes × Row s ℝ)

noncomputable def initialContext (passes : MiddlePasses) (localW : Weights s) (ids : Grid.Tokens s)
    (layout : ND.Layout axes) (history : ND.Tensor layout.history (Token s)) : Context s axes :=
  (historyBlocks layout history ids.padding).map
    (fun entry => (entry.1, encodeBlock passes localW ids layout.block entry.2))

/-- Continue from an existing context. Each drawn block is retained in the
returned tensor list and immediately encoded for the next regional query. -/
noncomputable def drawFromWith (passes : MiddlePasses) (regionW localW : Weights s)
    (ids : Grid.Tokens s) (layout : ND.Layout axes)
    (emit : BlockNumber layout → Row s ℝ → ND.Tensor layout.block (Token s)) :
    List (BlockNumber layout) → Context s axes → ND.Rollout s axes layout.block
  | [], ctx => ⟨[], ctx⟩
  | i :: rest, ctx =>
    let point := layout.futurePoint i
    let latent := planBlock passes regionW ids ctx id point
    let data := emit i latent
    let more := drawFromWith passes regionW localW ids layout emit rest
      (ctx ++ [(point, encodeBlock passes localW ids layout.block data)])
    ⟨data :: more.generated, more.context⟩

noncomputable abbrev drawFrom (passes : MiddlePasses) (regionW localW : Weights s)
    (ids : Grid.Tokens s) (layout : ND.Layout axes) :=
  drawFromWith passes regionW localW ids layout fun i =>
    drawBlock passes localW ids layout.future layout.block ((ND.ordinal _).symm i)

/-- Over an entire rollout the context is exactly the starting prefix followed by
the re-encodings of the emitted blocks, paired with the matching query points. -/
theorem drawFromWith_feedback (passes : MiddlePasses) (regionW localW : Weights s)
    (ids : Grid.Tokens s) (layout : ND.Layout axes) (emit : BlockNumber layout → Row s ℝ → ND.Tensor layout.block (Token s))
    (order : List (BlockNumber layout))
    (ctx : Context s axes) :
    let r := drawFromWith passes regionW localW ids layout emit order ctx
    r.generated.length = order.length ∧ r.context = ctx ++
      ((order.map layout.futurePoint).zip (r.generated.map (encodeBlock passes localW ids layout.block))) := by
  induction order generalizing ctx with
  | nil => simp [drawFromWith]
  | cons i rest ih =>
    dsimp only [drawFromWith]
    constructor
    · simp only [List.length_cons, (ih _).1]
    · rw [(ih _).2]
      simp only [List.map_cons, List.zip_cons_cons, List.append_assoc, List.cons_append, List.nil_append]

/-- Over an entire rollout the context is exactly the starting prefix followed by
the re-encodings of the emitted blocks, paired with the matching query points. -/
theorem drawFrom_feedback (passes : MiddlePasses) (regionW localW : Weights s)
    (ids : Grid.Tokens s) (layout : ND.Layout axes) (order : List (BlockNumber layout))
    (ctx : Context s axes) :
    let r := drawFrom passes regionW localW ids layout order ctx
    r.generated.length = order.length ∧ r.context = ctx ++
      ((order.map layout.futurePoint).zip (r.generated.map (encodeBlock passes localW ids layout.block))) :=
  drawFromWith_feedback ..

noncomputable def rollout (passes : MiddlePasses) (w : Weights s) (ids : Grid.Tokens s)
    (training : ND.TrainingExtents axes) (layout : ND.Layout axes)
    (history : ND.Tensor layout.history (Token s)) : ND.Rollout s axes layout.block :=
  let regionW := axialYarnWeights training.region layout.region (1 / 10) w
  let localW := axialYarnWeights training.block layout.block (1 / 10) w
  drawFrom passes regionW localW ids layout (List.finRange _) (initialContext passes localW ids layout history)

/-- As in Capri.Grid.Inference, the shared training checkpoint is exactly
the inference checkpoint whenever both axial views fit their training extents. -/
theorem rollout_of_le (passes : MiddlePasses) (w : Weights s) (ids : Grid.Tokens s)
    (training : ND.TrainingExtents axes) (layout : ND.Layout axes) (history : ND.Tensor layout.history (Token s))
    (hr : ∀ a, (layout.region a : ℕ) ≤ (training.region a : ℕ))
    (hb : ∀ a, (layout.block a : ℕ) ≤ (training.block a : ℕ)) :
    rollout passes w ids training layout history =
      drawFrom passes w w ids layout (List.finRange _) (initialContext passes w ids layout history) := by
  unfold rollout
  rw [axialYarnWeights_of_le _ _ _ _ hr, axialYarnWeights_of_le _ _ _ _ hb]

/-- Blockwise ND inference emits exactly one block per site of the forecast tiling. -/
theorem rollout_length (passes : MiddlePasses) (w : Weights s) (ids : Grid.Tokens s)
    (training : ND.TrainingExtents axes) (layout : ND.Layout axes) (history : ND.Tensor layout.history (Token s)) :
    (rollout passes w ids training layout history).generated.length =
      (gridVolume (ND.blocksOf layout.future layout.block) : ℕ) := by
  unfold rollout
  exact (drawFrom_feedback ..).1.trans List.length_finRange

/-- Join the complete output tiling. The length proof supplies every lookup.
The output type selects exactly the real forecast cells, cropping edge padding. -/
noncomputable def generate (passes : MiddlePasses) (w : Weights s) (ids : Grid.Tokens s)
    (training : ND.TrainingExtents axes) (layout : ND.Layout axes)
    (history : ND.Tensor layout.history (Token s)) : ND.Tensor layout.future (Token s) :=
  let r := rollout passes w ids training layout history
  ND.join layout.future layout.block fun p =>
    r.generated[(ND.ordinal _ p).val]'(by
      rw [show r.generated.length = _ from rollout_length passes w ids training layout history]
      exact (ND.ordinal _ p).isLt)

private def edge : ND.Layout 3 := ⟨![1, 1, 1], 3, ![2, 1, 1]⟩
private def twoTokens : Shape := ⟨2, 1, 3, 2, 4, none⟩
private def oneChoice : Grid.Tokens twoTokens := ⟨0, 0, 0, 0, 0, 0, 1, []⟩

example (w : Weights twoTokens) (history : ND.Tensor edge.history (Token twoTokens)) :
    rollout 1 w oneChoice ⟨edge.region, edge.block⟩ edge history =
      drawFrom 1 w w oneChoice edge (List.finRange _) (initialContext 1 w oneChoice edge history) :=
  rollout_of_le _ _ _ _ _ _ (fun _ => le_rfl) (fun _ => le_rfl)

-- The final block has one real cell followed by padding. The join returns the real cell.
example (w : Weights twoTokens) (history : ND.Tensor edge.history (Token twoTokens)) :
    generate 1 w oneChoice ⟨edge.region, edge.block⟩ edge history
      ((ND.ordinal edge.future).symm 2) = 1 := by
  rfl

example (w : Weights twoTokens) (latent : Row twoTokens ℝ) :
    drawBlock 1 w oneChoice edge.future edge.block
      ((ND.ordinal (ND.blocksOf edge.future edge.block)).symm 1) latent
      ((ND.ordinal edge.block).symm 1) = oneChoice.padding := by rfl

end Transformer.CapriCenti
