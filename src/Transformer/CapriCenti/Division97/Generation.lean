module

public import Transformer.CapriCenti.Division97.Protocol

/-!
# Generation with a learned control before every division-reply value

The historical isolated decoder in `598a48881:experiments/capri_centi_image_recognize/model.cpp` carries the open segment
through tile boundaries. The physical positions of an edge tile skip padding.
A sampled TEXT_END closes the stream even when the drawing is incomplete.
-/

@[expose] public section

namespace Transformer.CapriCenti.Division97

open Capri ImageEdit

/-- The prefix within a tile together with the segment open after that prefix. -/
noncomputable def tilePrefix (w : Weights profile) (g : Geometry) (noise : Draws)
    (i : BlockNumber g.layout) (latent : Row profile ℝ) (start : Segment) :
    (n : ℕ) → Segment × Vector (Token profile) n
  | 0 => (start, #v[])
  | n+1 =>
    let (segment, prior) := tilePrefix w g noise i latent start n
    let step := if h : n < (gridVolume g.layout.block : ℕ) then
      let cell := (ND.ordinal g.layout.block).symm ⟨n, h⟩
      if ND.validCell g.layout.future g.layout.block ((ND.ordinal _).symm i) cell then
        emit segment (cellLogits 1 w symbols g.layout.block latent prior.toList) (noise.cell i.val n)
      else (segment, symbols.padding)
    else (segment, symbols.padding)
    (step.1, prior.push step.2)

abbrev Tile (g : Geometry) := ND.Tensor g.layout.block (Token profile)

structure Drawing (g : Geometry) where
  generated : List (Tile g)
  context : Region
  segment : Segment

noncomputable def drawSites (w : Weights profile) (g : Geometry) (noise : Draws) :
    List (BlockNumber g.layout) → Region → Segment → Drawing g
  | [], ctx, segment => ⟨[], ctx, segment⟩
  | i :: rest, ctx, segment =>
    let p := g.layout.futurePoint i
    let latent := planBlock 1 w symbols ctx id p
    let (next, cells) := tilePrefix w g noise i latent segment (gridVolume g.layout.block : ℕ)
    let tile := fun q => cells[(ND.ordinal g.layout.block q).val]
    let more := drawSites w g noise rest (ctx ++ [(p, encodeBlock 1 w symbols g.layout.block tile)]) next
    {more with generated := tile :: more.generated}

noncomputable def draw (w : Weights profile) (g : Geometry) (ctx : Region) (segment : Segment) (noise : Draws) :=
  drawSites w g noise (List.finRange _) ctx segment

/-- The regional continuation sees exactly the re-encodings of the emitted tiles. -/
theorem sites_feedback (w : Weights profile) (g : Geometry) (noise : Draws)
    (sites : List (BlockNumber g.layout)) (ctx : Region) (segment : Segment) :
    let r := drawSites w g noise sites ctx segment
    r.generated.length = sites.length ∧ r.context = ctx ++
      ((sites.map g.layout.futurePoint).zip (r.generated.map (encodeBlock 1 w symbols g.layout.block))) := by
  induction sites generalizing ctx segment with
  | nil => simp [drawSites]
  | cons i rest ih =>
    dsimp only [drawSites]
    constructor
    · simp only [List.length_cons, (ih _ _).1]
    · rw [(ih _ _).2]
      simp only [List.map_cons, List.zip_cons_cons, List.append_assoc, List.cons_append, List.nil_append]

/-- The complete tiled readback has one summary per regional site. -/
theorem draw_feedback (w : Weights profile) (g : Geometry) (ctx : Region) (segment : Segment) (noise : Draws) :
    let r := draw w g ctx segment noise
    let sites := List.finRange (gridVolume (ND.blocksOf g.layout.future g.layout.block) : ℕ)
    r.generated.length = sites.length ∧ r.context = ctx ++
      ((sites.map g.layout.futurePoint).zip (r.generated.map (encodeBlock 1 w symbols g.layout.block))) :=
  sites_feedback ..

/-- One opening decision, one decision at each real RGB slot, then four regional
positions. The gold tail is IMAGE_END, TEXT_BEGIN, CONTENT(number), TEXT_END.
Only the sampled TEXT_END ends a reply within this budget. -/
noncomputable def generate (raw : Weights profile) (g : Geometry) (src : Image g) (noise : Draws) :=
  let w := effective raw
  let base := prompt w g src
  let (segment, first) := emit .between (readScores w base) noise.first
  let r := draw w g (base ++ [marker w (promptPoint 3) first]) segment noise
  let cells := r.generated.flatMap fun (tile : Tile g) => List.ofFn fun i => tile ((ND.ordinal g.layout.block).symm i)
  let tail := (List.range 4).foldl (fun (state : Segment × List (Token profile)) i =>
    let (next, t) := emit state.1 (tailScores w r.context state.2) (noise.tail i)
    (next, state.2 ++ [t])) (r.segment, [])
  (first :: cells ++ tail.2).filter (· != symbols.padding)

end Transformer.CapriCenti.Division97
