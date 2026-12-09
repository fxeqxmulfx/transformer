module

public import Transformer.CapriCenti.ImageEdit.Inference
public import Transformer.Rotate90.Reference.FirstHit
public import Transformer.Grokking.Geometry.ProbabilityLoss

/-!
# Typed replies for field division modulo 97

The native division profile in `598a48881:experiments/capri_centi_image_recognize/model.cpp` learns
IMAGE_BEGIN, one CONTENT per byte, IMAGE_END, TEXT_BEGIN, one CONTENT residue and
TEXT_END. Every position reads the five control logits before selecting its payload.
-/

@[expose] public section

namespace Transformer.CapriCenti.Division97

open Capri ImageEdit
open CapriMilli.V1 (embeddingRow)

def profile : Shape := ⟨371, 2, 8, 3, 1024, some 64⟩
def geometry (side : ℕ+ := 32) : Geometry := ⟨side, 3 * side, 4, 4⟩
abbrev Region := Context profile 4
abbrev Kind := Fin 5
abbrev Residue := Fin 97

def byteId (b : Byte) : Token profile := b.castLE (by decide)
def numberId (q : Residue) : Token profile := ⟨269 + q.val, by have := q.isLt; change _ < 371; omega⟩
def kindId (k : Kind) : Token profile := ⟨366 + k.val, by have := k.isLt; change _ < 371; omega⟩

def symbols : Grid.Tokens profile :=
  ⟨256, 257, 258, 259, 260, 261, 0, (List.finRange 255).map fun b => byteId b.succ⟩

/-- Map wire delimiters and a bare CONTENT to the corresponding control table rows. -/
def parameterId (t : Token profile) : Token profile :=
  match t.val with
  | 266 => kindId 0
  | 268 => kindId 1
  | 267 => kindId 2
  | 264 => kindId 3
  | 265 => kindId 4
  | _ => t

/-- View the three native parameter tables as rows for the shared stack. -/
def effective (raw : Weights profile) : Weights profile
  | .embedding t c => raw (.embedding (parameterId t) c)
  | other => raw other

/-- The native division reader and value classifier use the original byte and residue rows
at every channel before the shared RMS normalization. -/
theorem payload_rows (raw : Weights profile) (b : Byte) (q : Residue) (c : Channel profile) :
    effective raw (.embedding (byteId b) c) = raw (.embedding (byteId b) c) ∧
    effective raw (.embedding (numberId q) c) = raw (.embedding (numberId q) c) := by
  have bytes : ∀ x : Byte, parameterId (byteId x) = byteId x := by decide +kernel
  have numbers : ∀ x : Residue, parameterId (numberId x) = numberId x := by decide +kernel
  simp [effective, bytes, numbers]

theorem effective_zero : effective 0 = 0 := by
  funext i
  cases i <;> simp [effective]

/-- Numerator-major equation table shared with Capri-Micro. -/
def answer (slot : Fin 9312) : Residue := Rotate90.Reference.quotient (Rotate90.Reference.operands slot)

local instance : Fact (Nat.Prime 97) := ⟨by decide⟩

example : answer 673 = 52 ∧ numberId 50 = 319 := by
  constructor
  · change (7 : ZMod 97) / 2 = 52
    exact (div_eq_iff (by decide : (2 : ZMod 97) ≠ 0)).mpr (by decide)
  · decide

noncomputable def marker (w : Weights profile) (p : AxialPoint 4) (t : Token profile) :=
  (p, embeddingRow w t)

noncomputable def prompt (w : Weights profile) (g : Geometry) (src : Image g) : Region :=
  let pixels : ND.Tensor g.layout.history (Token profile) := fun p => byteId (src (p 1) (p 2) (p 3))
  let tiles := historyBlocks g.layout pixels symbols.padding
  [marker w (promptPoint 0) 262] ++ tiles.map (fun b => (b.1, encodeBlock 1 w symbols g.layout.block b.2)) ++
    [marker w (promptPoint 1) 263, marker w (promptPoint 2) symbols.nextPatch]

noncomputable def readScores (w : Weights profile) (ctx : Region) : Token profile → ℝ :=
  let hidden := lastHidden 1 w (ctx.length - 1) (fun i => (ctx[i]?.map Prod.fst).getD (promptPoint 0))
    (fun i => (ctx[i]?.map Prod.snd).getD 0)
  tiedLogit w hidden

def tailPoint (i : ℕ) : AxialPoint 4 := #v[2, (i : ℤ), 0, 0]

/-- These are independent external draws at temperature one. -/
abbrev UniformDraw := {u : ℝ // 0 ≤ u ∧ u < 1}
abbrev Noise := UniformDraw × UniformDraw
structure Draws where
  first : Noise
  cell : ℕ → ℕ → Noise
  tail : ℕ → Noise

/-- Inverse cumulative softmax at temperature one. The first cumulative
probability above the draw determines the selected category. -/
noncomputable def sample {n : ℕ} (scores : Fin (n + 1) → ℝ) (u : UniformDraw) : Fin (n + 1) := by
  classical
  let above := Finset.univ.filter fun i : Fin (n + 1) =>
    u.val < ∑ j, if j ≤ i then Grokking.Geometry.probability scores j else 0
  apply above.min'
  refine ⟨Fin.last n, Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_⟩⟩
  simpa only [Fin.le_last, ite_true, Grokking.Geometry.sum_probability scores (Fin.last n)] using u.property.2

inductive Segment | between | image | text | finished
  deriving DecidableEq

/-- A CONTENT consumes one value from the open segment's table. Wire code 268
records an unexpected CONTENT between segments. After TEXT_END all slots are padding. -/
noncomputable def emit (segment : Segment) (scores : Token profile → ℝ) (u : Noise) : Segment × Token profile :=
  if segment = .finished then (.finished, symbols.padding) else
  match (sample (scores ∘ kindId) u.1).val with
  | 0 => (.image, 266)
  | 1 => match segment with
    | .image => (.image, byteId (sample (scores ∘ byteId) u.2))
    | .text => (.text, numberId (sample (scores ∘ numberId) u.2))
    | .between => (.between, 268)
    | .finished => (.finished, symbols.padding)
  | 2 => (.between, 267)
  | 3 => (.text, 264)
  | _ => (.finished, 265)

noncomputable def tailScores (w : Weights profile) (ctx : Region) (prior : List (Token profile)) :=
  readScores w (ctx ++ [marker w (tailPoint 0) symbols.nextPatch] ++
    prior.zipIdx.map (fun (t, i) => marker w (tailPoint (i+1)) t))

end Transformer.CapriCenti.Division97
