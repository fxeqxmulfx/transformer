module

public import Transformer.CapriCenti.ImageEdit.Vocabulary

/-!
# Geometry and historical isolated prefix for editing RGB8 images

Capri-Centi uses a four-axis grid (frame, y, x, channel). The source has
frame zero and the edited image has frame one. The regional stream contains
source boundaries, one row per source tile, one row per instruction character,
and the target start marker. Generation has a known shape, so the caller
can close the target segment without asking the pixel classifier for EOS.
-/

@[expose] public section

namespace Transformer.CapriCenti.ImageEdit

open Capri

structure Geometry where
  height : ℕ+
  width : ℕ+
  tileHeight : ℕ+ := 8
  tileWidth : ℕ+ := 8

def Geometry.layout (g : Geometry) : ND.Layout 4 :=
  ⟨![1, g.height, g.width, 3], 1, ![1, g.tileHeight, g.tileWidth, 3]⟩

abbrev Image (g : Geometry) := Fin (g.height : ℕ) → Fin (g.width : ℕ) → Fin 3 → Byte

def sourceTokens (a : Alphabet) (g : Geometry) (im : Image g) : ND.Tensor g.layout.history (Token (shape a)) :=
  fun p => rgb a (im (p 1) (p 2) (p 3))

def targetTokens (a : Alphabet) (g : Geometry) (im : Image g) : ND.Tensor g.layout.future (Token (shape a)) :=
  fun p => rgb a (im (p 1) (p 2) (p 3))

inductive Entry (a : Alphabet) (g : Geometry)
  | symbol (token : Token (shape a))
  | tile (data : ND.Tensor g.layout.block (Token (shape a)))

abbrev Located (a : Alphabet) (g : Geometry) := AxialPoint 4 × Entry a g

/-- Non-image symbols occupy a separate axial line (-1, offset, 0, 0).
The causal row, including all source tile summaries, still determines SSMax. -/
def promptPoint (offset : ℕ) : AxialPoint 4 := #v[-1, (offset : ℤ), 0, 0]

def symbol {a : Alphabet} (g : Geometry) (offset : ℕ) (token : Token (shape a)) : Located a g :=
  (promptPoint offset, .symbol token)

def conditioning {a : Alphabet} (g : Geometry) (im : Image g) (instruction : Instruction a) : List (Located a g) :=
  let blocks := historyBlocks g.layout (sourceTokens a g im) (ids a).padding
  [symbol g 0 (Boundary.sourceStart.token a)] ++ blocks.map (fun b => (b.1, .tile b.2)) ++
    [symbol g 1 (Boundary.sourceEnd.token a), symbol g 2 (Boundary.textStart.token a)] ++
    instruction.zipIdx.map (fun (ch, i) => symbol g (i + 3) (textToken a ch)) ++
    [symbol g (instruction.length + 3) (Boundary.textEnd.token a)]

def sourcePrefix {a : Alphabet} (g : Geometry) (im : Image g) (instruction : Instruction a) : List (Located a g) :=
  conditioning g im instruction ++ [symbol g (instruction.length + 4) (Boundary.targetStart.token a)]

/-- The source prefix has one row per source tile, one per Unicode scalar,
and five delimiters up to and including target start. -/
theorem sourcePrefix_length {a : Alphabet} (g : Geometry) (im : Image g) (instruction : Instruction a) :
    (sourcePrefix g im instruction).length =
      (gridVolume (ND.blocksOf g.layout.history g.layout.block) : ℕ) + instruction.length + 5 := by
  simp [sourcePrefix, conditioning, historyBlocks, List.length_zipIdx]
  omega

noncomputable def readEntry {a : Alphabet} (g : Geometry) (regionW localW : Weights (shape a)) : Entry a g → Row (shape a) ℝ
  | .symbol t => CapriMilli.V1.embeddingRow regionW t
  | .tile b => encodeBlock passes localW (ids a) g.layout.block b

def locateFuture (a : Alphabet) (g : Geometry) (target : Image g) (i : BlockNumber g.layout) : Located a g :=
  let tile := forecastBlock g.layout (targetTokens a g target) (ids a).padding i
  (tile.1, .tile tile.2)

structure Pair (a : Alphabet) (g : Geometry) where
  source : Image g
  instruction : Instruction a
  target : Image g

/-- Two Hangul syllables, three conjoining jamo, and three Japanese kanji
contribute two, three, and three text rows to the full image context. -/
example (g : Geometry) (im : Image g) :
    let n := (sourcePrefix g im (unicodeText "")).length
    (sourcePrefix g im (unicodeText "한글")).length = n + 2 ∧
    (sourcePrefix g im (unicodeText "한")).length = n + 3 ∧
    (sourcePrefix g im (unicodeText "日本語")).length = n + 3 := by
  dsimp only
  simp only [sourcePrefix_length]
  exact ⟨rfl, rfl, rfl⟩

end Transformer.CapriCenti.ImageEdit
