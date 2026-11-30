module

public import Transformer.Capri.AxialND

/-!
# Dense N-dimensional inputs and mixed Capri sequences

A dense payload supplies one token for every site in raster order. Local
readout and summaries use the payload geometry and full axial YaRN.
A mixed sequence inserts media summaries between modality delimiters
in the ordinary 1D stream.
-/

@[expose] public section

namespace Transformer.Capri.ND

structure Input (s : Shape) (axes : ℕ+) where
  extent : AxialExtent axes
  tokens : Fin (gridVolume extent : ℕ) → Token s

variable {s : Shape} {axes : ℕ+}

def Input.tokenAt (input : Input s axes) (fallback : Token s) (i : ℕ) : Token s :=
  if h : i < (gridVolume input.extent : ℕ) then input.tokens ⟨i, h⟩ else fallback

noncomputable def Input.forward (input : Input s axes) (w : Weights s)
    (training : AxialExtent axes) (t : Fin (gridVolume input.extent : ℕ))
    (passes : MiddlePasses := trainedPasses) : Token s → ℝ :=
  logits realOps (.leRoPEND axes (rasterPoints input.extent)) passes
    (axialYarnWeights training input.extent (1 / 10) w)
    (input.tokenAt ⟨0, s.vocab.pos⟩) t

/-- Read a summary marker after the local raster with the supplied weight
view and scalar operations. -/
noncomputable def Input.summaryWith {A : Type} [AddCommGroup A] (input : Input s axes) (op : Ops A)
    (w : Weights s A) (summary : Token s) (passes : MiddlePasses) : Row s A :=
  summaryRow op (.leRoPEND axes (rasterPoints input.extent ++ [rasterPoint input.extent 0]))
    passes w (fun i => embedRow w (input.tokenAt summary i)) (gridVolume input.extent : ℕ)

/-- Use the document extents for the axial NTK-by-parts ramp and YaRN temperature. -/
noncomputable def Input.summarize (input : Input s axes) (w : Weights s)
    (training : AxialExtent axes) (summary : Token s) (passes : MiddlePasses := trainedPasses) :
    Row s ℝ :=
  input.summaryWith realOps (axialYarnWeights training input.extent (1 / 10) w) summary passes

structure DrawMarkers (s : Shape) where
  latent : Token s
  start : Token s

variable {α : Type}

def drawInput (w : Weights s) (markers : DrawMarkers s) (latent : Row s ℝ)
    (token : α → Token s) (prior : List α) : Stream s ℝ
  | 0 => embedRow w markers.latent + latent
  | 1 => embedRow w markers.start
  | i + 2 => embedRow w ((prior[i]?.map token).getD markers.start)

noncomputable def drawPrefixIndexed (w : Weights s) (mode : Position) (markers : DrawMarkers s)
    (latent : Row s ℝ) (token : α → Token s) (pick : ℕ → (Token s → ℝ) → α)
    (passes : MiddlePasses) : ℕ → List α
  | 0 => []
  | n + 1 =>
    let prior := drawPrefixIndexed w mode markers latent token pick passes n
    let scores := logitsRows realOps mode passes w (drawInput w markers latent token prior) (n + 1)
    prior ++ [pick n scores]

theorem drawPrefixIndexed_length (w : Weights s) (mode : Position) (markers : DrawMarkers s)
    (latent : Row s ℝ) (token : α → Token s) (pick : ℕ → (Token s → ℝ) → α)
    (passes : MiddlePasses) (n : ℕ) :
    (drawPrefixIndexed w mode markers latent token pick passes n).length = n := by
  induction n with
  | zero => simp [drawPrefixIndexed]
  | succ n ih => simp [drawPrefixIndexed, ih]

noncomputable def drawPrefix (w : Weights s) (mode : Position) (markers : DrawMarkers s)
    (latent : Row s ℝ) (token : α → Token s) (pick : (Token s → ℝ) → α)
    (passes : MiddlePasses) (n : ℕ) : List α :=
  drawPrefixIndexed w mode markers latent token (fun _ => pick) passes n

/-- Drawing extends the local raster prefix by exactly one value per step. -/
theorem drawPrefix_length (w : Weights s) (mode : Position) (markers : DrawMarkers s)
    (latent : Row s ℝ) (token : α → Token s) (pick : (Token s → ℝ) → α)
    (passes : MiddlePasses) (n : ℕ) :
    (drawPrefix w mode markers latent token pick passes n).length = n := by
  exact drawPrefixIndexed_length w mode markers latent token (fun _ => pick) passes n

/-- Decode a local ND block in raster order using full axial YaRN and a
payload-specific selector for valid output symbols. -/
noncomputable def draw (w : Weights s) (training document : AxialExtent axes)
    (markers : DrawMarkers s) (latent : Row s ℝ) (token : α → Token s)
    (pick : (Token s → ℝ) → α) (passes : MiddlePasses := trainedPasses) :
    Fin (gridVolume document : ℕ) → α :=
  let view := axialYarnWeights training document (1 / 10) w
  let mode := .leRoPEND axes (rasterPoint document 0 :: rasterPoints document)
  let values := drawPrefix view mode markers latent token pick passes (gridVolume document : ℕ)
  fun i => values[i.val]'(by rw [drawPrefix_length]; exact i.isLt)

structure MediaMarkers (s : Shape) where
  start : Token s
  block : Token s
  stop : Token s

inductive Segment (s : Shape)
  | text (tokens : List (Token s))
  | media (markers : MediaMarkers s) (blocks : List (Row s ℝ))

def Segment.rows (w : Weights s) : Segment s → List (Row s ℝ)
  | .text tokens => tokens.map (embedRow w)
  | .media markers blocks =>
    [embedRow w markers.start] ++
      blocks.map (fun block => embedRow w markers.block + block) ++ [embedRow w markers.stop]

def mixedRows (w : Weights s) (segments : List (Segment s)) : List (Row s ℝ) :=
  segments.flatMap (Segment.rows w)

/-- The top stream advances one position for a text token, media boundary,
or media block summary. Local media coordinates stay in their own calls. -/
noncomputable def forwardMixed (w : Weights s) (segments : List (Segment s))
    (training document : ℕ+) (t : Fin (mixedRows w segments).length)
    (passes : MiddlePasses := trainedPasses) : Token s → ℝ :=
  logitsRows realOps .leRoPE passes (yarnInferenceWeights training document (1 / 10) w)
    (fun i => (mixedRows w segments)[i]?.getD 0) t

/-- Plan a media block after the mixed prefix using its modality's query marker. -/
noncomputable def planMixed (w : Weights s) (segments : List (Segment s))
    (training document : ℕ+) (query : Token s) (passes : MiddlePasses := trainedPasses) : Row s ℝ :=
  let rows := mixedRows w segments
  summaryRow realOps .leRoPE passes (yarnInferenceWeights training document (1 / 10) w)
    (fun i => rows[i]?.getD (embedRow w query)) rows.length

private def toy : Shape := ⟨9, 1, 16, 2, 8, none⟩

example (w : Weights toy) (a b : Row toy ℝ) :
    mixedRows w [.text [0, 1], .media ⟨2, 3, 4⟩ [a, b], .text [5]] =
      [embedRow w 0, embedRow w 1, embedRow w 2, embedRow w 3 + a,
        embedRow w 3 + b, embedRow w 4, embedRow w 5] := by
  rfl

end Transformer.Capri.ND
