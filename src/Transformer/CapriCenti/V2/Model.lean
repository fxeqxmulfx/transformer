module

public import Transformer.CapriCenti.V2.Targets
public import Transformer.CapriCenti.Stream
public import Transformer.Landscape.Neural.Loss

/-!
# Capri-Centi v2: the two passes, the logits and recognition

Source: the capri_centi notes, `model_v2.md` §2–§6 and §9. The block is the one of `Stream`
and `TwoPass`: `Ê = rms(Emb)`; per head one RMS divisor for the concatenated `Q, K` (ε = 10⁻⁵),
then LeRoPE with `ω_j = e^{δ_j}·10000^{−4⌊j/2⌋/d_h}` (`pairedBaseFrequency`), even bands reading
`p_y`; the scores over their RMS (ε = 10⁻⁵) times the SSMax `κ_h·ln(t + e)` on sequence row `t`;
`Y = S + γ·rms(att·W_O)`, `OUT = Y + γ·rms(rms(silu(Y·W_up))·W_down)` with `γ = 1/√(2E)` and the
middle blocks visited `loops` times (`ringSchedule`). Pass 1 reads a tile's 81 pixels at their
positions and keeps `rms` of the last output. Pass 2 reads the main stream, a tile entering as its
pass-1 row; the fork of the tile at row `t` reads rows `0..t − 1` and then the tile's pixels,
pixel `k` at sequence row `t + k`. The code takes those rows' keys and values from the cache;
here each fork runs the causal stack over them again, which §3 shows to be the same. Logits are
the raw output row against all 271 rows of `Ê`.
-/

@[expose] public section

namespace Transformer.CapriCenti.V2

open Capri
open CapriMilli.V1 (embeddingRow)
open Landscape.Neural (rmsNorm crossEntropy)

/-- §3–§4, `step`: the Capri stack over causal rows `0..t`, the last of which is read. -/
noncomputable def hiddenAt (stack : StackConfig) (w : Weights shape) (t : ℕ) (point : ℕ → AxialPoint 2)
    (input : ℕ → Row shape ℝ) : Row shape ℝ :=
  lastHiddenWith (pairedBaseFrequency shape) rowEps rowEps stack w t point input

/-- §2, `rope`: a position `(p_y, p_x)`; even bands read `p_y`, odd bands `p_x`. -/
def point (p : Pos) : AxialPoint 2 := #v[(p.1 : ℤ), (p.2 : ℤ)]

/-- A token at row `t` sits on the diagonal, where `Stream` puts its global rows. -/
theorem point_diagonal (t : ℕ) : point (t, t) = Stream.globalPoint t := rfl

/-- §2, `pixels`: the angles and rows of a tile's pixels, `Ê[pixel(v)]` at position `p`. -/
def pixelPoint (T : Tile) (i : ℕ) : AxialPoint 2 :=
  if h : i < 81 then point (T ⟨i, h⟩).2 else point (0, 0)

noncomputable def pixelInput (w : Weights shape) (T : Tile) (i : ℕ) : Row shape ℝ :=
  if h : i < 81 then embeddingRow w (pixelToken (T ⟨i, h⟩).1) else 0

variable (stack : StackConfig) (w : Weights shape)

/-- §4, `enc`: the tile's pixels alone; its row is `rms` of the output of its last pixel. -/
noncomputable def enc (T : Tile) : Row shape ℝ :=
  rmsNorm rowEps (hiddenAt stack w 80 (pixelPoint T) (pixelInput w T))

/-- §2, `stream`: a token enters as its row of `Ê`, a tile as its `enc` row. -/
noncomputable def rowInput : Slot → Row shape ℝ
  | .token tok => embeddingRow w tok
  | .tile T => enc stack w T

/-- §2, `stream`: the positions and rows of the main stream `X`. -/
def mainPoint (X : List (Slot × Pos)) (i : ℕ) : AxialPoint 2 :=
  point ((X[i]?.map Prod.snd).getD (0, 0))

noncomputable def mainInput (X : List (Slot × Pos)) (i : ℕ) : Row shape ℝ :=
  (X[i]?.map (rowInput stack w ∘ Prod.fst)).getD 0

/-- §5: the output row `OUT[t]` of the main stream. -/
noncomputable def mainHidden (X : List (Slot × Pos)) (t : ℕ) : Row shape ℝ :=
  hiddenAt stack w t (mainPoint X) (mainInput stack w X)

/-- §5, `fork`: the output row of pixel `k` of the fork of the tile `T` at row `t`. It sees the
main rows `0..t − 1`, not the tile's own row, and the tile's pixels `0..k`. -/
noncomputable def forkHidden (X : List (Slot × Pos)) (t : ℕ) (T : Tile) (k : ℕ) : Row shape ℝ :=
  hiddenAt stack w (t + k)
    (fun i => if i < t then mainPoint X i else pixelPoint T (i - t))
    (fun i => if i < t then mainInput stack w X i else pixelInput w T (i - t))

/-- §6, `ce`: the cross-entropy of an output row `o` against all 271 rows of `Ê`. -/
noncomputable def ce (o : Row shape ℝ) (tok : Token shape) : ℝ :=
  crossEntropy (tiedLogit w o) tok

/-- §9, `recognize`: the distribution of the token after the TEXT row that follows an image;
the probability of digit `c` is its entry at `D_c`. -/
noncomputable def recognize (img : Image) (tok : Token shape) : ℝ :=
  let X := read [.image img, .text []]
  let z := tiedLogit w (mainHidden stack w X (X.length - 2))
  Real.exp (z tok) / ∑ u, Real.exp (z u)

/-- The stack reads only rows `0..t`: inputs and positions agreeing there give the same row. -/
theorem hiddenAt_congr {t : ℕ} {point point' : ℕ → AxialPoint 2} {input input' : ℕ → Row shape ℝ}
    (hp : ∀ i ≤ t, point i = point' i) (hx : ∀ i ≤ t, input i = input' i) :
    hiddenAt stack w t point input = hiddenAt stack w t point' input' := by
  have hp' : ∀ i : Fin (t + 1), point i = point' i := fun i => hp i (Nat.lt_succ_iff.1 i.isLt)
  simp only [hiddenAt, lastHiddenWith, hp']
  exact congrFun (congrArg (ringStack (s := shape) (X := Fin (t + 1) → Row shape ℝ) stack.turns _)
    (funext fun i => hx i (Nat.lt_succ_iff.1 i.isLt))) (Fin.last t)

example (t : ℕ) (input : ℕ → Row shape ℝ) :
    hiddenAt stack w t Stream.globalPoint input = hiddenAt stack w t (fun i => point (i, i)) input :=
  hiddenAt_congr stack w (fun _ _ => rfl) (fun _ _ => rfl)

/-- The rows of an image read from row 0 on: IMAGE, the size token, the tiles and END_IMAGE. -/
def imageRows (img : Image) : List (Slot × Pos) :=
  [(.token image, (0, 0)), (.token mediumImage, (0 + 1, 0 + 1))] ++
    List.ofFn (fun j => (.tile (tileOf img (0 + 1) j), (tileOf img (0 + 1) j 80).2)) ++
    [(.token endImage, (0 + 274, 0 + 274))]

theorem readFrom_image (img : Image) (rest : List Segment) :
    readFrom 0 (.image img :: rest) = imageRows img ++ readFrom 275 rest := by
  rw [readFrom]
  rfl

theorem imageRows_length (img : Image) : (imageRows img).length = 275 := by
  simp only [imageRows, List.length_append, List.length_cons, List.length_nil, List.length_ofFn]

theorem readFrom_text (t : ℕ) (cs : List (Fin 10)) (rest : List Segment) :
    (readFrom t (.text cs :: rest))[0]? = some (.token text, (t, t)) := by
  simp only [readFrom, List.mapIdx_cons, List.cons_append, List.getElem?_cons_zero, Nat.add_zero]

/-- §9: the TEXT row sees only the rows before it, so recognition reads the same row as the
recognition-order example of any digit. -/
theorem recognize_eq (img : Image) (c : Fin 10) (tok : Token shape) :
    recognize stack w img tok =
      Real.exp (tiedLogit w (mainHidden stack w (read (pair img c 0)) 275) tok) /
        ∑ u, Real.exp (tiedLogit w (mainHidden stack w (read (pair img c 0)) 275) u) := by
  have agree (i : ℕ) (hi : i ≤ 275) :
      (read [.image img, .text []])[i]? = (read (pair img c 0))[i]? := by
    simp only [read, pair, Nat.zero_mod, ite_true, readFrom_image]
    rcases Nat.lt_or_ge i 275 with h | h
    · rw [List.getElem?_append_left (by rw [imageRows_length]; exact h),
        List.getElem?_append_left (by rw [imageRows_length]; exact h)]
    · rw [List.getElem?_append_right (by rw [imageRows_length]; exact h),
        List.getElem?_append_right (by rw [imageRows_length]; exact h), imageRows_length,
        show i - 275 = 0 by omega, readFrom_text, readFrom_text]
  have hlen : (read [.image img, .text []]).length - 2 = 275 := by
    simp only [read, readFrom, List.length_append, List.length_ofFn, List.length_mapIdx,
      List.length_cons, List.length_nil, List.map_nil]
  have hh : mainHidden stack w (read [.image img, .text []]) 275 = mainHidden stack w (read (pair img c 0)) 275 :=
    hiddenAt_congr stack w (fun i hi => by simp only [mainPoint, agree i hi])
      (fun i hi => by simp only [mainInput, agree i hi])
  simp only [recognize, hlen, hh]

end Transformer.CapriCenti.V2
