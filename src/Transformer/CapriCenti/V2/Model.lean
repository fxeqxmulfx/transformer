module

public import Transformer.CapriCenti.V2.Targets
public import Transformer.CapriCenti.Stream
public import Transformer.Landscape.Neural.Loss

/-!
# Capri-Centi v2: the two passes, the logits and recognition

Source: the capri_centi notes, `model_v2.md` §2–§6 and §9. The attention is the one of `Stream`
and `TwoPass`: `Ê = rms(Emb)`; per head one RMS divisor for the concatenated `Q, K` (ε = 10⁻⁵),
then LeRoPE with `ω_j = e^{δ_j}·10000^{−4⌊j/2⌋/d_h}` (`pairedBaseFrequency`), even bands reading
`p_y`; the scores over their RMS (ε = 10⁻⁵) times the SSMax `κ_h·ln(t + e)` on sequence row `t`;
`Y = S + γ·rms(att·W_O)`. The feed-forward has no RMSNorm after SiLU,
`OUT = Y + γ·rms(silu(Y·W_up)·W_down)`: `NormFloor` shows that one only moves the outer ε. Both
writes use `γ = 1/√(2E)`, and the middle blocks are visited `loops` times (`ringSchedule`).
Pass 1 reads the `n` rows of the main stream before its first tile (`prefixRows`), tokens, and
then a tile's 81 pixels at their positions, pixel `k` at sequence row `n + k`, and keeps `rms` of
the last output. Pass 2 reads the main stream, a tile entering as its pass-1 row at the position
of its center; the fork of the tile at row `t` reads rows `0..t − 1` and then the tile's first 80
pixels, pixel `k` at sequence row `t + k`. As in §4 and §5, `enc` and each fork run the causal
stack over those rows again; the code's cache `KV_pre` of the rows before the first tile, and its
cache of the main rows, are §4's lemma that this gives the same rows. Logits are the raw output
row against all 271 rows of `Ê`.
-/

@[expose] public section

namespace Transformer.CapriCenti.V2

open Capri
open CapriMilli.V1 (embeddingRow attentionWriteAtWith)
open Landscape.Neural (rmsNorm crossEntropy silu)

/-- §3, `block`: the feed-forward write `rms(silu(Y·W_up)·W_down)`. -/
noncomputable def feedForward (w : Weights shape) (l : Layer shape) (y : Row shape ℝ) : Row shape ℝ :=
  let up := project realOps y (fun i j => w (.ffnUp l i j))
  rmsNorm rowEps (project realOps (fun j => silu (up j)) (fun i j => w (.ffnDown l i j)))

/-- §3, `block`: row `t` of block `l` over the causal rows `0..n`,
`Y = S + γ·rms(att·W_O)` and `OUT = Y + γ·rms(silu(Y·W_up)·W_down)`. -/
noncomputable def residualBlock (γ : ℝ) {n : ℕ} (position : Fin (n + 1) → Band shape → ℝ) (w : Weights shape)
    (l : Layer shape) (x : Fin (n + 1) → Row shape ℝ) (t : Fin (n + 1)) : Row shape ℝ :=
  let y := addWrite realOps γ (x t) (attentionWriteAtWith (pairedBaseFrequency shape) rowEps rowEps w l t
    (fun u => position (u.castLE t.isLt)) (x t) (fun u => x (u.castLE t.isLt)))
  addWrite realOps γ y (feedForward w l y)

/-- §3–§4, `step`: the stack over causal rows `0..t` at the positions `point`, the last of which
is read; the blocks run in the order of `ringSchedule`. -/
noncomputable def hiddenAt (stack : StackConfig) (w : Weights shape) (t : ℕ) (point : ℕ → AxialPoint 2)
    (input : ℕ → Row shape ℝ) : Row shape ℝ :=
  ringStack stack.turns
    (residualBlock (stack.gamma shape) (fun (i : Fin (t + 1)) j => ((point i).get (axialBandAxis 2 j) : ℝ)) w)
    (fun i => input i) (Fin.last t)

/-- §2, `rope`: a position `(p_y, p_x)`; even bands read `p_y`, odd bands `p_x`. -/
def point (p : Pos) : AxialPoint 2 := #v[(p.1 : ℤ), (p.2 : ℤ)]

/-- A token on the diagonal sits where `Stream` puts its global rows. -/
theorem point_diagonal (t : ℕ) : point (t, t) = Stream.globalPoint t := rfl

/-- §2, `pixels`: the angles and rows of a tile's pixels, `Ê[pixel(v)]` at position `p`. -/
def pixelPoint (T : Tile) (i : ℕ) : AxialPoint 2 :=
  if h : i < 81 then point (T ⟨i, h⟩).2 else point (0, 0)

noncomputable def pixelInput (w : Weights shape) (T : Tile) (i : ℕ) : Row shape ℝ :=
  if h : i < 81 then embeddingRow w (pixelToken (T ⟨i, h⟩).1) else 0

variable (stack : StackConfig) (w : Weights shape)

/-- §4, `enc(T, KV_pre)`: the tile's pixels after the rows `pre` before the first tile, row `i < n`
of `pre` and then pixel `k` at sequence row `n + k`, `n = |pre|`; the tile's row is `rms` of the
output of its last pixel. That is §4's `step(pixels(T), θ_T, KV_pre)` by the cache lemma. -/
noncomputable def enc (pre : List (Token shape × Pos)) (T : Tile) : Row shape ℝ :=
  rmsNorm rowEps (hiddenAt stack w (pre.length + 80)
    (fun i => (pre[i]?.map (point ∘ Prod.snd)).getD (pixelPoint T (i - pre.length)))
    (fun i => (pre[i]?.map (embeddingRow w ∘ Prod.fst)).getD (pixelInput w T (i - pre.length))))

/-- §2, `stream`: a token enters as its row of `Ê`, a tile as `enc(T, KV_pre)` over the rows
`pre` before the first tile. -/
noncomputable def rowInput (pre : List (Token shape × Pos)) : Slot → Row shape ℝ
  | .token tok => embeddingRow w tok
  | .tile T => enc stack w pre T

/-- §2, `stream`: the positions and rows of the main stream `X`. -/
def mainPoint (X : List (Slot × Pos)) (i : ℕ) : AxialPoint 2 :=
  point ((X[i]?.map Prod.snd).getD (0, 0))

noncomputable def mainInput (X : List (Slot × Pos)) (i : ℕ) : Row shape ℝ :=
  (X[i]?.map (rowInput stack w (prefixRows X) ∘ Prod.fst)).getD 0

/-- §5: the output row `OUT[t]` of the main stream. -/
noncomputable def mainHidden (X : List (Slot × Pos)) (t : ℕ) : Row shape ℝ :=
  hiddenAt stack w t (mainPoint X) (mainInput stack w X)

/-- §5, `fork`: the output row of pixel `k < 80` of the fork of the tile `T` at row `t`. It sees
the main rows `0..t − 1`, not the tile's own row, and the tile's pixels `0..k`. -/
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
  simp only [hiddenAt, hp']
  exact congrFun (congrArg (ringStack (s := shape) (X := Fin (t + 1) → Row shape ℝ) stack.turns _)
    (funext fun i => hx i (Nat.lt_succ_iff.1 i.isLt))) (Fin.last t)

example (t : ℕ) (input : ℕ → Row shape ℝ) :
    hiddenAt stack w t Stream.globalPoint input = hiddenAt stack w t (fun i => point (i, i)) input :=
  hiddenAt_congr stack w (fun _ _ => rfl) (fun _ _ => rfl)

/-- The rows of an image read from the cursor `(0, 0)` on: IMAGE, the size token, the tiles and
END_IMAGE. -/
def imageRows (img : Image) : List (Slot × Pos) :=
  [(.token image, (0, 0)), (.token mediumImage, (0, 0) + (1, 1))] ++
    List.ofFn (fun j => (.tile (tileOf img ((0, 0) + (2, 2)) j), (tileOf img ((0, 0) + (2, 2)) j 40).2)) ++
    [(.token endImage, (0, 0) + (2, 2) + (137, 137))]

theorem readFrom_image (img : Image) (rest : List Segment) :
    readFrom (0, 0) (.image img :: rest) = imageRows img ++ readFrom ((0, 0) + (2, 2) + (137, 137) + (1, 1)) rest := by
  rw [readFrom]
  rfl

theorem imageRows_length (img : Image) : (imageRows img).length = 292 := by
  simp only [imageRows, List.length_append, List.length_cons, List.length_nil, List.length_ofFn]

theorem readFrom_text (c : Pos) (cs : List (Fin 10)) (rest : List Segment) :
    (readFrom c (.text cs :: rest))[0]? = some (.token text, c) := by
  simp only [readFrom, List.mapIdx_cons, List.cons_append, List.getElem?_cons_zero,
    Prod.mk_zero_zero, add_zero]

/-- §9: the TEXT row sees only the rows before it, so recognition reads the same row as the
recognition-order example of any digit. -/
theorem recognize_eq (img : Image) (c : Fin 10) (tok : Token shape) :
    recognize stack w img tok =
      Real.exp (tiedLogit w (mainHidden stack w (read (pair img c 0)) 292) tok) /
        ∑ u, Real.exp (tiedLogit w (mainHidden stack w (read (pair img c 0)) 292) u) := by
  have agree (i : ℕ) (hi : i ≤ 292) :
      (read [.image img, .text []])[i]? = (read (pair img c 0))[i]? := by
    simp only [read, pair, Nat.zero_mod, ite_true, readFrom_image]
    rcases Nat.lt_or_ge i 292 with h | h
    · rw [List.getElem?_append_left (by rw [imageRows_length]; exact h),
        List.getElem?_append_left (by rw [imageRows_length]; exact h)]
    · rw [List.getElem?_append_right (by rw [imageRows_length]; exact h),
        List.getElem?_append_right (by rw [imageRows_length]; exact h), imageRows_length,
        show i - 292 = 0 by omega, readFrom_text, readFrom_text]
  have hlen : (read [.image img, .text []]).length - 2 = 292 := by
    simp only [read, readFrom, List.length_append, List.length_ofFn, List.length_mapIdx,
      List.length_cons, List.length_nil, List.map_nil]
  have hpre : prefixRows (read [.image img, .text []]) = prefixRows (read (pair img c 0)) := by
    simp only [read, pair, Nat.zero_mod, ite_true, prefixRows_image]
  have hh : mainHidden stack w (read [.image img, .text []]) 292 = mainHidden stack w (read (pair img c 0)) 292 :=
    hiddenAt_congr stack w (fun i hi => by simp only [mainPoint, agree i hi])
      (fun i hi => by simp only [mainInput, agree i hi, hpre])
  simp only [recognize, hlen, hh]

end Transformer.CapriCenti.V2
