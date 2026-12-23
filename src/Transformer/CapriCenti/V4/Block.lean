module

public import Transformer.CapriCenti.V4.Attention

/-!
# Capri-Centi v4: the block, the stack and pass 1

Source: the capri_centi notes, `model_v4.md`, its opening, §3 and §4, at revision `fca8582`. The
block writes v4's attention and the feed-forward of an activation `f`, a parameter here: v4 takes
`silu`, v3's feed-forward (`feedForward_silu`), and v5 `V5.boundedSilu`. `Y = S + γ·rms(att·W_O)`
and `OUT = Y + γ·rms(f(Y·W_up)·W_down)`: stack mask 643, the normalized table and the FFN write
norm with the gain on. The stack runs the blocks `0, 1, …, depth − 1` in order, each once, with
`γ = 1/√(2·depth)` (`hiddenAt`); that is v3's ring at one turn, `loops = 1`
(`ringSchedule_one`, `hiddenAt_eq_ringStack`). `hiddenAt` runs the causal stack over the rows
`0..t` of a sequence at their positions and reads row `t`; it reads nothing after row `t`
(`hiddenAt_congr`), and moving every position by the same amount keeps every row
(`hiddenAt_shift`). Pass 1 reads a tile alone, pixel `k` at sequence row `k`, and keeps `rms` of
the output of the last pixel (`enc`): the same bytes in the same order give the same row wherever
the tile stands (`enc_shift`), and of its place a lone tile knows only the parities of its strip
and its column, which set its walk (`enc_tileOf_eq`).
-/

@[expose] public section

namespace Transformer.CapriCenti.V4

open Capri
open Landscape.Neural (rmsNorm silu)
open V2 (Pos Tile cell canvas tileOf point pixelPoint)
open V3 (shape pixelInput)

variable {s : Shape} (activation : ℝ → ℝ)

/-- §3: the feed-forward write `rms(f(Y·W_up)·W_down)` with the activation `f`. -/
noncomputable def feedForward (w : Weights s) (l : Layer s) (y : Row s ℝ) : Row s ℝ :=
  let up := project realOps y (fun i j => w (.ffnUp l i j))
  rmsNorm rowEps (project realOps (fun j => activation (up j)) (fun i j => w (.ffnDown l i j)))

/-- v4's feed-forward, `f = silu`, is v3's. -/
theorem feedForward_silu (w : Weights s) (l : Layer s) (y : Row s ℝ) :
    feedForward silu w l y = V3.feedForward w l y := rfl

/-- §3: row `t` of block `l` over the causal rows `0..n`,
`Y = S + γ·rms(att·W_O)` and `OUT = Y + γ·rms(f(Y·W_up)·W_down)`. -/
noncomputable def residualBlock (γ : ℝ) {n : ℕ} (position : Fin (n + 1) → Band s → ℝ)
    (w : Weights s) (l : Layer s) (x : Fin (n + 1) → Row s ℝ) (t : Fin (n + 1)) : Row s ℝ :=
  let y := addWrite realOps γ (x t) (attentionWrite w l t (fun u => position (u.castLE t.isLt))
    (x t) (fun u => x (u.castLE t.isLt)))
  addWrite realOps γ y (feedForward activation w l y)

/-- §3, `step`: the blocks `0, 1, …, depth − 1` in order, each once, with `γ = 1/√(2·depth)`, over
the causal rows `0..t` at the positions `point`; row `t` is read. -/
noncomputable def hiddenAt (w : Weights s) (t : ℕ) (point : ℕ → AxialPoint 2)
    (input : ℕ → Row s ℝ) : Row s ℝ :=
  (List.finRange (s.layers : ℕ)).foldl
    (fun x l => residualBlock activation (gain s)
      (fun (i : Fin (t + 1)) j => ((point i).get (axialBandAxis 2 j) : ℝ)) w l x)
    (fun i => input i) (Fin.last t)

/-- The opening of `model_v4.md`: one turn of v3's ring visits the blocks `0, 1, …, depth − 1` in
order. -/
theorem ringSchedule_one (s : Shape) : ringSchedule s 1 = List.finRange (s.layers : ℕ) := by
  have pos := s.layers.pos
  apply List.ext_getElem
  · by_cases h : 2 ≤ (s.layers : ℕ)
    · rw [ringSchedule_length s 1 h, List.length_finRange]
      change 2 + 1 * ((s.layers : ℕ) - 2) = _
      omega
    · simp [ringSchedule, show (s.layers : ℕ) = 1 by omega]
  · intro i _ h2
    rw [List.length_finRange] at h2
    rw [List.getElem_finRange]
    unfold ringSchedule
    simp only [PNat.one_coe, List.replicate_one, List.flatten_cons, List.flatten_nil, List.append_nil]
    have hl : (middleLayers s).length = (s.layers : ℕ) - 2 := by
      simp only [middleLayers, List.length_take, List.length_drop, List.length_finRange]
      omega
    split_ifs with h3 h4
    · ext
      simp [firstLayer]
      omega
    · rcases i with _ | j
      · simp [firstLayer]
      · rw [List.getElem_cons_succ, List.getElem_append]
        split_ifs with h5
        · ext
          simp [middleLayers]
        · ext
          simp [lastLayer]
          omega
    · rcases i with _ | _ | j
      · simp [firstLayer]
      · ext
        simp [lastLayer]
        omega
      · omega

example : (ringSchedule ⟨272, 4, 8, 4, 512, some 128⟩ 1).map Fin.val = [0, 1, 2, 3] := by
  rw [ringSchedule_one]
  decide

/-- The opening of `model_v4.md`: v4's stack is v3's ring at one turn with v4's block, and its
`γ` is the ring's at one turn. -/
theorem hiddenAt_eq_ringStack (w : Weights s) (t : ℕ) (point : ℕ → AxialPoint 2)
    (input : ℕ → Row s ℝ) :
    hiddenAt activation w t point input =
      ringStack 1 (residualBlock activation ((1 : StackConfig).gamma s)
        (fun (i : Fin (t + 1)) j => ((point i).get (axialBandAxis 2 j) : ℝ)) w)
        (fun i => input i) (Fin.last t) := by
  rw [gamma_one, ringStack, ringSchedule_one]
  rfl

/-- §3: the stack reads only rows `0..t`: inputs and positions agreeing there give the same row. -/
theorem hiddenAt_congr (w : Weights s) {t : ℕ} {point point' : ℕ → AxialPoint 2}
    {input input' : ℕ → Row s ℝ} (hp : ∀ i ≤ t, point i = point' i)
    (hx : ∀ i ≤ t, input i = input' i) :
    hiddenAt activation w t point input = hiddenAt activation w t point' input' := by
  have hp' : ∀ i : Fin (t + 1), point i = point' i := fun i => hp i (Nat.lt_succ_iff.1 i.isLt)
  have hx' : (fun i : Fin (t + 1) => input i) = fun i : Fin (t + 1) => input' i :=
    funext fun i => hx i (Nat.lt_succ_iff.1 i.isLt)
  simp only [hiddenAt, hp', hx']

example (w : Weights s) (t : ℕ) (input : ℕ → Row s ℝ) :
    hiddenAt activation w t Stream.globalPoint input =
      hiddenAt activation w t (fun i => V2.point (i, i)) input :=
  hiddenAt_congr activation w (fun _ _ => rfl) (fun _ _ => rfl)

theorem residualBlock_shift (γ : ℝ) {n : ℕ} (position : Fin (n + 1) → Band s → ℝ)
    (c : Band s → ℝ) (w : Weights s) :
    residualBlock activation γ (fun i j => position i j + c j) w =
      residualBlock activation γ position w := by
  funext l x t
  simp only [residualBlock, attentionWrite_shift]

/-- §2–§3: moving every position of the sequence by the same `c` keeps every row. -/
theorem hiddenAt_shift (w : Weights s) (t : ℕ) {point point' : ℕ → AxialPoint 2}
    (c : Fin 2 → ℤ) (input : ℕ → Row s ℝ) (h : ∀ i a, (point' i).get a = (point i).get a + c a) :
    hiddenAt activation w t point' input = hiddenAt activation w t point input := by
  have e : (fun (i : Fin (t + 1)) (j : Band s) => (((point' i).get (axialBandAxis 2 j) : ℤ) : ℝ)) =
      fun (i : Fin (t + 1)) (j : Band s) =>
        ((point i).get (axialBandAxis 2 j) : ℝ) + ((c (axialBandAxis 2 j) : ℤ) : ℝ) := by
    funext i j
    rw [h]
    push_cast
    rfl
  unfold hiddenAt
  rw [e, residualBlock_shift]

example (w : Weights s) (t : ℕ) (input : ℕ → Row s ℝ) :
    hiddenAt activation w t (fun i => point (i + 3, i)) input =
      hiddenAt activation w t (fun i => point (i, i)) input :=
  hiddenAt_shift activation w t ![3, 0] input (fun i a => by fin_cases a <;> simp [point,
    Vector.get])

variable (w : Weights shape)

/-- §4, `enc(T) = rms(OUT[s² − 1])`, `OUT = step(pixels(T))`: the tile alone, pixel `k` at
sequence row `k`, without the stream and without other tiles. -/
noncomputable def enc (T : Tile) : Row shape ℝ :=
  rmsNorm rowEps (hiddenAt activation w 80 (pixelPoint T) (pixelInput w T))

/-- §4: two tiles with the same bytes whose pixel positions differ by the same `c` have the same
row. -/
theorem enc_eq_of_shift {T T' : Tile} (c : Fin 2 → ℤ) (hv : ∀ k, (T' k).1 = (T k).1)
    (hp : ∀ k a, (point (T' k).2).get a = (point (T k).2).get a + c a) : enc activation w T' =
      enc activation w T := by
  have hx : pixelInput w T' = pixelInput w T := by
    funext i
    simp only [pixelInput, hv]
  unfold enc
  rw [hx, hiddenAt_congr activation w (point' :=
    fun i => Vector.ofFn fun a => (pixelPoint T i).get a + c a)
    (fun i hi => ?_) (fun _ _ => rfl), hiddenAt_shift activation w 80 c _
      (fun i a => by simp only [Vector.get, Vector.toArray_ofFn, Array.getElem_ofFn]; rfl)]
  have hi' : i < 81 := by omega
  ext a ha
  simp only [Vector.getElem_ofFn, pixelPoint, hi', dite_true]
  exact hp ⟨i, hi'⟩ ⟨a, ha⟩

example (T : Tile) (d : Pos) : enc activation w T =
    enc activation w (fun k => ((T k).1, (T k).2 + d)) :=
  enc_eq_of_shift activation w ![-(d.1 : ℤ), -d.2] (fun _ => rfl)
    (fun k a => by fin_cases a <;> simp [point, Vector.get])

/-- §4: a tile moved by `d` with the same bytes in the same order has the same row. -/
theorem enc_shift (T : Tile) (d : Pos) : enc activation w (fun k => ((T k).1, (T k).2 + d)) =
    enc activation w T :=
  enc_eq_of_shift activation w ![(d.1 : ℤ), d.2] (fun _ => rfl)
    (fun k a => by fin_cases a <;> simp [point, Vector.get])

/-- The opening of `model_v4.md` and §4: two tiles whose strips and columns have the same parities
and whose 9 × 9 windows hold the same bytes have the same row, in any images and from any
cursors. -/
theorem enc_tileOf_eq {img img' : V2.Image} (c c' : Pos) {j j' : Fin 289}
    (hy : (cell 17 j').1 % 2 = (cell 17 j).1 % 2) (hx : (cell 17 j').2 % 2 = (cell 17 j).2 % 2)
    (hw : ∀ dy < 9, ∀ dx < 9, canvas img' (8 * (cell 17 j').1 + dy) (8 * (cell 17 j').2 + dx) =
      canvas img (8 * (cell 17 j).1 + dy) (8 * (cell 17 j).2 + dx)) :
    enc activation w (tileOf img' c' j') = enc activation w (tileOf img c j) := by
  have ho (k : ℕ) : V2.offset (cell 17 j') k = V2.offset (cell 17 j) k := by
    rw [V3.offset_parity, V3.offset_parity (cell 17 j), hy, hx]
  refine enc_eq_of_shift activation w
    ![((c'.1 + 8 * (cell 17 j').1 : ℕ) : ℤ) - (c.1 + 8 * (cell 17 j).1 : ℕ),
      ((c'.2 + 8 * (cell 17 j').2 : ℕ) : ℤ) - (c.2 + 8 * (cell 17 j).2 : ℕ)]
    (fun k => ?_) (fun k a => ?_)
  · simp only [tileOf, V2.place, ho]
    exact hw _ (TwoPass.snake_lt (by omega)) _ (TwoPass.snake_lt (by omega))
  · fin_cases a <;> simp [tileOf, V2.place, ho, point, Vector.get] <;> ring

/-- A tile has the same row in both orders: the canvas starts at `(2, 2)` in recognition and at
`(5, 5)` in drawing. -/
example (img : V2.Image) (j : Fin 289) : enc activation w (tileOf img (5, 5) j) =
    enc activation w (tileOf img (2, 2) j) :=
  enc_tileOf_eq activation w _ _ rfl rfl (fun _ _ _ _ => rfl)

end Transformer.CapriCenti.V4
