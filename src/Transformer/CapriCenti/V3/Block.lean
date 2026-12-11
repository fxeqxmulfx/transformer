module

public import Transformer.CapriCenti.V2.Model
public import Transformer.CapriCenti.V3.Layout

/-!
# Capri-Centi v3: the block, the stack and pass 1

Source: the capri_centi notes, `model_v3.md` §2–§4 at revision `5466351`. The block is that of
v2, here for any shape: per head one RMS divisor for the concatenated `Q, K` (ε = 10⁻⁵), then
LeRoPE with `ω_j = e^{δ_j}·10000^{−4⌊j/2⌋/d_h}` (`pairedBaseFrequency`), even bands reading `p_y`;
the scores over their RMS (ε = 10⁻⁵) times the SSMax `κ_h·ln(t + e)` on sequence row `t`;
`Y = S + γ·rms(att·W_O)` and `OUT = Y + γ·rms(silu(Y·W_up)·W_down)`, without an RMSNorm after SiLU
(`NormFloor`). Both writes use `γ = 1/√(2E)`, and the middle blocks are visited `loops` times
(`ringSchedule`). `hiddenAt` runs the causal stack over the rows `0..t` of a sequence at their
positions and reads row `t`; it reads nothing after row `t` (`hiddenAt_congr`). `ce` is the
cross-entropy of an output row against every row of `Ê`, the logits `o·Êᵀ` of §7. LeRoPE turns a
query and a key by the angles of their own positions, so in each band their score sees only the
difference of the two angles (`dot_rotateHeadAt_shift`): moving every position of a sequence by
the same amount keeps every row (`hiddenAt_shift`). Pass 1 reads a tile alone, pixel `k` at
sequence row `k`, and keeps `rms` of the output of the last pixel (`enc`). So a tile row depends
only on the tile's bytes and the differences of its pixels' positions (`enc_eq_of_shift`): the
same bytes in the same order give the same row wherever the tile stands (`enc_shift`); its place
the row gets only in the stream, at its tile's center.
-/

@[expose] public section

namespace Transformer.CapriCenti.V3

open Capri
open CapriMilli.V1 (embeddingRow rotateHeadAt queryKeyAtWith attentionWriteAtWith)
open Landscape.Neural (rmsNorm crossEntropy silu)
open V2 (Pos Tile point pixelPoint)


variable {s : Shape}

/-- §3: the feed-forward write `rms(silu(Y·W_up)·W_down)`. -/
noncomputable def feedForward (w : Weights s) (l : Layer s) (y : Row s ℝ) : Row s ℝ :=
  let up := project realOps y (fun i j => w (.ffnUp l i j))
  rmsNorm rowEps (project realOps (fun j => silu (up j)) (fun i j => w (.ffnDown l i j)))

/-- §3: row `t` of block `l` over the causal rows `0..n`,
`Y = S + γ·rms(att·W_O)` and `OUT = Y + γ·rms(silu(Y·W_up)·W_down)`. -/
noncomputable def residualBlock (γ : ℝ) {n : ℕ} (position : Fin (n + 1) → Band s → ℝ) (w : Weights s)
    (l : Layer s) (x : Fin (n + 1) → Row s ℝ) (t : Fin (n + 1)) : Row s ℝ :=
  let y := addWrite realOps γ (x t) (attentionWriteAtWith (pairedBaseFrequency s) rowEps rowEps w l t
    (fun u => position (u.castLE t.isLt)) (x t) (fun u => x (u.castLE t.isLt)))
  addWrite realOps γ y (feedForward w l y)

/-- §3, `step`: the stack over the causal rows `0..t` at the positions `point`, the last of which
is read; the blocks run in the order of `ringSchedule`. -/
noncomputable def hiddenAt (stack : StackConfig) (w : Weights s) (t : ℕ) (point : ℕ → AxialPoint 2)
    (input : ℕ → Row s ℝ) : Row s ℝ :=
  ringStack stack.turns
    (residualBlock (stack.gamma s) (fun (i : Fin (t + 1)) j => ((point i).get (axialBandAxis 2 j) : ℝ)) w)
    (fun i => input i) (Fin.last t)

/-- §3: the stack reads only rows `0..t`: inputs and positions agreeing there give the same row. -/
theorem hiddenAt_congr (stack : StackConfig) (w : Weights s) {t : ℕ} {point point' : ℕ → AxialPoint 2}
    {input input' : ℕ → Row s ℝ} (hp : ∀ i ≤ t, point i = point' i) (hx : ∀ i ≤ t, input i = input' i) :
    hiddenAt stack w t point input = hiddenAt stack w t point' input' := by
  have hp' : ∀ i : Fin (t + 1), point i = point' i := fun i => hp i (Nat.lt_succ_iff.1 i.isLt)
  simp only [hiddenAt, hp']
  exact congrFun (congrArg (ringStack (s := s) (X := Fin (t + 1) → Row s ℝ) stack.turns _)
    (funext fun i => hx i (Nat.lt_succ_iff.1 i.isLt))) (Fin.last t)

example (stack : StackConfig) (w : Weights s) (t : ℕ) (input : ℕ → Row s ℝ) :
    hiddenAt stack w t Stream.globalPoint input = hiddenAt stack w t (fun i => V2.point (i, i)) input :=
  hiddenAt_congr stack w (fun _ _ => rfl) (fun _ _ => rfl)

/-- §7, `ce(o, tok) = ln Σ_u e^{z_u} − z_tok` with the logits `z = o·Êᵀ` over the whole vocabulary. -/
noncomputable def ce (w : Weights s) (o : Row s ℝ) (tok : Token s) : ℝ :=
  crossEntropy (tiedLogit w o) tok

theorem tiedLogit_zero (h : Row s ℝ) (q : Token s) : tiedLogit (0 : Weights s) h q = 0 := by
  simp [tiedLogit, dot, realOps, CapriMilli.V1.embeddingRow, embedRow, rmsNorm]

/-- With all weights zero every logit is zero, and every prediction is uniform over the
vocabulary. -/
theorem ce_zero (o : Row s ℝ) (tok : Token s) : ce (0 : Weights s) o tok = Real.log (s.vocab : ℕ) := by
  rw [ce, show tiedLogit 0 o = fun _ => 0 from funext (tiedLogit_zero o)]
  simp only [crossEntropy, Real.exp_zero, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul, mul_one, sub_zero]

/-- One band: turning both vectors by `φ` more keeps their scalar product. -/
theorem band_shift (A B φ x₀ x₁ y₀ y₁ : ℝ) :
    (Real.cos (A + φ) * x₀ - Real.sin (A + φ) * x₁) * (Real.cos (B + φ) * y₀ - Real.sin (B + φ) * y₁) +
        (Real.sin (A + φ) * x₀ + Real.cos (A + φ) * x₁) * (Real.sin (B + φ) * y₀ + Real.cos (B + φ) * y₁) =
      (Real.cos A * x₀ - Real.sin A * x₁) * (Real.cos B * y₀ - Real.sin B * y₁) +
        (Real.sin A * x₀ + Real.cos A * x₁) * (Real.sin B * y₀ + Real.cos B * y₁) := by
  rw [Real.cos_add, Real.sin_add, Real.cos_add, Real.sin_add]
  linear_combination ((Real.cos A * x₀ - Real.sin A * x₁) * (Real.cos B * y₀ - Real.sin B * y₁) +
    (Real.sin A * x₀ + Real.cos A * x₁) * (Real.sin B * y₀ + Real.cos B * y₁)) * Real.cos_sq_add_sin_sq φ

/-- §2: a query and a key turned by the angles of positions moved by the same `c` keep their
score. -/
theorem dot_rotateHeadAt_shift (base : Band s → ℝ) (w : Weights s) (a b c : Band s → ℝ)
    (q k : HeadChannel s → ℝ) :
    dot realOps (rotateHeadAt base w (fun j => a j + c j) q) (rotateHeadAt base w (fun j => b j + c j) k) =
      dot realOps (rotateHeadAt base w a q) (rotateHeadAt base w b k) := by
  simp only [dot, Fintype.sum_prod_type, Fin.sum_univ_two, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  simp only [rotateHeadAt, realOps, ↓reduceIte, Fin.isValue, one_ne_zero, add_mul (a j), add_mul (b j)]
  exact band_shift _ _ _ _ _ _ _

/-- §3: the attention write of a row is the same when every position moves by the same `c`. -/
theorem attentionWriteAtWith_shift (base : Band s → ℝ) (qkε scoreε : ℝ) (w : Weights s) (l : Layer s)
    (t : ℕ) (position : Fin (t + 1) → Band s → ℝ) (c : Band s → ℝ) (x : Row s ℝ)
    (visible : Fin (t + 1) → Row s ℝ) :
    attentionWriteAtWith base qkε scoreε w l t (fun u j => position u j + c j) x visible =
      attentionWriteAtWith base qkε scoreε w l t position x visible := by
  simp only [attentionWriteAtWith, queryKeyAtWith, dot_rotateHeadAt_shift]

theorem residualBlock_shift (γ : ℝ) {n : ℕ} (position : Fin (n + 1) → Band s → ℝ) (c : Band s → ℝ)
    (w : Weights s) : residualBlock γ (fun i j => position i j + c j) w = residualBlock γ position w := by
  funext l x t
  simp only [residualBlock, attentionWriteAtWith_shift]

/-- §2–§3: moving every position of the sequence by the same `c` keeps every row. -/
theorem hiddenAt_shift (stack : StackConfig) (w : Weights s) (t : ℕ) {point point' : ℕ → AxialPoint 2}
    (c : Fin 2 → ℤ) (input : ℕ → Row s ℝ) (h : ∀ i a, (point' i).get a = (point i).get a + c a) :
    hiddenAt stack w t point' input = hiddenAt stack w t point input := by
  have e : (fun (i : Fin (t + 1)) (j : Band s) => (((point' i).get (axialBandAxis 2 j) : ℤ) : ℝ)) =
      fun (i : Fin (t + 1)) (j : Band s) => ((point i).get (axialBandAxis 2 j) : ℝ) + ((c (axialBandAxis 2 j) : ℤ) : ℝ) := by
    funext i j
    rw [h]
    push_cast
    rfl
  unfold hiddenAt
  rw [e, residualBlock_shift]

example (stack : StackConfig) (w : Weights s) (t : ℕ) (input : ℕ → Row s ℝ) :
    hiddenAt stack w t (fun i => point (i + 3, i)) input = hiddenAt stack w t (fun i => point (i, i)) input :=
  hiddenAt_shift stack w t ![3, 0] input (fun i a => by fin_cases a <;> simp [point, Vector.get])

/-- §2, `pixels`: the row `Ê[pixel(v)]` of pixel `i` of a tile. -/
noncomputable def pixelInput (w : Weights shape) (T : Tile) (i : ℕ) : Row shape ℝ :=
  if h : i < 81 then embeddingRow w (pixelToken (T ⟨i, h⟩).1) else 0

variable (stack : StackConfig) (w : Weights shape)

/-- §4, `enc(T) = rms(OUT[s² − 1])`, `OUT = step(pixels(T))`: the tile alone, pixel `k` at
sequence row `k`, without the stream and without other tiles. -/
noncomputable def enc (T : Tile) : Row shape ℝ :=
  rmsNorm rowEps (hiddenAt stack w 80 (pixelPoint T) (pixelInput w T))

/-- §4: two tiles with the same bytes whose pixel positions differ by the same `c` have the same
row. -/
theorem enc_eq_of_shift {T T' : Tile} (c : Fin 2 → ℤ) (hv : ∀ k, (T' k).1 = (T k).1)
    (hp : ∀ k a, (point (T' k).2).get a = (point (T k).2).get a + c a) :
    enc stack w T' = enc stack w T := by
  have hx : pixelInput w T' = pixelInput w T := by
    funext i
    simp only [pixelInput, hv]
  unfold enc
  rw [hx, hiddenAt_congr stack w (point' := fun i => Vector.ofFn fun a => (pixelPoint T i).get a + c a)
    (fun i hi => ?_) (fun _ _ => rfl), hiddenAt_shift stack w 80 c _
      (fun i a => by simp only [Vector.get, Vector.toArray_ofFn, Array.getElem_ofFn]; rfl)]
  have hi' : i < 81 := by omega
  ext a ha
  simp only [Vector.getElem_ofFn, pixelPoint, hi', dite_true]
  exact hp ⟨i, hi'⟩ ⟨a, ha⟩

/-- §4: a tile moved by `d` with the same bytes in the same order has the same row. -/
theorem enc_shift (T : Tile) (d : Pos) : enc stack w (fun k => ((T k).1, (T k).2 + d)) = enc stack w T :=
  enc_eq_of_shift stack w ![(d.1 : ℤ), d.2] (fun _ => rfl) (fun k a => by fin_cases a <;> simp [point, Vector.get])

example (T : Tile) (d : Pos) : enc stack w T = enc stack w (fun k => ((T k).1, (T k).2 + d)) :=
  enc_eq_of_shift stack w ![-(d.1 : ℤ), -d.2] (fun _ => rfl) (fun k a => by fin_cases a <;> simp [point, Vector.get])

end Transformer.CapriCenti.V3
