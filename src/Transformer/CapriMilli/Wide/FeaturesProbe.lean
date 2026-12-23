module

public import Transformer.CapriMilli.V3.Analytic
public import Transformer.CapriMilli.V3.Division
public import Transformer.CapriMilli.V3.ExistsAttention
public import Transformer.CapriMilli.V3.ExistsMix
public import Transformer.CapriMilli.V3.ExistsSpread

/-!
# Weights whose first attention tells two questions apart

Part of target T9a. Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`; the
task is that of `V3.Division`. For any two different questions `(a, b, c)` there are weights, with
offsets `0` and gains `1`, for which the rows at the position of `c` differ after the attention of
any block that reads the rows of the table (`exists_probe` in `FeaturesRows.lean`). They are written
here by hand and used only to see that an analytic function of the weights is not zero everywhere.

The table's row of a token holds the constant `1 / 2` in one channel and the number `symbol token`
in a second one. Every head turns its query so that the scores of the positions `0, 1, 2` are
`S cos 0`, `S cos 1`, `S cos 2`, so their weights are positive and fall with the position
(`gazeWeight_zero_lt`). One head's mixture of the symbols goes, times `mix`, to the second channel,
which then holds `symbol c + γ squash (mix · (p₀ symbol a + p₁ symbol b + p₂ symbol c))`
(`attended_symbol`). With `mix = 0` the symbol of `c` tells two different `c` apart. For equal `c`
the symbol of one of the first two tokens does with `mix = 1`, because `p₀`, `p₁`, `p₀ + p₁` and
`p₀ - p₁` are not zero. With `p₀ = p₁` the questions `(a, b, c)` and `(b, a, c)` would collide.
-/

@[expose] public section

namespace Transformer.CapriMilli.Wide

open Transformer.Capri (Channel Head HeadChannel Layer Row Token rowEps)
open Transformer.CapriMilli.V3
open Transformer.Grokking.FlatSpectrum.DivisionSum (Question)
open Transformer.Landscape.Neural (dense meanSquare rmsNorm)

variable {shape : Shape}

/-- The two channels in use: the constant and the symbol, the two sides of one band. -/
def probeChannels (shape : Shape) : Fin 2 ↪ Channel shape.toShape where
  toFun side := (⟨0, shape.heads.pos⟩, side, firstBand shape)
  inj' _ _ same := congrArg (fun channel => channel.2.1) same

/-- The weights: one symbol for each token, and the factor `mix` of the matrix `Out`. -/
noncomputable def probe (symbol : Token shape.toShape → ℝ) (mix : ℝ) : Weights shape
  | .table token channel =>
    unnormalize rowEps (spread (probeChannels shape) ![1 / 2, symbol token]) channel
  | .projection _ role input (_, output) =>
    if role = 0 then if input = probeChannels shape 0 then 2 * aim shape (-2) output else 0
    else if role = 1 then if input = probeChannels shape 0 then 2 * aim shape 0 output else 0
    else if input = probeChannels shape 1 then aim shape 0 output else 0
  | .out _ input output =>
    if input = probeChannels shape 0 then if output = probeChannels shape 1 then mix else 0 else 0
  | .gain _ _ => 1
  | _ => 0

variable {symbol : Token shape.toShape → ℝ} {mix : ℝ}

/-- The table holds the constant and the symbols. -/
theorem tableRow_probe (small : ∀ token, symbol token ^ 2 ≤ 1 / 4) (token : Token shape.toShape) :
    tableRow (probe symbol mix) token = spread (probeChannels shape) ![1 / 2, symbol token] := by
  refine rmsNorm_unnormalize rowEps_pos ?_
  have count : (1 : ℝ) ≤ Fintype.card (Channel shape.toShape) := by
    exact_mod_cast Fintype.card_pos_iff.2 ⟨probeChannels shape 0⟩
  rw [meanSquare_spread, div_lt_one (one_pos.trans_le count)]
  refine lt_of_lt_of_le ?_ count
  simp only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one]
  linarith [small token]

/-- A matrix that reads one channel. -/
private theorem dense_single {row : Row shape.toShape ℝ} {output : Type}
    (channel : Channel shape.toShape) (column : output → ℝ) (at_output : output) :
    dense (fun input output => if input = channel then column output else 0) row at_output =
      row channel * column at_output := by
  simp [dense]

/-- **The weights of every head fall with the position**, whatever the tokens are. -/
theorem attentionWeight_probe {block : Layer shape.toShape} {head : Head shape.toShape}
    {visible : Fin (2 + 1) → Row shape.toShape ℝ}
    (constant : ∀ key, visible key (probeChannels shape 0) = 1 / 2) (key : Fin (2 + 1)) :
    attentionWeight (probe symbol mix) block head 2 visible key =
      gazeWeight (sharpness shape 2) (some 0) key := by
  have query (output : HeadChannel shape.toShape) : projected (probe symbol mix) block 0
      (visible (Fin.last 2)) (head, output) = aim shape (-2) output := by
    refine (dense_single (probeChannels shape 0) (fun output => 2 * aim shape (-2) output)
      output).trans ?_
    rw [constant]
    ring
  have reads (earlier : Fin (2 + 1)) (output : HeadChannel shape.toShape) :
      projected (probe symbol mix) block 1 (visible earlier) (head, output) =
        aim shape 0 output := by
    refine (dense_single (probeChannels shape 0) (fun output => 2 * aim shape 0 output)
      output).trans ?_
    rw [constant]
    ring
  have scores (other : Fin (2 + 1)) : score (probe symbol mix) block head 2 visible other =
      gazeScore (sharpness shape 2) (some 0) other := by
    rw [score_of_aim rfl rfl query reads, gazeScore, Nat.cast_ofNat, neg_add_cancel]
  simp only [attentionWeight, gazeWeight, scores]

/-- The mixture of the symbols that every head reads. -/
noncomputable def mixture (shape : Shape) (symbols : Fin 3 → ℝ) : ℝ :=
  ∑ key, gazeWeight (sharpness shape 2) (some 0) key * symbols key

/-- **The row after the attention**: the constant stays, and the symbol of the last token gets the
mixture of the three symbols, normalized. -/
theorem afterAttention_probe (small : ∀ token, symbol token ^ 2 ≤ 1 / 4)
    (block : Layer shape.toShape) (tokens : Fin 3 → Token shape.toShape) :
    afterAttention (probe symbol mix) block
        (fun position => tableRow (probe symbol mix) (tokens position)) 2 =
      spread (probeChannels shape) ![1 / 2, symbol (tokens 2) + writeScale shape *
        squash rowEps (Fintype.card (Channel shape.toShape))
          (mix * mixture shape fun key => symbol (tokens key))] := by
  have write : attentionWrite (probe symbol mix) block 2
      (fun key : Fin (2 + 1) => tableRow (probe symbol mix) (tokens key)) =
      spread (probeChannels shape) (Pi.single 1 (squash rowEps
        (Fintype.card (Channel shape.toShape))
          (mix * mixture shape fun key => symbol (tokens key)))) := by
    rw [← rmsNorm_single, attentionWrite]
    congr 1
    funext output
    have read : mixedValues (probe symbol mix) block 2
        (fun key : Fin (2 + 1) => tableRow (probe symbol mix) (tokens key))
          (probeChannels shape 0) =
        mixture shape fun key => symbol (tokens key) := by
      refine Finset.sum_congr rfl fun key _ => ?_
      rw [attentionWeight_probe fun other => by rw [tableRow_probe small, spread_apply]; rfl]
      congr 1
      refine (dense_single (probeChannels shape 1) (aim shape 0) (0, firstBand shape)).trans ?_
      change tableRow (probe symbol mix) (tokens key) _ * _ = _
      rw [tableRow_probe small, spread_apply]
      simp [aim]
    by_cases here : output = probeChannels shape 1
    · rw [here, spread_apply, Pi.single_eq_same, ← read, mul_comm]
      simp [dense, probe]
    · rw [spread_single_of_ne _ _ here]
      simp [dense, probe, here]
  rw [show ![1 / 2, symbol (tokens 2) + writeScale shape * squash rowEps
      (Fintype.card (Channel shape.toShape)) (mix * mixture shape fun key => symbol (tokens key))] =
      ![1 / 2, symbol (tokens 2)] + writeScale shape • Pi.single 1 (squash rowEps
        (Fintype.card (Channel shape.toShape))
          (mix * mixture shape fun key => symbol (tokens key))) by
    funext side
    fin_cases side <;> simp, spread_add_smul, ← tableRow_probe (mix := mix) small, ← write]
  rfl

/-! The witnesses, at the trained shape, with the symbol `1 / 2` for each token. -/

private theorem half_small : ((1 / 2 : ℝ)) ^ 2 ≤ 1 / 4 := by norm_num

example (token : Token trainedShape.toShape) := tableRow_probe (shape := trainedShape)
  (symbol := fun _ => 1 / 2) (mix := 1) (fun _ => half_small) token

example := attentionWeight_probe (shape := trainedShape) (symbol := fun _ => 1 / 2) (mix := 1)
  (block := 0) (head := 0) (visible := fun _ => spread (probeChannels trainedShape) ![1 / 2, 1 / 2])
  fun _ => by rw [spread_apply]; rfl

example (tokens : Fin 3 → Token trainedShape.toShape) := afterAttention_probe
  (shape := trainedShape) (symbol := fun _ => 1 / 2) (mix := 1) (fun _ => half_small) 0 tokens

end Transformer.CapriMilli.Wide
