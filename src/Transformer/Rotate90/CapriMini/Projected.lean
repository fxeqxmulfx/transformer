module

public import Transformer.Rotate90.CapriMini.Replay

/-!
# capri-mini with an independent inner FFN width

Sources are “Inner FFN width at depth 256” and
“Projected FFN at depth three on modular division” in
`experiments/rotate90_analytic/README.md` and the native model in
`src/engine/projected.rs` of that experiment at `1e08ebad`. This is the
real-arithmetic model. The residual width is even for the quarter-turn.
The inner width is a separate positive integer. The two projections
use their own fan-in variances and remain trainable at each layer.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Projected

open Landscape.Neural MeasureTheory ProbabilityTheory
open scoped NNReal

abbrev Inner (ffnWidth : ℕ+) := Fin (ffnWidth : ℕ)

/-- The tied table followed by the up and down projections of each layer. -/
abbrev Coordinate (pairs ffnWidth depth : ℕ+) :=
  (Token × Paired.Channel pairs) ⊕
    (Fin (depth : ℕ) ×
      ((Paired.Channel pairs × Inner ffnWidth) ⊕ (Inner ffnWidth × Paired.Channel pairs)))

abbrev Weights (pairs ffnWidth depth : ℕ+) := Coordinate pairs ffnWidth depth → ℝ

variable {pairs ffnWidth depth : ℕ+}

def embedding (w : Weights pairs ffnWidth depth) (token : Token) (i : Paired.Channel pairs) :
    ℝ :=
  w (.inl (token, i))

def upMatrix (w : Weights pairs ffnWidth depth) (layer : Fin (depth : ℕ))
    (i : Paired.Channel pairs) (j : Inner ffnWidth) : ℝ :=
  w (.inr (layer, .inl (i, j)))

def downMatrix (w : Weights pairs ffnWidth depth) (layer : Fin (depth : ℕ))
    (i : Inner ffnWidth) (j : Paired.Channel pairs) : ℝ :=
  w (.inr (layer, .inr (i, j)))

/-- The inner ReLU operates after RMSNorm across the inner coordinates. -/
noncomputable def activate (up : Paired.Channel pairs → Inner ffnWidth → ℝ)
    (normalized : Paired.Channel pairs → ℝ) : Inner ffnWidth → ℝ :=
  fun j => max 0 (rmsNorm epsilon (dense up normalized) j)

/-- The normalized skip and the projected write both have residual width. -/
noncomputable def block (gain : ℝ) (up : Paired.Channel pairs → Inner ffnWidth → ℝ)
    (down : Inner ffnWidth → Paired.Channel pairs → ℝ) (x : Paired.Channel pairs → ℝ) :
    Paired.Channel pairs → ℝ :=
  let n := rmsNorm epsilon x
  fun i => n i + gain * dense down (activate up n) i

/-- The projected capri-mini state after the final RMSNorm. -/
noncomputable def hidden (w : Weights pairs ffnWidth depth) (a b : Token)
    (middlePasses : ℕ+ := 1) : Paired.Channel pairs → ℝ :=
  let input := tiedInput (embedding w) a b
  rmsNorm epsilon (Replay.primal depth middlePasses
    (fun j => block (residualGain depth) (upMatrix w j) (downMatrix w j)) input)

noncomputable def logit (w : Weights pairs ffnWidth depth) (a b q : Token)
    (middlePasses : ℕ+ := 1) : ℝ :=
  tiedReadout (embedding w) (hidden w a b middlePasses) q

/-- One pass applies each stored projected block once, in the order of
`ProjectedStack::forward` in the native modular-division sweeps. -/
theorem hidden_once (w : Weights pairs ffnWidth depth) (a b : Token) :
    hidden w a b 1 =
      rmsNorm epsilon ((List.finRange (depth : ℕ)).foldl
        (fun x j => block (residualGain depth) (upMatrix w j) (downMatrix w j) x)
        (tiedInput (embedding w) a b)) := by
  simp only [hidden, Replay.primal, Replay.applyStack_once]

/-- Parameter count for the rectangular FFN in “Inner FFN width at depth 256”
of the experiment README. -/
theorem card_coordinate (pairs ffnWidth depth : ℕ+) :
    Fintype.card (Coordinate pairs ffnWidth depth) =
      Paired.width pairs * (97 + 2 * (depth : ℕ) * (ffnWidth : ℕ)) := by
  simp only [Coordinate, Token, Paired.Channel, Inner, Channels, Fintype.card_sum,
    Fintype.card_prod, Fintype.card_fin, Paired.width]
  ring

/-- The mask-92 write in the experiment's projected FFN section contains the
down matrix in its mean square. -/
theorem block_write_meanSquare (gain : ℝ)
    (up : Paired.Channel pairs → Inner ffnWidth → ℝ)
    (down : Inner ffnWidth → Paired.Channel pairs → ℝ) (x : Paired.Channel pairs → ℝ) :
    meanSquare (fun i => block gain up down x i - rmsNorm epsilon x i) =
      gain ^ 2 * meanSquare (dense down (activate up (rmsNorm epsilon x))) := by
  have hw : (fun i => block gain up down x i - rmsNorm epsilon x i) =
      (fun i => gain * dense down (activate up (rmsNorm epsilon x)) i) := by
    funext i
    unfold block
    ring
  rw [hw, Rotate90.meanSquare_mul]

/-- The embeddings and up projections draw with residual fan-in. The down
projection instead has the inner width as its fan-in. -/
noncomputable def initialVariance : Coordinate pairs ffnWidth depth → ℝ≥0
  | .inl _ | .inr (_, .inl _) => Paired.initialVariance pairs
  | .inr (_, .inr _) => 2 / ((ffnWidth : ℕ) : ℝ≥0)

/-- Product Gaussian design law of the projected initializer. -/
noncomputable def initializationLaw (pairs ffnWidth depth : ℕ+) :
    Measure (Weights pairs ffnWidth depth) :=
  Measure.pi fun i : Coordinate pairs ffnWidth depth => gaussianReal 0 (initialVariance i)

/-- The initializer's marginal is He Gaussian with the indicated fan-in
for every coordinate in the experiment README's projected variant. -/
theorem initializationLaw_map_eval (i : Coordinate pairs ffnWidth depth) :
    (initializationLaw pairs ffnWidth depth).map (Function.eval i) =
      gaussianReal 0 (initialVariance i) := by
  classical
  rw [initializationLaw, Measure.pi_map_eval]
  simp

/-- Offset in the native layout. The tied table comes first, then
the row-major up and down matrices of each successive layer. -/
def coordinateOffset (i : Coordinate pairs ffnWidth depth) : ℕ :=
  let width := Paired.width pairs
  let inner : ℕ := ffnWidth
  match i with
  | .inl (q, k) => q.val * width + Paired.channelOffset k
  | .inr (layer, projection) =>
    let start := 97 * width + layer.val * (2 * width * inner)
    match projection with
    | .inl (k, j) => start + Paired.channelOffset k * inner + j.val
    | .inr (j, k) => start + width * inner + j.val * width + Paired.channelOffset k

/-- Seeded real Box–Muller initializer for the dense projected path. -/
noncomputable def initialWeights (pairs ffnWidth depth : ℕ+) (seed : UInt32) :
    Weights pairs ffnWidth depth :=
  fun i => Reference.normalEntry (Reference.weightSeed seed) (coordinateOffset i) (initialVariance i)

/-- The projected sweeps use the same seeded embedding-he table across FFN
widths and depths. In the real model it is also the original square model's
embedding-he table, by the shared table offsets and variances. -/
theorem embedding_initialWeights (seed : UInt32) :
    embedding (initialWeights pairs ffnWidth depth seed) =
      Paired.embedding (Paired.initialWeights pairs depth seed) := by
  funext token i
  change Reference.normalEntry (Reference.weightSeed seed) (token.val * Paired.width pairs +
      Paired.channelOffset i) (Paired.initialVariance pairs) = _
  rfl

example : Fintype.card (Coordinate 16 64 256) = 1051680 := by
  rw [card_coordinate]
  decide

example : Fintype.card (Coordinate 16 128 256) = 2100256 := by
  rw [card_coordinate]
  decide

example : Fintype.card (Coordinate 16 256 256) = 4197408 := by
  rw [card_coordinate]
  decide

example : Fintype.card (Coordinate 16 64 3) = 15392 := by
  rw [card_coordinate]
  decide

example : Fintype.card (Coordinate 16 128 3) = 27680 := by
  rw [card_coordinate]
  decide

example : Fintype.card (Coordinate 16 256 3) = 52256 := by
  rw [card_coordinate]
  decide

example (seed : UInt32) :
    embedding (initialWeights 16 64 3 seed) = embedding (initialWeights 16 256 256 seed) := by
  rw [embedding_initialWeights, embedding_initialWeights]
  rfl

example : coordinateOffset (.inr (0, .inr (0, (0, 0))) : Coordinate 16 95 256) =
    3104 + 32 * 95 := by decide

example : coordinateOffset (.inr (255, .inr (94, (15, 1))) : Coordinate 16 95 256) =
    Paired.width 16 * (97 + 2 * 256 * 95) - 1 := by decide

end Transformer.Rotate90.CapriMini.Projected
