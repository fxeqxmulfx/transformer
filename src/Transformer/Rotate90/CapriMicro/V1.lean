module

public import Transformer.Rotate90.CapriMicro.ForwardBounds
public import Transformer.CapriInitialization.V1

/-!
# Capri Micro v1 on the division table

The mask-675 Capri Micro block in the rotate90_analytic size search uses a
quarter-turn operand sum, two normalized branch sites and a tied readout.
The v1 experiment replaces its scalar gate by SiLU and draws each dense
coordinate by the fan-in rule of Capri Initialization v1.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.V1

open Landscape.Neural Scale CapriNorm
open CapriMini (epsilon residualGain)
open MeasureTheory ProbabilityTheory
open scoped NNReal

variable {pairs inner depth : ℕ+}

/-- Capri Initialization v1 restricted to the tied table, Up and Down. -/
noncomputable def fanInVariance : Coordinate pairs inner depth → ℝ≥0
  | .inl _ | .inr (_, .inl _) => 1 / (CapriMini.Paired.width pairs : ℝ≥0)
  | .inr (_, .inr _) => 1 / ((inner : ℕ) : ℝ≥0)

/-- The ideal independent draw underlying the native finite-precision initializer. -/
noncomputable def initializationLaw (pairs inner depth : ℕ+) :
    Measure (Weights pairs inner depth) :=
  Measure.pi fun i => gaussianReal 0 (fanInVariance i)

/-- Each v1 coordinate has the centered Gaussian marginal for its own fan-in. -/
theorem initialization_marginal (i : Coordinate pairs inner depth) :
    (initializationLaw pairs inner depth).map (Function.eval i) =
      gaussianReal 0 (fanInVariance i) := by
  classical
  rw [initializationLaw, Measure.pi_map_eval]
  simp

/-- Embed only the actual Micro coordinates into the existing v1 initialization
law. One auxiliary head supplies the same residual width and FFN fan-in. -/
def initCoordinate (i : Coordinate pairs inner depth) :
    Capri.Coordinate ⟨97, 1, pairs, depth, 2, some inner⟩ :=
  let channel := fun c : Channel pairs => ((0 : Fin 1), c.2, c.1)
  match i with
  | .inl (q,k) => .embedding q (channel k)
  | .inr (l,.inl (k,j)) => .ffnUp l (channel k) j
  | .inr (l,.inr (j,k)) => .ffnDown l j (channel k)

/-- The Micro product has exactly Capri Initialization v1's marginal on
every active weight. No attention parameters are drawn for the Micro model. -/
theorem initialization_eq_v1 (i : Coordinate pairs inner depth) :
    (initializationLaw pairs inner depth).map (Function.eval i) =
      CapriInitialization.V1.coordinateLaw (initCoordinate i) := by
  rw [initialization_marginal]
  rcases i with ⟨q,k⟩ | ⟨l, ⟨k,j⟩ | ⟨j,k⟩⟩ <;>
    simp [fanInVariance, initCoordinate, CapriInitialization.V1.coordinateLaw,
      Capri.Shape.width, Capri.Shape.headWidth, Capri.Shape.projectedWidth, CapriMini.Paired.width]

/-- Real-arithmetic Box–Muller values in native row-major order, with the same
SplitMix stream as the historical size sweep. -/
noncomputable def seededWeights (pairs inner depth : ℕ+) (seed : UInt32) :
    Weights pairs inner depth :=
  fun i => Reference.normalEntry (Reference.weightSeed seed)
    (CapriMini.Projected.coordinateOffset i) (fanInVariance i)

variable {C H : Type*} [Fintype C] [Fintype H]

noncomputable def activated (w : ProjectedLayer C H) (x : C → ℝ) : H → ℝ :=
  fun j => silu (dense w.up x j)

noncomputable def downRaw (w : ProjectedLayer C H) (x : C → ℝ) : C → ℝ :=
  dense w.down (rmsNorm epsilon (activated w x))

/-- One mask-675 block. Both RMS divisors include epsilon, including at zero. -/
noncomputable def block (gain : ℝ) (w : ProjectedLayer C H) (x : C → ℝ) : C → ℝ :=
  fun i => x i + gain * rmsNorm epsilon (downRaw w x) i

noncomputable def hidden (w : Weights pairs inner depth) (a b : Token) : Channel pairs → ℝ :=
  (layers w).foldl (fun x p => block (residualGain depth) p x) (tiedInput (rows w) a b)

noncomputable def logits (w : Weights pairs inner depth) (a b : Token) : Token → ℝ :=
  tiedReadout (rows w) (hidden w a b)

/-- Forward and reverse triangle inequalities for any residual perturbation. -/
theorem residual_interval (x v : C → ℝ) :
    l2 x - l2 v ≤ l2 (fun i => x i + v i) ∧
      l2 (fun i => x i + v i) ≤ l2 x + l2 v := by
  have h := l2_add_le (fun i => x i + v i) (fun i => -v i)
  have hn : l2 (fun i => -v i) = l2 v := norm_neg (WithLp.toLp 2 v)
  simp only [add_neg_cancel_right, hn] at h
  exact ⟨by linarith, l2_add_le _ _⟩

/-- Each normalized write can move the norm in either direction by at most
the residual gain times the square root of the width, for every checkpoint. -/
theorem fold_interval [Nonempty C] (gain : ℝ) (ws : List (ProjectedLayer C H)) (x : C → ℝ) :
    let radius := (ws.length : ℝ) * (|gain| * Real.sqrt (Fintype.card C : ℝ))
    let state := ws.foldl (fun v w => block gain w v) x
    l2 x - radius ≤ l2 state ∧ l2 state ≤ l2 x + radius := by
  induction ws generalizing x with
  | nil => simp
  | cons w ws ih =>
    dsimp only
    rw [List.foldl_cons, List.length_cons, Nat.cast_add, Nat.cast_one, add_mul, one_mul]
    have hb := residual_interval x (fun i => gain * rmsNorm epsilon (downRaw w x) i)
    change l2 x - _ ≤ l2 (block gain w x) ∧ l2 (block gain w x) ≤ _ at hb
    rw [l2_scale] at hb
    have hn := mul_le_mul_of_nonneg_left (normalized_l2_lt (downRaw w x)).le (abs_nonneg gain)
    obtain ⟨hl, hu⟩ := ih (block gain w x)
    constructor <;> linarith [hb.1, hb.2]

/-- Signed interval for each v1 logit, including the seeded four-block model. -/
theorem abs_logit_le (w : Weights pairs inner depth) (a b q : Token) :
    |logits w a b q| ≤ (Fintype.card (Channel pairs) : ℝ) *
      (2 + (depth : ℕ) * residualGain depth) := by
  let n : ℝ := Fintype.card (Channel pairs)
  have hn : 0 ≤ n := by dsimp [n]; positivity
  have hr (t) : l2 (rows w t) ≤ Real.sqrt n := (normalized_l2_lt _).le
  have ht := l2_add_le (rows w a) (rotate90 (rows w b))
  rw [l2_rotate90] at ht
  have hi := ht.trans (add_le_add (hr a) (hr b))
  change l2 (tiedInput (rows w) a b) ≤ _ at hi
  have hh := (fold_interval (residualGain depth) (layers w) (tiedInput (rows w) a b)).2
  rw [layers_length, abs_of_nonneg (gain_nonneg depth)] at hh
  have hh' : l2 (hidden w a b) ≤ (2 + (depth : ℕ) * residualGain depth) * Real.sqrt n := by
    change l2 (hidden w a b) ≤ _ at hh
    dsimp only [n] at *
    linarith only [hi, hh]
  calc
    _ ≤ l2 (hidden w a b) * l2 (rows w q) := abs_dot_le _ _
    _ ≤ ((2 + (depth : ℕ) * residualGain depth) * Real.sqrt n) * Real.sqrt n :=
      mul_le_mul hh' (hr q) (l2_nonneg _) (by have := gain_nonneg depth; positivity)
    _ = _ := by rw [mul_assoc, ← sq, Real.sq_sqrt hn, mul_comm]

example (seed : UInt32) (a b q : Token) :=
  abs_logit_le (seededWeights 8 16 4 seed) a b q

end Transformer.Rotate90.CapriMicro.V1
