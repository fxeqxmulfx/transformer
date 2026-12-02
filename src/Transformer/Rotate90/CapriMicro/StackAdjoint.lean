module

public import Transformer.Rotate90.CapriMicro.BlockAdjoint

/-!
# Backward bounds for the ordered capri-norm stack

Source: step 12 of “Normalization order and residual scaling matter” and
the two phases of `train_projected` in
`experiments/rotate90_analytic/src/stacks/program.rs`.
A layer's gradient uses its forward activation and the reverse gain of
the layers strictly above it.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.CapriNorm

open Landscape.Neural Scale
open CapriMini (epsilon residualGain)
open CapriMini.Paired (readoutAdjoint)

variable {C H : Type*} [Fintype C] [Fintype H]

/-- The forward state after a contiguous segment of the selected stack. -/
noncomputable def stackState (gain : ℝ) (blocks : List (ProjectedLayer C H)) (x : C → ℝ) :
    C → ℝ :=
  blocks.foldl (fun v w => projectedBlock epsilon gain firstTwelveSites w v) x

/-- Reverse a contiguous segment from a prescribed cotangent at its output. -/
noncomputable def stackInputPullback (gain : ℝ) (u : C → ℝ) :
    List (ProjectedLayer C H) → (C → ℝ) → C → ℝ
  | [], _ => u
  | w :: rest, x =>
    let y := projectedBlock epsilon gain firstTwelveSites w x
    (blockPullback gain w x (stackInputPullback gain u rest y)).input

/-- Product of the local backward bounds along the realized forward segment. -/
noncomputable def stackAmplification (gain : ℝ) :
    List (ProjectedLayer C H) → (C → ℝ) → ℝ
  | [], _ => 1
  | w :: rest, x =>
    blockAmplification gain w x *
      stackAmplification gain rest (projectedBlock epsilon gain firstTwelveSites w x)

theorem stackAmplification_nonneg (gain : ℝ) (blocks : List (ProjectedLayer C H)) (x : C → ℝ) :
    0 ≤ stackAmplification gain blocks x := by
  induction blocks generalizing x with
  | nil => exact zero_le_one
  | cons w rest ih => exact mul_nonneg (blockAmplification_nonneg gain w x) (ih _)

/-- The product bound for the mask-675 reverse pass through any segment. -/
theorem stackInputPullback_bound [Nonempty C] [Nonempty H] (gain : ℝ)
    (blocks : List (ProjectedLayer C H)) (x u : C → ℝ) :
    l2 (stackInputPullback gain u blocks x) ≤ stackAmplification gain blocks x * l2 u := by
  induction blocks generalizing x with
  | nil => simp only [stackInputPullback, stackAmplification, one_mul, le_refl]
  | cons w rest ih =>
    let y := projectedBlock epsilon gain firstTwelveSites w x
    let v := stackInputPullback gain u rest y
    change l2 (blockPullback gain w x v).input ≤
      (blockAmplification gain w x * stackAmplification gain rest y) * l2 u
    rw [mul_assoc]
    exact (blockPullback_bounds gain w x v).1.trans
      (mul_le_mul_of_nonneg_left (ih y) (blockAmplification_nonneg gain w x))

variable {pairs ffnWidth depth : ℕ+}

/-- The reverse pass starts by summing the normalized class rows weighted by
the supplied logit cotangents. -/
noncomputable def terminalCotangent (w : Weights pairs ffnWidth depth) (d : Token → ℝ) :
    Channel pairs → ℝ :=
  readoutAdjoint (rows w) d

theorem terminalCotangent_bound (w : Weights pairs ffnWidth depth) (d : Token → ℝ) :
    l2 (terminalCotangent w d) ≤ frobenius (rows w) * l2 d := by
  have h := l2_denseAdjoint_le (fun i q => rows w q i) d
  change l2 (terminalCotangent w d) ≤ _ at h
  rw [frobenius_eq, Finset.sum_comm, ← frobenius_eq] at h
  exact h

/-- Cotangent on the rotated operand sum before distributing it to the
two tied rows. -/
noncomputable def inputCotangent (w : Weights pairs ffnWidth depth) (a b : Token)
    (d : Token → ℝ) : Channel pairs → ℝ :=
  stackInputPullback (residualGain depth) (terminalCotangent w d) (layers w)
    (tiedInput (rows w) a b)

/-- Backward bound from the 97 logit cotangents to the rotated operand sum. -/
theorem inputCotangent_bound (w : Weights pairs ffnWidth depth) (a b : Token) (d : Token → ℝ) :
    let amp := stackAmplification (residualGain depth) (layers w) (tiedInput (rows w) a b)
    l2 (inputCotangent w a b d) ≤ amp * (frobenius (rows w) * l2 d) :=
  (stackInputPullback_bound _ _ _ _).trans
    (mul_le_mul_of_nonneg_left (terminalCotangent_bound w d) (stackAmplification_nonneg _ _ _))

/-- Forward state immediately before stored layer `j`. -/
noncomputable def layerInput (w : Weights pairs ffnWidth depth) (a b : Token)
    (j : Fin (depth : ℕ)) : Channel pairs → ℝ :=
  stackState (residualGain depth) ((layers w).take j.val) (tiedInput (rows w) a b)

/-- The cotangent supplied by the suffix strictly after stored layer `j`. -/
noncomputable def layerOutputCotangent (w : Weights pairs ffnWidth depth) (a b : Token)
    (d : Token → ℝ) (j : Fin (depth : ℕ)) : Channel pairs → ℝ :=
  let gain := residualGain depth
  let x := layerInput w a b j
  let y := projectedBlock epsilon gain firstTwelveSites (layer w j) x
  stackInputPullback gain (terminalCotangent w d) ((layers w).drop (j.val + 1)) y

/-- The two gradients for stored layer `j`, obtained by reversing the suffix
after that layer and then taking its local pullback. -/
noncomputable def layerPullback (w : Weights pairs ffnWidth depth) (a b : Token)
    (d : Token → ℝ) (j : Fin (depth : ℕ)) : BlockPullback (Channel pairs) (Inner ffnWidth) :=
  blockPullback (residualGain depth) (layer w j) (layerInput w a b j) (layerOutputCotangent w a b d j)

/-- The mask-675 gradient bound for each stored Up and Down matrix.
Only the later layers enter the product bounding its incoming cotangent. -/
theorem layerPullback_bounds (w : Weights pairs ffnWidth depth) (a b : Token) (d : Token → ℝ)
    (j : Fin (depth : ℕ)) :
    let gain := residualGain depth
    let x := layerInput w a b j
    let block := layer w j
    let y := projectedBlock epsilon gain firstTwelveSites block x
    let limit := stackAmplification gain ((layers w).drop (j.val + 1)) y *
      (frobenius (rows w) * l2 d)
    let g := layerPullback w a b d j
    frobenius g.up ≤ l2 x * upFactor gain block x * limit ∧
      frobenius g.down ≤ l2 (downInput block x) * downFactor gain block x * limit := by
  dsimp only
  let gain := residualGain depth
  let x := layerInput w a b j
  let block := layer w j
  let y := projectedBlock epsilon gain firstTwelveSites block x
  let rest := (layers w).drop (j.val + 1)
  let u := stackInputPullback gain (terminalCotangent w d) rest y
  have hu := (stackInputPullback_bound gain rest y (terminalCotangent w d)).trans
    (mul_le_mul_of_nonneg_left (terminalCotangent_bound w d) (stackAmplification_nonneg gain rest y))
  obtain ⟨_, hUp, hDown⟩ := blockPullback_bounds gain block x u
  exact ⟨hUp.trans (mul_le_mul_of_nonneg_left hu (mul_nonneg (l2_nonneg _) (upFactor_nonneg _ _ _))),
    hDown.trans (mul_le_mul_of_nonneg_left hu (mul_nonneg (l2_nonneg _) (downFactor_nonneg _ _ _)))⟩

example (w : Weights 16 32 128) (a b : Token) (d : Token → ℝ) :
    let amp := stackAmplification (residualGain 128) (layers w) (tiedInput (rows w) a b)
    l2 (inputCotangent w a b d) ≤ amp * (frobenius (rows w) * l2 d) :=
  inputCotangent_bound w a b d

end Transformer.Rotate90.CapriMicro.CapriNorm
