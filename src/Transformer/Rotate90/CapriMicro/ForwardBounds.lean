module

public import Transformer.Rotate90.CapriMicro.NormBounds

/-!
# Forward bounds for capri-norm

Source: step 12 of “Normalization order and residual scaling matter”
and `projected_forward` in `experiments/rotate90_analytic/src/stacks/program.rs`.
Each normalized write adds at most the same Euclidean length, and each tied
readout row has Euclidean norm below the square root of the residual width.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.CapriNorm

open Landscape.Neural Scale
open CapriMini (epsilon residualGain)

variable {C H : Type*} [Fintype C] [Fintype H] [Nonempty C]

/-- The raw Up output and the ReLU and Down inputs at the selected sites. -/
noncomputable def rectified (w : ProjectedLayer C H) (x : C → ℝ) : H → ℝ :=
  fun j => max 0 (dense w.up x j)

noncomputable def downInput (w : ProjectedLayer C H) (x : C → ℝ) : H → ℝ :=
  rmsNorm epsilon (rectified w x)

omit [Nonempty C] in
/-- The normalized activation passed to Down has RMS below one. -/
theorem downInput_bound [Nonempty H] (w : ProjectedLayer C H) (x : C → ℝ) :
    l2 (downInput w x) < Real.sqrt (Fintype.card H : ℝ) :=
  normalized_l2_lt _

/-- With the mask-675 unnormalized skip, each block can grow the state
by at most the gain times the square root of the residual width. -/
theorem block_l2_le (gain : ℝ) (w : ProjectedLayer C H) (x : C → ℝ) :
    l2 (projectedBlock epsilon gain firstTwelveSites w x) ≤
      l2 x + |gain| * Real.sqrt (Fintype.card C : ℝ) := by
  rw [projectedBlock_firstTwelve_eq]
  refine (l2_add_le _ _).trans ?_
  rw [l2_scale]
  exact add_le_add le_rfl
    (mul_le_mul_of_nonneg_left (normalized_l2_lt (dense w.down (downInput w x))).le (abs_nonneg gain))

theorem fold_l2_le (gain : ℝ) (blocks : List (ProjectedLayer C H)) (x : C → ℝ) :
    l2 (blocks.foldl (fun v w => projectedBlock epsilon gain firstTwelveSites w v) x) ≤
      l2 x + blocks.length * (|gain| * Real.sqrt (Fintype.card C : ℝ)) := by
  induction blocks generalizing x with
  | nil => simp
  | cons w blocks ih =>
    rw [List.foldl_cons, List.length_cons, Nat.cast_add, Nat.cast_one]
    calc
      _ ≤ l2 (projectedBlock epsilon gain firstTwelveSites w x) +
          blocks.length * (|gain| * Real.sqrt (Fintype.card C : ℝ)) := ih _
      _ ≤ _ := by
        simpa only [add_mul, one_mul, add_left_comm, add_comm, add_assoc] using
          add_le_add_right (block_l2_le gain w x)
            (blocks.length * (|gain| * Real.sqrt (Fintype.card C : ℝ)))

/-- The displacement from the operand sum is bounded by the total
length available to the residual writes. -/
theorem fold_displacement_l2_le_at_epsilon {eps : ℝ} (heps : 0 < eps)
    (gain : ℝ) (blocks : List (ProjectedLayer C H)) (x : C → ℝ) :
    l2 (fun i => (blocks.foldl (fun v w =>
      projectedBlock eps gain firstTwelveSites w v) x) i - x i) ≤
      blocks.length * (|gain| * Real.sqrt (Fintype.card C : ℝ)) := by
  induction blocks generalizing x with
  | nil => simp [l2_eq]
  | cons w blocks ih =>
    rw [List.foldl_cons, List.length_cons, Nat.cast_add, Nat.cast_one, add_mul, one_mul]
    let y := projectedBlock eps gain firstTwelveSites w x
    let z := blocks.foldl (fun v block => projectedBlock eps gain firstTwelveSites block v) y
    have he : (fun i => z i - x i) = fun i => (z i - y i) + (y i - x i) := by
      funext i
      ring
    have hw : l2 (fun i => y i - x i) ≤ |gain| * Real.sqrt (Fintype.card C : ℝ) := by
      dsimp only [y]
      rw [projectedBlock_firstTwelve_eq]
      change l2 (fun i => x i + gain * rmsNorm eps
        (dense w.down (rmsNorm eps (rectified w x))) i - x i) ≤ _
      simp only [add_sub_cancel_left, l2_scale]
      exact mul_le_mul_of_nonneg_left
        (normalized_l2_lt_of_epsilon heps (dense w.down (rmsNorm eps (rectified w x)))).le (abs_nonneg gain)
    change l2 (fun i => z i - x i) ≤ _
    rw [he]
    exact (l2_add_le _ _).trans (add_le_add (ih y) hw)

theorem fold_displacement_l2_le (gain : ℝ) (blocks : List (ProjectedLayer C H)) (x : C → ℝ) :
    l2 (fun i => (blocks.foldl (fun v w =>
      projectedBlock epsilon gain firstTwelveSites w v) x) i - x i) ≤
      blocks.length * (|gain| * Real.sqrt (Fintype.card C : ℝ)) :=
  fold_displacement_l2_le_at_epsilon (by norm_num [epsilon]) gain blocks x


variable {pairs ffnWidth depth : ℕ+}

theorem gain_nonneg (depth : ℕ+) : 0 ≤ residualGain depth := by
  unfold residualGain
  positivity

/-- The mask-675 state is bounded by the two normalized operand rows plus
one bounded write per layer. The quarter-turn preserves Euclidean norm. -/
theorem hidden_l2_le (w : Weights pairs ffnWidth depth) (a b : Token) :
    l2 (hidden w a b) ≤
      (2 + (depth : ℕ) * residualGain depth) *
        Real.sqrt (Fintype.card (Channel pairs) : ℝ) := by
  change l2 ((layers w).foldl (fun v block =>
    projectedBlock epsilon (residualGain depth) firstTwelveSites block v)
    (tiedInput (rows w) a b)) ≤ _
  have hin := l2_add_le (rows w a) (rotate90 (rows w b))
  rw [l2_rotate90] at hin
  have ha := (normalized_l2_lt (CapriMini.Projected.embedding w a)).le
  have hb := (normalized_l2_lt (CapriMini.Projected.embedding w b)).le
  have h := fold_l2_le (residualGain depth) (layers w) (tiedInput (rows w) a b)
  rw [layers_length, abs_of_nonneg (gain_nonneg depth)] at h
  calc
    _ ≤ _ := h
    _ ≤ _ := by
      have ht := hin.trans (add_le_add ha hb)
      change l2 (tiedInput (rows w) a b) ≤ _ at ht
      convert add_le_add_right ht ((depth : ℕ) *
        (residualGain depth * Real.sqrt (Fintype.card (Channel pairs) : ℝ))) using 1 <;> ring

/-- At mask 675 the hidden state can move away from the tied operand sum
only by the total contribution of the normalized residual writes. -/
theorem hidden_displacement_l2_le (w : Weights pairs ffnWidth depth) (a b : Token) :
    l2 (fun i => hidden w a b i - tiedInput (rows w) a b i) ≤
      (depth : ℕ) * (residualGain depth * Real.sqrt (Fintype.card (Channel pairs) : ℝ)) := by
  have h := fold_displacement_l2_le (residualGain depth) (layers w) (tiedInput (rows w) a b)
  rwa [layers_length, abs_of_nonneg (gain_nonneg depth)] at h

example (w : Weights 8 16 4) (a b : Token) :=
  hidden_displacement_l2_le w a b

/-- A weight-independent interval for each of the 97 mask-675 logits.
It retains the width and depth of the selected residual stack. -/
theorem abs_logit_le (w : Weights pairs ffnWidth depth) (a b q : Token) :
    |logits w a b q| ≤
      (Fintype.card (Channel pairs) : ℝ) * (2 + (depth : ℕ) * residualGain depth) := by
  let n : ℝ := Fintype.card (Channel pairs)
  have hn : 0 ≤ n := by dsimp [n]; positivity
  have hrow : l2 (rows w q) ≤ Real.sqrt n := (normalized_l2_lt _).le
  calc
    |logits w a b q| ≤ l2 (hidden w a b) * l2 (rows w q) := abs_dot_le _ _
    _ ≤ ((2 + (depth : ℕ) * residualGain depth) * Real.sqrt n) * Real.sqrt n :=
      mul_le_mul (hidden_l2_le w a b) hrow (l2_nonneg _) (by
        have hg := gain_nonneg depth
        positivity)
    _ = _ := by
      rw [mul_assoc, ← sq, Real.sq_sqrt hn, mul_comm]


example (w : Weights 16 32 128) (a b q : Token) : |logits w a b q| ≤ 320 := by
  have hs : Real.sqrt (2 * ((128 : ℕ) : ℝ)) = 16 := by
    rw [show (2 * ((128 : ℕ) : ℝ)) = 16 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  have h := abs_logit_le w a b q
  change |logits w a b q| ≤ (Fintype.card (Channel 16) : ℝ) *
    (2 + ((128 : ℕ) : ℝ) * (1 / Real.sqrt (2 * ((128 : ℕ) : ℝ)))) at h
  rw [hs] at h
  norm_num [CapriMini.Paired.Channel, Channels, Fintype.card_prod, Fintype.card_fin] at h
  exact h

end Transformer.Rotate90.CapriMicro.CapriNorm
