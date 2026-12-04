module

public import Transformer.Rotate90.CapriMicro.V1Backward

/-!
# Bounds through the full Capri Micro v1 division stack

The native size sweep applies each stored layer once, in order. The backward
pass crosses them in reverse order. Each skip preserves its incoming
cotangent up to the local branch bound along this particular hidden trajectory.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.V1

open Scale
open CapriMini (residualGain)
open scoped InnerProduct

variable {C H : Type*} [Fintype C] [Fintype H]

/-- The actual hidden-state function with the weights fixed. -/
noncomputable def stack (g : ℝ) (ws : List (ProjectedLayer C H)) (x : Vec C) : Vec C :=
  ws.foldl (fun v w => vectorBlock g w v) x

theorem stack_eq_hidden {pairs inner depth : ℕ+} (w : Weights pairs inner depth) (a b : Token) :
    stack (residualGain depth) (CapriNorm.layers w)
      (WithLp.toLp 2 (Landscape.Neural.tiedInput (CapriNorm.rows w) a b)) =
      WithLp.toLp 2 (hidden w a b) := by
  let g := residualGain depth
  have h (ws : List (ProjectedLayer (Channel pairs) (Inner inner))) (x : Channel pairs → ℝ) :
      stack g ws (WithLp.toLp 2 x) = WithLp.toLp 2 (ws.foldl (fun v p => block g p v) x) := by
    induction ws generalizing x with
    | nil => rfl
    | cons p rest ih => exact ih (block g p x)
  exact h _ _

theorem stack_diff (g : ℝ) (ws : List (ProjectedLayer C H)) (x : Vec C) :
    DifferentiableAt ℝ (stack g ws) x := by
  induction ws generalizing x with
  | nil => exact differentiableAt_id
  | cons w rest ih =>
    exact (ih (vectorBlock g w x)).comp x (block_derivative g w x).differentiableAt

/-- Product of the upper or lower factors at the actual forward states. -/
noncomputable def stackFactor (upper : Bool) (g : ℝ) :
    List (ProjectedLayer C H) → Vec C → ℝ
  | [], _ => 1
  | w :: rest, x =>
    let k := |g| * branchBudget w x
    (if upper then 1 + k else max 0 (1-k)) * stackFactor upper g rest (vectorBlock g w x)

/-- Two-sided bound for the true reverse derivative of any segment, including
all four trained blocks. The lower product can vanish when a branch is large. -/
theorem stack_backward_interval (g : ℝ) (ws : List (ProjectedLayer C H)) (x u : Vec C) :
    stackFactor false g ws x * ‖u‖ ≤ ‖((fderiv ℝ (stack g ws) x)†) u‖ ∧
      ‖((fderiv ℝ (stack g ws) x)†) u‖ ≤ stackFactor true g ws x * ‖u‖ := by
  induction ws generalizing x with
  | nil =>
    change 1 * ‖u‖ ≤ ‖((fderiv ℝ id x)†) u‖ ∧ ‖((fderiv ℝ id x)†) u‖ ≤ 1 * ‖u‖
    simp [ContinuousLinearMap.adjoint_id]
  | cons w rest ih =>
    let y := vectorBlock g w x
    let v := ((fderiv ℝ (stack g rest) y)†) u
    have h := backward_interval g w x v
    have hd := fderiv_comp x (stack_diff g rest y) (block_derivative g w x).differentiableAt
    change fderiv ℝ (stack g (w :: rest)) x = _ at hd
    rw [hd, ContinuousLinearMap.adjoint_comp]
    change _ ≤ ‖((fderiv ℝ (vectorBlock g w) x)†) v‖ ∧
      ‖((fderiv ℝ (vectorBlock g w) x)†) v‖ ≤ _
    simp only [stackFactor, Bool.false_eq_true, ite_false, ite_true, mul_assoc]
    have hk : 0 ≤ branchBudget w x := (norm_nonneg _).trans (branch_norm_le w x)
    have hp : 0 ≤ 1 + |g| * branchBudget w x := by positivity
    exact ⟨(mul_le_mul_of_nonneg_left (ih y).1 (le_max_left _ _)).trans h.1,
      h.2.trans (mul_le_mul_of_nonneg_left (ih y).2 hp)⟩

/-- The terminal cotangent for one class logit is its normalized tied class row.
The bound applies to arbitrary checkpoints and operand tokens. -/
theorem logit_state_backward_interval {pairs inner depth : ℕ+}
    (w : Weights pairs inner depth) (a b q : Token) :
    let g := residualGain depth
    let ws := CapriNorm.layers w
    let x := WithLp.toLp 2 (Landscape.Neural.tiedInput (CapriNorm.rows w) a b)
    let u := WithLp.toLp 2 (CapriNorm.rows w q)
    stackFactor false g ws x * ‖u‖ ≤ ‖((fderiv ℝ (stack g ws) x)†) u‖ ∧
      ‖((fderiv ℝ (stack g ws) x)†) u‖ ≤ stackFactor true g ws x * ‖u‖ :=
  stack_backward_interval _ _ _ _

example (seed : UInt32) (a b q : Token) :=
  logit_state_backward_interval (seededWeights 8 16 4 seed) a b q

end Transformer.Rotate90.CapriMicro.V1
