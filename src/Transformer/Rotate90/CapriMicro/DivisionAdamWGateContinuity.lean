module

public import Transformer.Rotate90.CapriMicro.RowAdjointContinuity
public import Transformer.Rotate90.CapriMicro.DivisionAdamWFrozen

/-!
# Forward conditions for the frozen-moment continuation

Sources: `review/flat_spectrum.md`, *Minibatch AdamW on the same split*,
and the mask-675 reverse pass. Local gradient continuity follows by
testing only the realized ReLU preactivations of the scheduled rows.
The immediate jump needs no such condition because its rate can be
chosen positive at the first update.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Set
open scoped Topology

/-- Every realized Up preactivation on a scheduled batch is nonzero. -/
def divisionBatchNonzeroPreactivations (w : Weights 8 16 4) (batch : List (Fin 9312)) : Prop :=
  ∀ slot ∈ batch, let row := Reference.operands slot
    ∀ j i, CapriNorm.reluPreactivation w row.1 row.2 j i ≠ 0

private theorem continuousAt_sum_map {α ι : Type*} [TopologicalSpace α] {p : α}
    {f : ι → α → ℝ} (l : List ι) (h : ∀ j ∈ l, ContinuousAt (f j) p) :
    ContinuousAt (fun w => (l.map fun j => f j w).sum) p := by
  induction l with
  | nil => exact continuousAt_const
  | cons j l ih =>
    exact (h j (List.mem_cons_self ..)).add (ih fun k hk => h k (List.mem_cons_of_mem j hk))

/-- The implemented mean minibatch gradient is continuous under the
finite forward preactivation condition, including repeated slots. -/
theorem continuousAt_divisionBatchGradient {w : Weights 8 16 4} (batch : List (Fin 9312))
    (h : divisionBatchNonzeroPreactivations w batch) :
    ContinuousAt (fun v => divisionBatchGradient CapriMini.epsilon v batch) w := by
  apply continuousAt_pi.mpr
  intro i
  simp only [divisionBatchGradient, CapriNorm.WithEpsilon.rowGradient_default]
  apply ContinuousAt.div_const
  apply continuousAt_sum_map batch
  intro slot hs
  let row := Reference.operands slot
  exact continuousAt_pi.mp (CapriNorm.continuousAt_rowGradient row.1 row.2
    (division97Label row.1 row.2) (h slot hs)) i

/-- A frozen jump into an open region gives a convergent positive-rate
continuation if the scheduled preactivations are nonzero at update 2000. -/
theorem division_adamW_limit_mem_of_frozen_jump_of_nonzero_preactivations
    {S : Set (Weights 8 16 4)} (hS : IsOpen S) (n : ℕ) {jump : ℝ}
    (hjump : 0 < jump) (hmem : divisionAdamWFrozenJump n jump ∈ S)
    (hgate : ∀ k ≤ n, divisionBatchNonzeroPreactivations
      (divisionAdamWFrozenState 0).weights (divisionAdamWFrozenSample k).2) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ k, divisionAdamWContinuation rate k = some (state k)) ∧
      (∀ k, (state k).table = (divisionAdamWFrozenState 0).table) ∧
      (∀ k, 0 < rate k) ∧ Tendsto rate atTop (𝓝 0) ∧
      Tendsto (fun k => (state k).weights) atTop (𝓝 w) ∧ w ∈ S :=
  division_adamW_limit_mem_of_frozen_jump hS n hjump hmem fun k hk =>
    continuousAt_divisionBatchGradient _ (hgate k hk)

/-- A positive step that immediately enters an open region already uses
an admissible rate. A small geometric tail keeps the limiting weights
inside the region, including when the first batch has ReLU ties. -/
theorem division_adamW_limit_mem_of_immediate_jump {S : Set (Weights 8 16 4)} (hS : IsOpen S)
    {jump : ℝ} (hjump : 0 < jump) (hmem : divisionAdamWFrozenJump 0 jump ∈ S) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      rate 0 = jump ∧ (∀ k, divisionAdamWContinuation rate k = some (state k)) ∧
      (∀ k, (state k).table = (divisionAdamWFrozenState 0).table) ∧
      (∀ k, 0 < rate k) ∧ Tendsto rate atTop (𝓝 0) ∧
      Tendsto (fun k => (state k).weights) atTop (𝓝 w) ∧ w ∈ S := by
  obtain ⟨path, hprefix, _, hreach⟩ := divisionAdamWFrozenJump_reached 0 jump
  have hs : divisionAdamWContinuation (fun _ => jump) 1 = some (path 1) := by
    simpa only [Nat.not_lt_zero, ite_false] using hprefix 1
  have hpoint : (path 1).weights ∈ S := by rw [hreach]; exact hmem
  obtain ⟨rate, state, w, hrate, hrun, _, htable, hpos, hlim, hw, hwMem⟩ :=
    division_adamW_limit_mem_of_reached_open hS hs (fun _ _ => hjump) hpoint
  have hzero : state 0 = divisionAdamWFrozenState 0 :=
    Option.some.inj ((hrun 0).symm.trans (divisionAdamWFrozenState_spec 0))
  exact ⟨rate, state, w, hrate 0 (by decide), hrun,
    fun k => (htable k).trans ((htable 0).symm.trans (congrArg _ hzero)), hpos, hlim, hw, hwMem⟩

example (w : Weights 8 16 4) : ContinuousAt (fun v => divisionBatchGradient CapriMini.epsilon v []) w :=
  continuousAt_divisionBatchGradient [] fun _ h => (List.not_mem_nil h).elim

example (χ : MulChar (ZMod 97) ℂ)
    (h : divisionAdamWFrozenJump 0 100 ∈
      divisionStrictBounds (divisionObserved (divisionAdamWFrozenState 0).table) χ) :=
  division_adamW_limit_mem_of_immediate_jump (isOpen_divisionStrictBounds _ χ) (by norm_num) h

example (χ : MulChar (ZMod 97) ℂ)
    (hm : divisionAdamWFrozenJump 10 100 ∈
      divisionStrictBounds (divisionObserved (divisionAdamWFrozenState 0).table) χ)
    (hg : ∀ k ≤ 10, divisionBatchNonzeroPreactivations
      (divisionAdamWFrozenState 0).weights (divisionAdamWFrozenSample k).2) :=
  division_adamW_limit_mem_of_frozen_jump_of_nonzero_preactivations
    (isOpen_divisionStrictBounds _ χ) 10 (by norm_num) hm hg

end Transformer.Rotate90.CapriMicro
