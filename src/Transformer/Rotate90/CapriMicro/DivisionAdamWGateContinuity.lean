module

public import Transformer.Rotate90.CapriMicro.RowAdjointContinuity
public import Transformer.Rotate90.CapriMicro.DivisionAdamWFrozen

/-!
# Forward conditions for the frozen-moment continuation

Sources: `review/flat_spectrum.md`, *Minibatch AdamW on the same split*,
and the mask-675 reverse pass. Local gradient continuity follows from
stability of the realized ReLU pullbacks on the scheduled rows.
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

/-- The scheduled row gradients satisfy the three ReLU pullback cases
at each realized gate. The cotangents come from the actual row loss. -/
def divisionBatchReLUPullbacksStable (w : Weights 8 16 4) (batch : List (Fin 9312)) : Prop :=
  ∀ slot ∈ batch, let row := Reference.operands slot
    CapriNorm.rowPullbackGatesStable w row.1 row.2
      (CapriNorm.rowLossCotangent w row.1 row.2 (division97Label row.1 row.2))

theorem divisionBatchReLUPullbacksStable_of_nonzero {w : Weights 8 16 4} {batch : List (Fin 9312)}
    (h : divisionBatchNonzeroPreactivations w batch) : divisionBatchReLUPullbacksStable w batch :=
  fun slot hs j i => Or.inl (h slot hs j i)

private theorem continuousAt_sum_map {α ι : Type*} [TopologicalSpace α] {p : α}
    {f : ι → α → ℝ} (l : List ι) (h : ∀ j ∈ l, ContinuousAt (f j) p) :
    ContinuousAt (fun w => (l.map fun j => f j w).sum) p := by
  induction l with
  | nil => exact continuousAt_const
  | cons j l ih =>
    exact (h j (List.mem_cons_self ..)).add (ih fun k hk => h k (List.mem_cons_of_mem j hk))

/-- The implemented mean minibatch gradient is continuous when each
of its realized row pullbacks is stable, including repeated slots. -/
theorem continuousAt_divisionBatchGradient_of_stable_relu {w : Weights 8 16 4}
    (batch : List (Fin 9312)) (h : divisionBatchReLUPullbacksStable w batch) :
    ContinuousAt (fun v => divisionBatchGradient CapriMini.epsilon v batch) w := by
  apply continuousAt_pi.mpr
  intro i
  simp only [divisionBatchGradient, CapriNorm.WithEpsilon.rowGradient_default]
  apply ContinuousAt.div_const
  apply continuousAt_sum_map batch
  intro slot hs
  let row := Reference.operands slot
  exact continuousAt_pi.mp (CapriNorm.continuousAt_rowGradient_of_stable_relu row.1 row.2
    (division97Label row.1 row.2) (h slot hs)) i

/-- Nonzero forward preactivations also suffice for the batch mean. -/
theorem continuousAt_divisionBatchGradient {w : Weights 8 16 4} (batch : List (Fin 9312))
    (h : divisionBatchNonzeroPreactivations w batch) :
    ContinuousAt (fun v => divisionBatchGradient CapriMini.epsilon v batch) w :=
  continuousAt_divisionBatchGradient_of_stable_relu batch (divisionBatchReLUPullbacksStable_of_nonzero h)

/-- Local gradient continuity is invariant under the coupled fan-in
change of coordinates and the corresponding change of RMS epsilon. -/
theorem continuousAt_divisionBatchGradient_uniformScale_iff {c : ℝ} (hc : 0 < c) (eps : ℝ)
    (w : Weights 8 16 4) (batch : List (Fin 9312)) :
    ContinuousAt (fun v => divisionBatchGradient eps v batch) (fun j => c * w j) ↔
      ContinuousAt (fun v => divisionBatchGradient (eps / c ^ 2) v batch) w := by
  let scale (v : Weights 8 16 4) : Weights 8 16 4 := fun j => c * v j
  let unscale (v : Weights 8 16 4) : Weights 8 16 4 := fun j => v j / c
  have hcoord (j : Coordinate 8 16 4) : Continuous (fun v : Weights 8 16 4 => v j) :=
    continuous_apply j
  have hs : Continuous scale := continuous_pi fun j => by
    change Continuous (fun v : Weights 8 16 4 => c * v j)
    exact (hcoord j).const_mul c
  have hu : Continuous unscale := continuous_pi fun j => by
    change Continuous (fun v : Weights 8 16 4 => v j / c)
    exact (hcoord j).div_const c
  have hus (v : Weights 8 16 4) : unscale (scale v) = v := by
    funext j
    exact mul_div_cancel_left₀ _ hc.ne'
  have hsu (v : Weights 8 16 4) : scale (unscale v) = v := by
    funext j
    exact mul_div_cancel₀ _ hc.ne'
  have hg (v : Weights 8 16 4) (j : Coordinate 8 16 4) :
      divisionBatchGradient eps (scale v) batch j =
        divisionBatchGradient (eps / c ^ 2) v batch j / c :=
    divisionBatchGradient_uniformScale hc eps v batch j
  constructor
  · intro h
    have hcomp := h.comp (f := scale) hs.continuousAt
    apply continuousAt_pi.mpr
    intro j
    apply ((continuousAt_pi.mp hcomp j).const_mul c).congr
    exact Filter.Eventually.of_forall fun v => by
      change c * divisionBatchGradient eps (scale v) batch j = _
      rw [hg, mul_div_cancel₀ _ hc.ne']
  · intro h
    have h' : ContinuousAt (fun v => divisionBatchGradient (eps / c ^ 2) v batch) (unscale (scale w)) := by
      simpa only [hus] using h
    have hcomp := h'.comp (f := unscale) hu.continuousAt
    apply continuousAt_pi.mpr
    intro j
    apply ((continuousAt_pi.mp hcomp j).div_const c).congr
    exact Filter.Eventually.of_forall fun v => by
      change divisionBatchGradient (eps / c ^ 2) (unscale v) batch j / c = _
      rw [← hg, hsu]

/-- The fan-in model uses half the original RMS epsilon, and its true
minibatch gradient is continuous precisely where the rescaled native
batch gradient is continuous. -/
theorem continuousAt_divisionFanInBatchGradient_iff (s : DivisionAdamWState) (batch : List (Fin 9312)) :
    ContinuousAt (fun v => divisionBatchGradient (CapriMini.epsilon / 2) v batch) s.weights ↔
      ContinuousAt (fun v => divisionBatchGradient CapriMini.epsilon v batch)
        (s.rescale (Real.sqrt 2)).weights := by
  rw [DivisionAdamWState.weights_rescale]
  simpa only [Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)] using
    (continuousAt_divisionBatchGradient_uniformScale_iff (by positivity : 0 < Real.sqrt 2)
      CapriMini.epsilon s.weights batch).symm

example (w : Weights 8 16 4) (batch : List (Fin 9312)) (i : Coordinate 8 16 4) :=
  divisionBatchGradient_uniformScale (by norm_num : (0 : ℝ) < 2) CapriMini.epsilon w batch i

example (w : Weights 8 16 4) (batch : List (Fin 9312)) :=
  continuousAt_divisionBatchGradient_uniformScale_iff (by norm_num : (0 : ℝ) < 2)
    CapriMini.epsilon w batch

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

example (batch : List (Fin 9312)) :
    ContinuousAt (fun v : Weights 8 16 4 => divisionBatchGradient CapriMini.epsilon v batch) 0 := by
  apply continuousAt_divisionBatchGradient_of_stable_relu batch
  intro slot _
  exact CapriNorm.rowPullbackGatesStable_of_zero_down_at_ties _ _ _ _ (fun _ _ _ _ => rfl)

example (slot : Fin 9312) : ¬ divisionBatchNonzeroPreactivations 0 [slot] := by
  intro h
  apply h slot (List.mem_cons_self ..) 0 0
  unfold CapriNorm.reluPreactivation Landscape.Neural.dense
  exact Finset.sum_eq_zero fun i _ => mul_zero _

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
