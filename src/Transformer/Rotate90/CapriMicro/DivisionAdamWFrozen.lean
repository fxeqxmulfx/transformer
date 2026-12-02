module

public import Transformer.Rotate90.CapriMicro.DivisionAdamWRatePerturbation
public import Transformer.Grokking.AdamW.MomentFeedback

/-!
# Reachability along directions obtained with frozen weights

Source: `review/flat_spectrum.md`, *Minibatch AdamW on the same split*.
A zero-rate prefix after update 2000 leaves the weights fixed and lets
the sampler and both AdamW moments run on those weights. The next rate
can take one step on the resulting affine ray. Local gradient continuity
and a strict endpoint transfer this construction to positive rates.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Set Grokking.AdamW
open scoped Topology

/-- The native adaptive direction after inserting the scheduled batch gradient,
with decoupled weight decay still to be applied. -/
noncomputable def divisionAdamWDirection (s : DivisionAdamWState) (batch : List (Fin 9312)) :
    Weights 8 16 4 := fun i =>
  let old := s.optimizer i
  nextBufferDirection (9 / 10) (98 / 100) (1 / 100000000) old.moment old.variance
    (divisionBatchGradient CapriMini.epsilon s.weights batch i) old.clock

/-- With the old state and scheduled batch fixed, varying the rate traces
an affine line in the packed weights. The update uses the retained buffers. -/
theorem divisionAdamWStep_weights_affine {rate : ℝ} {completed : ℕ} {s next : DivisionAdamWState}
    {sampler : Reference.Shuffle CapriMini.fullTraining.rows} {batch : List (Fin 9312)}
    (hb : CapriMini.scheduledBatch CapriMini.fullTraining completed s.table s.sampler =
      some (sampler, batch)) (hstep : divisionAdamWStepWithRate rate completed s = some next) :
    next.weights = fun i => s.weights i - rate * (s.weights i / 100 + divisionAdamWDirection s batch i) := by
  have h := Option.some.inj (hstep.symm.trans (divisionAdamWStep_eq_some_of_batch _ _ _ _ _ hb))
  rw [h]
  funext i
  simp only [DivisionAdamWState.weights, divisionAdamWDirection, scalarNativeStep]
  ring

/-- The original feasible state and sampler, continued at zero rate. -/
noncomputable def divisionAdamWFrozenState (t : ℕ) : DivisionAdamWState :=
  (divisionAdamWContinuation_total (fun _ => 0) t).choose

theorem divisionAdamWFrozenState_spec (t : ℕ) :
    divisionAdamWContinuation (fun _ => 0) t = some (divisionAdamWFrozenState t) :=
  (divisionAdamWContinuation_total (fun _ => 0) t).choose_spec

/-- Next sampler state and the actual slots chosen with these frozen weights. -/
noncomputable def divisionAdamWFrozenSample (t : ℕ) :
    Reference.Shuffle CapriMini.fullTraining.rows × List (Fin 9312) :=
  (CapriMini.scheduledBatch_total CapriMini.fullTraining (2000 + t)
    (divisionAdamWFrozenState t).table (divisionAdamWFrozenState t).sampler).choose

theorem divisionAdamWFrozenSample_spec (t : ℕ) :
    CapriMini.scheduledBatch CapriMini.fullTraining (2000 + t)
      (divisionAdamWFrozenState t).table (divisionAdamWFrozenState t).sampler =
      some (divisionAdamWFrozenSample t) :=
  (CapriMini.scheduledBatch_total CapriMini.fullTraining (2000 + t)
    (divisionAdamWFrozenState t).table (divisionAdamWFrozenState t).sampler).choose_spec

/-- Mean gradient of the actual minibatch at the weights reached at update 2000. -/
noncomputable def divisionAdamWFrozenGradient (t : ℕ) : Weights 8 16 4 :=
  divisionBatchGradient CapriMini.epsilon (divisionAdamWFrozenState 0).weights
    (divisionAdamWFrozenSample t).2

private theorem frozenState_step (t : ℕ) :
    divisionAdamWStepWithRate 0 (2000 + t) (divisionAdamWFrozenState t) =
      some (divisionAdamWFrozenState (t + 1)) :=
  divisionAdamWContinuation_step divisionAdamWFrozenState_spec t

private theorem frozenOptimizer (t : ℕ) : ∀ i : Coordinate 8 16 4,
    (divisionAdamWFrozenState t).optimizer i =
      ⟨(divisionAdamWFrozenState 0).weights i,
        momentAt (9 / 10) (fun k => divisionAdamWFrozenGradient k i)
          ((divisionAdamWFrozenState 0).optimizer i).moment t,
        momentAt (98 / 100) (fun k => (divisionAdamWFrozenGradient k i) ^ 2)
          ((divisionAdamWFrozenState 0).optimizer i).variance t,
        ((divisionAdamWFrozenState 0).optimizer i).clock + t⟩ := by
  induction t with
  | zero =>
    intro i
    unfold DivisionAdamWState.weights
    cases (divisionAdamWFrozenState 0).optimizer i
    rfl
  | succ t ih =>
    intro i
    have hw : (divisionAdamWFrozenState t).weights = (divisionAdamWFrozenState 0).weights := by
      funext j
      have h := congrArg ScalarState.parameter (ih j)
      exact h
    have h := Option.some.inj ((frozenState_step t).symm.trans
      (divisionAdamWStep_eq_some_of_batch 0 _ _ _ _ (divisionAdamWFrozenSample_spec t)))
    have hi := congrArg (fun s : DivisionAdamWState => s.optimizer i) h
    change _ = scalarNativeStep (9 / 10) (98 / 100) (1 / 100000000) (1 / 100) 0
      ((divisionAdamWFrozenState t).optimizer i)
      (divisionBatchGradient CapriMini.epsilon (divisionAdamWFrozenState t).weights
        (divisionAdamWFrozenSample t).2 i) at hi
    rw [hi, hw, ih i]
    simp only [scalarNativeStep, momentAt, divisionAdamWFrozenGradient, zero_mul, sub_zero, one_mul,
      Nat.add_assoc]

/-- The zero-rate continuation retains the weights at the schedule boundary. -/
theorem divisionAdamWFrozenWeights (t : ℕ) :
    (divisionAdamWFrozenState t).weights = (divisionAdamWFrozenState 0).weights := by
  funext i
  have h := congrArg ScalarState.parameter (frozenOptimizer t i)
  exact h

/-- Each inherited moment enters with a geometric factor. The remaining
moment terms come from the subsequently scheduled minibatches at fixed weights.
The clock includes every insertion. -/
theorem divisionAdamWFrozenBuffers (t : ℕ) (i : Coordinate 8 16 4) :
    (divisionAdamWFrozenState t).optimizer i =
      ⟨(divisionAdamWFrozenState 0).weights i,
        firstMomentAt (9 / 10) (fun k => divisionAdamWFrozenGradient k i) t +
          (9 / 10 : ℝ) ^ t * ((divisionAdamWFrozenState 0).optimizer i).moment,
        secondMomentAt (98 / 100) (fun k => divisionAdamWFrozenGradient k i) t +
          (98 / 100 : ℝ) ^ t * ((divisionAdamWFrozenState 0).optimizer i).variance,
        ((divisionAdamWFrozenState 0).optimizer i).clock + t⟩ := by
  rw [frozenOptimizer, moment_initial_superposition, moment_initial_superposition]
  rfl

/-- Weights of a step of size `jump` after `t` frozen updates. -/
noncomputable def divisionAdamWFrozenJump (t : ℕ) (jump : ℝ) : Weights 8 16 4 := fun i =>
  let w := (divisionAdamWFrozenState 0).weights i
  w - jump * (w / 100 + divisionAdamWDirection (divisionAdamWFrozenState t)
    (divisionAdamWFrozenSample t).2 i)

/-- At the reciprocal of the decoupled decay the direct old-weight term
cancels. The adaptive direction still uses the original frozen weights. -/
theorem divisionAdamWFrozenJump_at_reciprocal_decay (t : ℕ) :
    divisionAdamWFrozenJump t 100 = fun i =>
      -100 * divisionAdamWDirection (divisionAdamWFrozenState t) (divisionAdamWFrozenSample t).2 i := by
  funext i
  unfold divisionAdamWFrozenJump
  ring

/-- The exact run with a zero-rate wait and a jump is frozen up to the jump
and then reaches the stated point on the affine ray. -/
theorem divisionAdamWFrozenJump_reached (t : ℕ) (jump : ℝ) :
    let rates (k : ℕ) := if k < t then 0 else jump
    ∃ state : ℕ → DivisionAdamWState,
      (∀ k, divisionAdamWContinuation rates k = some (state k)) ∧
      (∀ k ≤ t, state k = divisionAdamWFrozenState k) ∧
      (state (t + 1)).weights = divisionAdamWFrozenJump t jump := by
  let rates (k : ℕ) := if k < t then 0 else jump
  choose state hstate using divisionAdamWContinuation_total rates
  have hfrozen (k : ℕ) (hk : k ≤ t) : state k = divisionAdamWFrozenState k := by
    apply Option.some.inj
    rw [← hstate k, ← divisionAdamWFrozenState_spec,
      divisionAdamWContinuation_eq_of_rates k (fun j hj => ite_eq_left (hj.trans_le hk))]
  have hstep : divisionAdamWStepWithRate jump (2000 + t) (divisionAdamWFrozenState t) =
      some (state (t + 1)) := by
    have h := divisionAdamWContinuation_step hstate t
    rw [show rates t = jump by simp [rates], hfrozen t le_rfl] at h
    exact h
  have htarget : (state (t + 1)).weights = divisionAdamWFrozenJump t jump := by
    rw [divisionAdamWStep_weights_affine (divisionAdamWFrozenSample_spec t) hstep]
    simp only [divisionAdamWFrozenWeights]
    rfl
  exact ⟨state, hstate, hfrozen, htarget⟩

/-- If the affine ray after a finite frozen wait enters an open region, so
does a continuation with strictly positive rates and a convergent tail.
Gradient continuity is needed only for the minibatches read before and at
the jump, at the single weight vector at update 2000. -/
theorem division_adamW_limit_mem_of_frozen_jump {S : Set (Weights 8 16 4)} (hS : IsOpen S)
    (t : ℕ) {jump : ℝ} (hjump : 0 < jump) (hmem : divisionAdamWFrozenJump t jump ∈ S)
    (hgrad : ∀ k ≤ t, ContinuousAt
      (fun w => divisionBatchGradient CapriMini.epsilon w (divisionAdamWFrozenSample k).2)
      (divisionAdamWFrozenState 0).weights) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ k, divisionAdamWContinuation rate k = some (state k)) ∧
      (∀ k, (state k).table = (divisionAdamWFrozenState 0).table) ∧
      (∀ k, 0 < rate k) ∧ Tendsto rate atTop (𝓝 0) ∧
      Tendsto (fun k => (state k).weights) atTop (𝓝 w) ∧ w ∈ S := by
  let rates (k : ℕ) := if k < t then 0 else jump
  obtain ⟨state, hstate, hfrozen, htarget⟩ := divisionAdamWFrozenJump_reached t jump
  have hnonneg (k : ℕ) : 0 ≤ rates k := by
    unfold rates
    split <;> positivity
  have hnear (k : ℕ) (hk : k < t + 1) (sampler : Reference.Shuffle CapriMini.fullTraining.rows)
      (batch : List (Fin 9312))
      (hb : CapriMini.scheduledBatch CapriMini.fullTraining (2000 + k) (state k).table (state k).sampler =
        some (sampler, batch)) :
      ContinuousAt (fun w => divisionBatchGradient CapriMini.epsilon w batch) (state k).weights := by
    rw [hfrozen k (Nat.le_of_lt_succ hk), divisionAdamWFrozenWeights]
    rw [hfrozen k (Nat.le_of_lt_succ hk), divisionAdamWFrozenSample_spec] at hb
    have hbatch : (divisionAdamWFrozenSample k).2 = batch := congrArg Prod.snd (Option.some.inj hb)
    simpa only [hbatch] using hgrad k (Nat.le_of_lt_succ hk)
  obtain ⟨δ, _, next, hpos, hnext, hnextMem⟩ := divisionAdamW_positive_prefix_of_nonneg
    hS rates (t + 1) state hstate (fun k _ => hnonneg k) (htarget.symm ▸ hmem) hnear
  obtain ⟨rate, path, w, _, hrun, _, htable, hrate, hlim, hw, hwMem⟩ :=
    division_adamW_limit_mem_of_reached_open hS hnext hpos hnextMem
  have hzero : path 0 = divisionAdamWFrozenState 0 :=
    Option.some.inj ((hrun 0).symm.trans (divisionAdamWFrozenState_spec 0))
  exact ⟨rate, path, w, hrun, fun k => (htable k).trans ((htable 0).symm.trans (congrArg _ hzero)),
    hrate, hlim, hw, hwMem⟩

example := divisionAdamWStep_weights_affine (divisionAdamWFrozenSample_spec 3) (frozenState_step 3)

example (χ : MulChar (ZMod 97) ℂ)
    (hmem : divisionAdamWFrozenJump 10 100 ∈
      divisionStrictBounds (divisionObserved (divisionAdamWFrozenState 0).table) χ)
    (hgrad : ∀ k ≤ 10, ContinuousAt
      (fun w => divisionBatchGradient CapriMini.epsilon w (divisionAdamWFrozenSample k).2)
      (divisionAdamWFrozenState 0).weights) :=
  division_adamW_limit_mem_of_frozen_jump (isOpen_divisionStrictBounds _ χ) 10 (by norm_num) hmem hgrad

end Transformer.Rotate90.CapriMicro
