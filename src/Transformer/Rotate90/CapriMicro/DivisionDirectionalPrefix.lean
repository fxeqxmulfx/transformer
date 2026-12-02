module

public import Transformer.Rotate90.CapriMicro.DivisionDirectionalGradient
public import Transformer.Rotate90.CapriMicro.DivisionFrozenEpoch

/-!
# Right limits of the native AdamW prefix with opening gates

Source: `review/flat_spectrum.md`, *Minibatch AdamW on the same split*.
The first batch uses its actual gradient at the fixed starting
weights. For later batches the preceding tangent determines the
right gradient limit. Insert that limit into both native buffers
with the retained clock, and add the resulting weight velocity.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Set Grokking.AdamW
open scoped Topology

/-- Limiting buffers and first-order weight displacement from positive scales. -/
structure DivisionDirectionalPrefixState where
  optimizer : Coordinate 8 16 4 → ScalarState
  velocity : Weights 8 16 4

/-- The first batch is evaluated at a constant input for every scale. -/
noncomputable def divisionDirectionalPrefixGradient (k : ℕ) (u : Weights 8 16 4) : Weights 8 16 4 :=
  if k = 0 then divisionAdamWFrozenGradient k else
    divisionDirectionalBatchGradient (divisionAdamWFrozenState 0).weights u (divisionAdamWFrozenSample k).2

/-- The native rate velocity at the original weights with the indicated
retained buffers, clock and limiting gradient. -/
noncomputable def divisionDirectionalStepVelocity (optimizer : Coordinate 8 16 4 → ScalarState)
    (g : Weights 8 16 4) : Weights 8 16 4 := fun i =>
  let s := optimizer i
  Neg.neg ((divisionAdamWFrozenState 0).weights i / 100 +
    nextBufferDirection (9 / 10) (98 / 100) (1 / 100000000) s.moment s.variance (g i) s.clock)

/-- The causal recurrence at scale zero approached from the right. -/
noncomputable def divisionDirectionalPrefix (coeff : ℕ → ℝ) : ℕ → DivisionDirectionalPrefixState
  | 0 => ⟨(divisionAdamWFrozenState 0).optimizer, 0⟩
  | k + 1 =>
    let s := divisionDirectionalPrefix coeff k
    let g := divisionDirectionalPrefixGradient k s.velocity
    ⟨fun i => scalarNativeStep (9 / 10) (98 / 100) (1 / 100000000) (1 / 100) 0 (s.optimizer i) (g i),
      fun i => s.velocity i + coeff k * divisionDirectionalStepVelocity s.optimizer g i⟩

theorem divisionDirectionalPrefix_clock (coeff : ℕ → ℝ) (k : ℕ) (i : Coordinate 8 16 4) :
    ((divisionDirectionalPrefix coeff k).optimizer i).clock = ((divisionAdamWFrozenState k).optimizer i).clock := by
  induction k with
  | zero => rfl
  | succ k ih =>
    rw [divisionAdamWFrozenState_succ]
    exact congrArg (· + 1) ih

/-- The two prefix descriptions coincide at the first update. -/
theorem divisionDirectionalPrefix_first_velocity (coeff : ℕ → ℝ) :
    (divisionDirectionalPrefix coeff 1).velocity = divisionAdamWPrefixVelocity coeff 1 := by
  funext i
  simp only [divisionDirectionalPrefix, divisionDirectionalPrefixGradient, ite_true,
    divisionDirectionalStepVelocity, divisionAdamWPrefixVelocity, Pi.zero_apply, zero_add,
    Finset.sum_range_one, divisionAdamWFrozenVelocity, divisionAdamWDirection, divisionAdamWFrozenGradient]

/-- The limiting native moments need not be their values at scale zero.
Both limits and the weight tangent are given by the causal recurrence. -/
theorem divisionAdamW_directional_prefix_limits (coeff : ℕ → ℝ) {path : ℝ → ℕ → DivisionAdamWState}
    (hpath : ∀ x k, divisionAdamWContinuation (divisionAdamWPrefixRate coeff x) k = some (path x k))
    (n : ℕ) (hres : ∀ k < n, 0 < k → divisionBatchReLUDirectionsResolved
      (divisionAdamWFrozenState 0).weights (divisionDirectionalPrefix coeff k).velocity
      (divisionAdamWFrozenSample k).2) :
    let s := divisionDirectionalPrefix coeff n
    (∀ i, HasDerivWithinAt (fun x => (path x n).weights i) (s.velocity i) (Ioi 0) 0) ∧
      (∀ i, Tendsto (fun x => ((path x n).optimizer i).moment) (𝓝[>] (0 : ℝ)) (𝓝 (s.optimizer i).moment)) ∧
      (∀ i, Tendsto (fun x => ((path x n).optimizer i).variance) (𝓝[>] (0 : ℝ)) (𝓝 (s.optimizer i).variance)) := by
  dsimp only
  induction n with
  | zero =>
    refine ⟨fun i => ?_, fun i => ?_, fun i => ?_⟩
    · simpa only [divisionDirectionalPrefix, Pi.zero_apply, divisionAdamWPrefixState_initial coeff hpath]
        using hasDerivWithinAt_const 0 (Ioi 0) ((divisionAdamWFrozenState 0).weights i)
    · simp only [divisionDirectionalPrefix, divisionAdamWPrefixState_initial coeff hpath]
      exact tendsto_const_nhds
    · simp only [divisionDirectionalPrefix, divisionAdamWPrefixState_initial coeff hpath]
      exact tendsto_const_nhds
  | succ n ih =>
    obtain ⟨hw, hm, hv⟩ := ih fun k hk => hres k (hk.trans (Nat.lt_succ_self n))
    let s := divisionDirectionalPrefix coeff n
    let g := divisionDirectionalPrefixGradient n s.velocity
    let batch := (divisionAdamWFrozenSample n).2
    let grad (x : ℝ) := divisionBatchGradient CapriMini.epsilon (path x n).weights batch
    have hbase := divisionAdamWPrefix_weights_zero coeff hpath n
    have hgrad : Tendsto grad (𝓝[>] (0 : ℝ)) (𝓝 g) := by
      by_cases hn : n = 0
      · subst n
        simp only [g, divisionDirectionalPrefixGradient, divisionAdamWFrozenGradient,
          grad, batch, divisionAdamWPrefixState_initial coeff hpath]
        exact tendsto_const_nhds
      · have h := tendsto_divisionBatchGradient_right hw batch (by
          rw [hbase]
          exact hres n (Nat.lt_succ_self n) (Nat.pos_of_ne_zero hn))
        simpa only [grad, g, divisionDirectionalPrefixGradient, ite_eq_right hn, hbase, batch] using h
    have hb (x : ℝ) : CapriMini.scheduledBatch CapriMini.fullTraining (2000 + n)
        (path x n).table (path x n).sampler = some ((divisionAdamWFrozenSample n).1, batch) := by
      have hdata := divisionAdamWContinuation_data_eq hpath x n
      rw [hdata.1, hdata.2.1, divisionAdamWPrefixState_zero coeff hpath]
      simpa only [batch, Prod.eta] using divisionAdamWFrozenSample_spec n
    let optimizer (x : ℝ) i := scalarNativeStep (9 / 10) (98 / 100) (1 / 100000000) (1 / 100)
      (divisionAdamWPrefixRate coeff x n) ((path x n).optimizer i) (grad x i)
    have hnext (x : ℝ) : path x (n + 1) =
        {path x n with sampler := (divisionAdamWFrozenSample n).1, optimizer := optimizer x} :=
      Option.some.inj ((divisionAdamWContinuation_step (hpath x) n).symm.trans
        (divisionAdamWStep_eq_some_of_batch _ _ _ _ _ (hb x)))
    have hg (i : Coordinate 8 16 4) : Tendsto (fun x => grad x i) (𝓝[>] (0 : ℝ)) (𝓝 (g i)) :=
      tendsto_pi_nhds.mp hgrad i
    refine ⟨fun i => ?_, fun i => ?_, fun i => ?_⟩
    · have hclock (x : ℝ) : ((path x n).optimizer i).clock = (s.optimizer i).clock := by
        rw [(divisionAdamWContinuation_data_eq hpath x n).2.2 i, divisionAdamWPrefixState_zero coeff hpath,
          divisionDirectionalPrefix_clock]
      have hd : Tendsto (fun x => divisionAdamWDirection (path x n) batch i) (𝓝[>] (0 : ℝ))
          (𝓝 (nextBufferDirection (9 / 10) (98 / 100) (1 / 100000000)
            (s.optimizer i).moment (s.optimizer i).variance (g i) (s.optimizer i).clock)) := by
        simpa only [divisionAdamWDirection, hclock, grad] using
          tendsto_divisionBufferDirection (hm i) (hv i) (hg i) (s.optimizer i).clock
      let D (x : ℝ) := -((path x n).weights i / 100 + divisionAdamWDirection (path x n) batch i)
      have hw' : Tendsto (fun x => (path x n).weights i) (𝓝[>] (0 : ℝ))
          (𝓝 ((divisionAdamWFrozenState 0).weights i)) := by
        simpa only [hbase] using (hw i).continuousWithinAt.tendsto
      have hD : Tendsto D (𝓝[>] (0 : ℝ)) (𝓝 (divisionDirectionalStepVelocity s.optimizer g i)) :=
        ((hw'.div_const 100).add hd).neg
      have hc : Tendsto (fun x : ℝ => coeff n + x) (𝓝[>] (0 : ℝ)) (𝓝 (coeff n)) := by
        have h : ContinuousWithinAt (fun x : ℝ => coeff n + x) (Ioi 0) 0 :=
          (continuousWithinAt_const (b := coeff n)).add continuous_id.continuousWithinAt
        simpa only [add_zero] using h.tendsto
      have hmem : (0 : ℝ) ∉ Ioi (0 : ℝ) := lt_irrefl _
      have hvel : HasDerivWithinAt (fun x => x * ((coeff n + x) * D x))
          (coeff n * divisionDirectionalStepVelocity s.optimizer g i) (Ioi 0) 0 :=
        hasDerivWithinAt_mul_of_tendsto_zero
          (by simpa only [sdiff_singleton_eq_self hmem] using hc.mul hD)
      have hstep (x : ℝ) : (path x (n + 1)).weights i =
          (path x n).weights i + x * ((coeff n + x) * D x) := by
        have he := congrFun (divisionAdamWStep_weights_affine (batch := batch) (hb x)
          (divisionAdamWContinuation_step (hpath x) n)) i
        rw [he]
        dsimp only [D, divisionAdamWPrefixRate]
        ring
      rw [show (fun x => (path x (n + 1)).weights i) = _ from funext hstep]
      exact (hw i).fun_add hvel
    · simp only [hnext, optimizer, divisionDirectionalPrefix, scalarNativeStep]
      exact ((hm i).const_mul (9 / 10)).add ((hg i).const_mul (1 - 9 / 10))
    · simp only [hnext, optimizer, divisionDirectionalPrefix, scalarNativeStep]
      exact ((hv i).const_mul (98 / 100)).add (((hg i).pow 2).const_mul (1 - 98 / 100))

/-- A resolved prefix has the calculated right derivative and uses
positive native rates for every positive scale. -/
theorem divisionAdamW_exists_directional_prefix (coeff : ℕ → ℝ) (n : ℕ)
    (hc : ∀ k < n, 0 ≤ coeff k)
    (hres : ∀ k < n, 0 < k → divisionBatchReLUDirectionsResolved
      (divisionAdamWFrozenState 0).weights (divisionDirectionalPrefix coeff k).velocity
      (divisionAdamWFrozenSample k).2) :
    ∃ path : ℝ → ℕ → DivisionAdamWState,
      (∀ x k, divisionAdamWContinuation (divisionAdamWPrefixRate coeff x) k = some (path x k)) ∧
      (path 0 n).weights = (divisionAdamWFrozenState 0).weights ∧
      (∀ x > 0, ∀ k < n, 0 < divisionAdamWPrefixRate coeff x k) ∧
      ∀ i, HasDerivWithinAt (fun x => (path x n).weights i)
        ((divisionDirectionalPrefix coeff n).velocity i) (Ioi 0) 0 := by
  choose path hpath using fun x k => divisionAdamWContinuation_total (divisionAdamWPrefixRate coeff x) k
  exact ⟨path, hpath, divisionAdamWPrefix_weights_zero coeff hpath n,
    fun _ hx k hk => divisionAdamWPrefixRate_pos coeff hx k (hc k hk),
    (divisionAdamW_directional_prefix_limits coeff hpath n hres).1⟩

example := divisionAdamW_exists_directional_prefix (fun _ => 1) 1
  (fun _ _ => zero_le_one) (fun _ hk hk₀ => (by omega : False).elim)

/-- With a tied gate that opens on the right, even a quadratic rate
can pass a nonzero limiting moment to the next update. -/
example :
    Tendsto (fun x : ℝ =>
      (scalarNativeStep (9 / 10) (98 / 100) (1 / 100000000) (1 / 100) (x ^ 2)
        (seededScalarState 0) (CapriMini.Paired.reluTangent x 1)).moment)
      (𝓝[>] (0 : ℝ)) (𝓝 (1 / 10 : ℝ)) := by
  have hpos : ∀ᶠ x in 𝓝[>] (0 : ℝ), 0 < x := self_mem_nhdsWithin
  refine (tendsto_const_nhds (x := (1 / 10 : ℝ))).congr' ?_
  filter_upwards [hpos] with x hx
  norm_num [scalarNativeStep, seededScalarState, CapriMini.Paired.reluTangent, hx]

end Transformer.Rotate90.CapriMicro
