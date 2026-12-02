module

public import Transformer.Rotate90.CapriMicro.DivisionLossRightTangent

/-!
# The tangent of a finite native AdamW continuation

Source: `review/flat_spectrum.md`, *Minibatch AdamW on the same split*.
Scale a finite list of rates by a common positive parameter. At zero
the weights stay frozen, but the scheduled batches, moments and clock
advance. The first-order displacement of the actual continuation is a
weighted sum of those successive frozen directions. A quadratic term
in each rate lets even a zero coefficient give a strictly positive rate.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Finset Set
open scoped Topology

/-- The linear rate coefficient controls the tangent. The quadratic
term gives positive actual rates when the coefficients are nonnegative. -/
def divisionAdamWPrefixRate (coeff : ℕ → ℝ) (scale : ℝ) (k : ℕ) : ℝ :=
  scale * (coeff k + scale)

/-- The first-order weight displacement under the chosen rate coefficients. -/
noncomputable def divisionAdamWPrefixVelocity (coeff : ℕ → ℝ) (n : ℕ) : Weights 8 16 4 := fun i =>
  ∑ k ∈ range n, coeff k * divisionAdamWFrozenVelocity k i

theorem divisionAdamWPrefixRate_pos (coeff : ℕ → ℝ) {scale : ℝ} (h : 0 < scale) (k : ℕ)
    (hc : 0 ≤ coeff k) : 0 < divisionAdamWPrefixRate coeff scale k :=
  mul_pos h (add_pos_of_nonneg_of_pos hc h)

/-- Multiplication by the scale gives a tangent even if the other
factor has a right limit different from its value at zero. -/
theorem hasDerivWithinAt_mul_of_tendsto_zero {u : ℝ → ℝ} {d : ℝ}
    {s : Set ℝ} (hu : Tendsto u (𝓝[s \ {0}] 0) (𝓝 d)) :
    HasDerivWithinAt (fun x => x * u x) d s 0 := by
  rw [hasDerivWithinAt_iff_tendsto_slope]
  apply hu.congr'
  filter_upwards [self_mem_nhdsWithin] with x hx
  have hne : x ≠ 0 := hx.2
  rw [slope_def_field, zero_mul, sub_zero, sub_zero]
  field_simp

private theorem hasDerivWithinAt_mul_continuousWithinAt_zero {u : ℝ → ℝ}
    {s : Set ℝ} (hu : ContinuousWithinAt u s 0) :
    HasDerivWithinAt (fun x => x * u x) (u 0) s 0 :=
  hasDerivWithinAt_mul_of_tendsto_zero (hu.mono (sdiff_subset : s \ {0} ⊆ s)).tendsto

theorem divisionAdamWPrefixState_zero (coeff : ℕ → ℝ) {path : ℝ → ℕ → DivisionAdamWState}
    (hpath : ∀ x k, divisionAdamWContinuation (divisionAdamWPrefixRate coeff x) k = some (path x k))
    (k : ℕ) : path 0 k = divisionAdamWFrozenState k := by
  apply Option.some.inj
  rw [← hpath 0 k, ← divisionAdamWFrozenState_spec]
  exact divisionAdamWContinuation_eq_of_rates k (fun _ _ => zero_mul _)

theorem divisionAdamWPrefixState_initial (coeff : ℕ → ℝ) {path : ℝ → ℕ → DivisionAdamWState}
    (hpath : ∀ x k, divisionAdamWContinuation (divisionAdamWPrefixRate coeff x) k = some (path x k))
    (x : ℝ) : path x 0 = divisionAdamWFrozenState 0 :=
  Option.some.inj ((hpath x 0).symm.trans (divisionAdamWFrozenState_spec 0))

/-- At scale zero every prefix ends at the original schedule's weights. -/
theorem divisionAdamWPrefix_weights_zero (coeff : ℕ → ℝ) {path : ℝ → ℕ → DivisionAdamWState}
    (hpath : ∀ x k, divisionAdamWContinuation (divisionAdamWPrefixRate coeff x) k = some (path x k))
    (n : ℕ) : (path 0 n).weights = (divisionAdamWFrozenState 0).weights := by
  rw [divisionAdamWPrefixState_zero coeff hpath, divisionAdamWFrozenWeights]

private theorem divisionAdamW_prefix_within (coeff : ℕ → ℝ) {path : ℝ → ℕ → DivisionAdamWState}
    (hpath : ∀ x k, divisionAdamWContinuation (divisionAdamWPrefixRate coeff x) k = some (path x k))
    {s : Set ℝ} (n : ℕ)
    (hgrad : ∀ k < n, 0 < k →
      (∀ i, HasDerivWithinAt (fun x => (path x k).weights i) (divisionAdamWPrefixVelocity coeff k i) s 0) →
        ContinuousWithinAt (fun x => divisionBatchGradient CapriMini.epsilon
          (path x k).weights (divisionAdamWFrozenSample k).2) s 0) :
    (∀ i, HasDerivWithinAt (fun x => (path x n).weights i) (divisionAdamWPrefixVelocity coeff n i) s 0) ∧
      (∀ i, ContinuousWithinAt (fun x => ((path x n).optimizer i).moment) s 0) ∧
      (∀ i, ContinuousWithinAt (fun x => ((path x n).optimizer i).variance) s 0) := by
  induction n with
  | zero =>
    refine ⟨fun i => ?_, fun i => ?_, fun i => ?_⟩
    · simpa only [divisionAdamWPrefixState_initial coeff hpath, divisionAdamWPrefixVelocity, range_zero, sum_empty]
        using hasDerivWithinAt_const 0 s ((divisionAdamWFrozenState 0).weights i)
    · simp only [divisionAdamWPrefixState_initial coeff hpath, continuousWithinAt_const]
    · simp only [divisionAdamWPrefixState_initial coeff hpath, continuousWithinAt_const]
  | succ n ih =>
    obtain ⟨hw, hm, hv⟩ := ih (fun k hk => hgrad k (hk.trans (Nat.lt_succ_self n)))
    let grad (x : ℝ) := divisionBatchGradient CapriMini.epsilon (path x n).weights
      (divisionAdamWFrozenSample n).2
    have hdata (x : ℝ) := divisionAdamWContinuation_data_eq hpath x n
    have hb (x : ℝ) : CapriMini.scheduledBatch CapriMini.fullTraining (2000 + n)
        (path x n).table (path x n).sampler = some (divisionAdamWFrozenSample n) := by
      rw [(hdata x).1, (hdata x).2.1, divisionAdamWPrefixState_zero coeff hpath]
      exact divisionAdamWFrozenSample_spec n
    have hgradPath : ContinuousWithinAt grad s 0 := by
      by_cases hn : n = 0
      · subst n
        simp only [grad, divisionAdamWPrefixState_initial coeff hpath, continuousWithinAt_const]
      · exact hgrad n (Nat.lt_succ_self n) (Nat.pos_of_ne_zero hn) hw
    have hg (i : Coordinate 8 16 4) : ContinuousWithinAt (fun x => grad x i) s 0 :=
      continuousWithinAt_pi.mp hgradPath i
    let optimizer (x : ℝ) i := Grokking.AdamW.scalarNativeStep (9 / 10) (98 / 100)
      (1 / 100000000) (1 / 100) (divisionAdamWPrefixRate coeff x n) ((path x n).optimizer i) (grad x i)
    have hnext (x : ℝ) : path x (n + 1) =
        {path x n with sampler := (divisionAdamWFrozenSample n).1, optimizer := optimizer x} := by
      exact Option.some.inj ((divisionAdamWContinuation_step (hpath x) n).symm.trans
        (divisionAdamWStep_eq_some_of_batch _ _ _ _ _ (hb x)))
    refine ⟨fun i => ?_, fun i => ?_, fun i => ?_⟩
    · have hd : ContinuousWithinAt (fun x => divisionAdamWDirection (path x n)
          (divisionAdamWFrozenSample n).2 i) s 0 := by
        simp only [divisionAdamWDirection, fun x : ℝ => (hdata x).2.2 i]
        exact continuousWithinAt_divisionBufferDirection (hm i) (hv i) (hg i) ((path 0 n).optimizer i).clock
      let D (x : ℝ) := -((path x n).weights i / 100 +
        divisionAdamWDirection (path x n) (divisionAdamWFrozenSample n).2 i)
      have hD : ContinuousWithinAt D s 0 := (((hw i).continuousWithinAt.div_const 100).add hd).neg
      have hstep (x : ℝ) : (path x (n + 1)).weights i =
          (path x n).weights i + x * ((coeff n + x) * D x) := by
        have hbatch : CapriMini.scheduledBatch CapriMini.fullTraining (2000 + n)
            (path x n).table (path x n).sampler =
              some ((divisionAdamWFrozenSample n).1, (divisionAdamWFrozenSample n).2) := by
          simpa only [Prod.eta] using hb x
        have he := congrFun (divisionAdamWStep_weights_affine (batch := (divisionAdamWFrozenSample n).2) hbatch
          (divisionAdamWContinuation_step (hpath x) n)) i
        rw [he]
        dsimp only [D, divisionAdamWPrefixRate]
        ring
      have hscaled := hasDerivWithinAt_mul_continuousWithinAt_zero
        ((continuousWithinAt_const (b := coeff n) |>.add continuous_id.continuousWithinAt).mul hD)
      have hzero : D 0 = divisionAdamWFrozenVelocity n i := by
        simp only [D, divisionAdamWPrefixState_zero coeff hpath, divisionAdamWFrozenWeights, divisionAdamWFrozenVelocity]
      have hsum : divisionAdamWPrefixVelocity coeff (n + 1) i =
          divisionAdamWPrefixVelocity coeff n i + (coeff n + 0) * D 0 := by
        simp only [divisionAdamWPrefixVelocity, sum_range_succ, add_zero, hzero]
      rw [hsum, show (fun x => (path x (n + 1)).weights i) = _ from funext hstep]
      exact (hw i).fun_add hscaled
    · simp only [hnext, optimizer, Grokking.AdamW.scalarNativeStep]
      exact ((hm i).const_mul (9 / 10)).add ((hg i).const_mul (1 - 9 / 10))
    · simp only [hnext, optimizer, Grokking.AdamW.scalarNativeStep]
      exact ((hv i).const_mul (98 / 100)).add (((hg i).pow 2).const_mul (1 - 98 / 100))

/-- The tangent is valid within a set of rate scales. Continuity of
each selected gradient may be proved using the preceding weight tangent. -/
theorem divisionAdamW_hasDerivWithinAt_prefix_weights (coeff : ℕ → ℝ) {path : ℝ → ℕ → DivisionAdamWState}
    (hpath : ∀ x k, divisionAdamWContinuation (divisionAdamWPrefixRate coeff x) k = some (path x k))
    {s : Set ℝ} (n : ℕ)
    (hgrad : ∀ k < n, 0 < k →
      (∀ i, HasDerivWithinAt (fun x => (path x k).weights i) (divisionAdamWPrefixVelocity coeff k i) s 0) →
        ContinuousWithinAt (fun x => divisionBatchGradient CapriMini.epsilon
          (path x k).weights (divisionAdamWFrozenSample k).2) s 0) (i : Coordinate 8 16 4) :
    HasDerivWithinAt (fun x => (path x n).weights i) (divisionAdamWPrefixVelocity coeff n i) s 0 :=
  (divisionAdamW_prefix_within coeff hpath n hgrad).1 i

/-- Continuity in a full weight neighborhood still gives the two-sided derivative. -/
theorem divisionAdamW_hasDerivAt_prefix_weights (coeff : ℕ → ℝ) {path : ℝ → ℕ → DivisionAdamWState}
    (hpath : ∀ x k, divisionAdamWContinuation (divisionAdamWPrefixRate coeff x) k = some (path x k))
    (n : ℕ) (hgrad : ∀ k < n, 0 < k → ContinuousAt
      (fun w => divisionBatchGradient CapriMini.epsilon w (divisionAdamWFrozenSample k).2)
      (divisionAdamWFrozenState 0).weights) (i : Coordinate 8 16 4) :
    HasDerivAt (fun x => (path x n).weights i) (divisionAdamWPrefixVelocity coeff n i) 0 := by
  rw [← hasDerivWithinAt_univ]
  apply divisionAdamW_hasDerivWithinAt_prefix_weights coeff hpath n _ i
  intro k hk hk₀ hd
  have hzero := divisionAdamWPrefix_weights_zero coeff hpath k
  have hg := hgrad k hk hk₀
  rw [← hzero] at hg
  exact hg.tendsto.comp (continuousWithinAt_pi.mpr fun j => (hd j).continuousWithinAt)

/-- A finite prefix with any nonnegative coefficients can realize the
sum at first order with strictly positive rates on the right of zero. -/
theorem divisionAdamW_exists_positive_prefix_tangent (coeff : ℕ → ℝ) (n : ℕ)
    (hc : ∀ k < n, 0 ≤ coeff k)
    (hgrad : ∀ k < n, 0 < k → ContinuousAt
      (fun w => divisionBatchGradient CapriMini.epsilon w (divisionAdamWFrozenSample k).2)
      (divisionAdamWFrozenState 0).weights) :
    ∃ path : ℝ → ℕ → DivisionAdamWState,
      (∀ x k, divisionAdamWContinuation (divisionAdamWPrefixRate coeff x) k = some (path x k)) ∧
      (path 0 n).weights = (divisionAdamWFrozenState 0).weights ∧
      (∀ x > 0, ∀ k < n, 0 < divisionAdamWPrefixRate coeff x k) ∧
      ∀ i, HasDerivAt (fun x => (path x n).weights i) (divisionAdamWPrefixVelocity coeff n i) 0 := by
  choose path hpath using fun x k => divisionAdamWContinuation_total (divisionAdamWPrefixRate coeff x) k
  exact ⟨path, hpath, divisionAdamWPrefix_weights_zero coeff hpath n,
    fun _ hx k hk => divisionAdamWPrefixRate_pos coeff hx k (hc k hk),
    divisionAdamW_hasDerivAt_prefix_weights coeff hpath n hgrad⟩

example (coeff : ℕ → ℝ) (h : 0 ≤ coeff 0) :=
  divisionAdamW_exists_positive_prefix_tangent coeff 1
    (fun k hk => by
      have he : k = 0 := by omega
      simpa only [he] using h)
    (fun k hk hpos => (by omega : False).elim)

end Transformer.Rotate90.CapriMicro
