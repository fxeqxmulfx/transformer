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

private theorem hasDerivAt_mul_continuousAt_zero {u : ℝ → ℝ} (hu : ContinuousAt u 0) :
    HasDerivAt (fun x => x * u x) (u 0) 0 := by
  rw [hasDerivAt_iff_tendsto_slope]
  apply (hu.tendsto.mono_left nhdsWithin_le_nhds).congr'
  filter_upwards [self_mem_nhdsWithin] with x hx
  have hne : x ≠ 0 := hx
  rw [slope_def_field, zero_mul, sub_zero, sub_zero]
  field_simp

private theorem prefixState_zero (coeff : ℕ → ℝ) {path : ℝ → ℕ → DivisionAdamWState}
    (hpath : ∀ x k, divisionAdamWContinuation (divisionAdamWPrefixRate coeff x) k = some (path x k))
    (k : ℕ) : path 0 k = divisionAdamWFrozenState k := by
  apply Option.some.inj
  rw [← hpath 0 k, ← divisionAdamWFrozenState_spec]
  exact divisionAdamWContinuation_eq_of_rates k (fun _ _ => zero_mul _)

private theorem prefixState_initial (coeff : ℕ → ℝ) {path : ℝ → ℕ → DivisionAdamWState}
    (hpath : ∀ x k, divisionAdamWContinuation (divisionAdamWPrefixRate coeff x) k = some (path x k))
    (x : ℝ) : path x 0 = divisionAdamWFrozenState 0 :=
  Option.some.inj ((hpath x 0).symm.trans (divisionAdamWFrozenState_spec 0))

/-- The derivative of the packed weights of the actual finite
continuation. Only later batches need local continuity because the
first batch is always evaluated at the same initial weights. -/
theorem divisionAdamW_hasDerivAt_prefix_weights (coeff : ℕ → ℝ) {path : ℝ → ℕ → DivisionAdamWState}
    (hpath : ∀ x k, divisionAdamWContinuation (divisionAdamWPrefixRate coeff x) k = some (path x k))
    (n : ℕ) (hgrad : ∀ k < n, 0 < k → ContinuousAt
      (fun w => divisionBatchGradient CapriMini.epsilon w (divisionAdamWFrozenSample k).2)
      (divisionAdamWFrozenState 0).weights) (i : Coordinate 8 16 4) :
    HasDerivAt (fun x => (path x n).weights i) (divisionAdamWPrefixVelocity coeff n i) 0 := by
  induction n with
  | zero =>
    simpa only [prefixState_initial coeff hpath, divisionAdamWPrefixVelocity, range_zero, sum_empty]
      using hasDerivAt_const (0 : ℝ) ((divisionAdamWFrozenState 0).weights i)
  | succ n ih =>
    have hprevious := ih (fun k hk => hgrad k (hk.trans (Nat.lt_succ_self n)))
    have hdataGrad (k : ℕ) (hk : k < n) (hk₀ : 0 < k) (sampler batch)
        (hb : CapriMini.scheduledBatch CapriMini.fullTraining (2000 + k) (path 0 k).table
          (path 0 k).sampler = some (sampler, batch)) :
        ContinuousAt (fun w => divisionBatchGradient CapriMini.epsilon w batch) (path 0 k).weights := by
      rw [prefixState_zero coeff hpath, divisionAdamWFrozenSample_spec] at hb
      have he : (divisionAdamWFrozenSample k).2 = batch := congrArg Prod.snd (Option.some.inj hb)
      rw [prefixState_zero coeff hpath, divisionAdamWFrozenWeights, ← he]
      exact hgrad k (hk.trans (Nat.lt_succ_self n)) hk₀
    obtain ⟨hdata, hw, hm, hv⟩ := divisionAdamW_continuation_continuousAt hpath n
      (fun _ _ => continuousAt_id.mul (continuousAt_const.add continuousAt_id)) hdataGrad
    let batch := (divisionAdamWFrozenSample n).2
    have hb (x : ℝ) : CapriMini.scheduledBatch CapriMini.fullTraining (2000 + n)
        (path x n).table (path x n).sampler = some (divisionAdamWFrozenSample n) := by
      rw [(hdata x).1, (hdata x).2.1, prefixState_zero coeff hpath]
      exact divisionAdamWFrozenSample_spec n
    have hg : ContinuousAt (fun x : ℝ => divisionBatchGradient CapriMini.epsilon
        (path x n).weights batch i) 0 := by
      by_cases hn : n = 0
      · subst n
        simpa only [prefixState_initial coeff hpath] using (continuousAt_const (x := (0 : ℝ))
          (y := divisionBatchGradient CapriMini.epsilon (divisionAdamWFrozenState 0).weights batch i))
      · have hzeroWeights : (path 0 n).weights = (divisionAdamWFrozenState 0).weights := by
          rw [prefixState_zero coeff hpath, divisionAdamWFrozenWeights]
        have h := hgrad n (Nat.lt_succ_self n) (Nat.pos_of_ne_zero hn)
        rw [← hzeroWeights] at h
        exact continuousAt_pi.mp (h.comp (f := fun x : ℝ => (path x n).weights) hw) i
    have hd : ContinuousAt (fun x : ℝ => divisionAdamWDirection (path x n) batch i) 0 := by
      simp only [divisionAdamWDirection, fun x : ℝ => (hdata x).2.2 i]
      exact continuousAt_divisionBufferDirection (hm i) (hv i) hg ((path 0 n).optimizer i).clock
    let D (x : ℝ) := -((path x n).weights i / 100 + divisionAdamWDirection (path x n) batch i)
    have hD : ContinuousAt D 0 := ((continuousAt_pi.mp hw i).div_const 100 |>.add hd).neg
    have hstep (x : ℝ) : (path x (n + 1)).weights i =
        (path x n).weights i + x * ((coeff n + x) * D x) := by
      have hbatch : CapriMini.scheduledBatch CapriMini.fullTraining (2000 + n)
          (path x n).table (path x n).sampler = some ((divisionAdamWFrozenSample n).1, batch) := by
        simpa only [batch, Prod.eta] using hb x
      have he := congrFun (divisionAdamWStep_weights_affine (batch := batch) hbatch
        (divisionAdamWContinuation_step (hpath x) n)) i
      rw [he]
      dsimp only [D, divisionAdamWPrefixRate]
      ring
    have hscaled := hasDerivAt_mul_continuousAt_zero
      ((continuousAt_const (y := coeff n) |>.add continuousAt_id).mul hD)
    have hzero : D 0 = divisionAdamWFrozenVelocity n i := by
      simp only [D, prefixState_zero coeff hpath, divisionAdamWFrozenWeights,
        divisionAdamWFrozenVelocity, batch]
    have hsum : divisionAdamWPrefixVelocity coeff (n + 1) i =
        divisionAdamWPrefixVelocity coeff n i + (coeff n + 0) * D 0 := by
      simp only [divisionAdamWPrefixVelocity, sum_range_succ, add_zero, hzero]
    rw [hsum, show (fun x => (path x (n + 1)).weights i) = _ from funext hstep]
    exact hprevious.fun_add hscaled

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
  exact ⟨path, hpath, by rw [prefixState_zero coeff hpath, divisionAdamWFrozenWeights],
    fun _ hx k hk => divisionAdamWPrefixRate_pos coeff hx k (hc k hk),
    divisionAdamW_hasDerivAt_prefix_weights coeff hpath n hgrad⟩

example (coeff : ℕ → ℝ) (h : 0 ≤ coeff 0) :=
  divisionAdamW_exists_positive_prefix_tangent coeff 1
    (fun k hk => by
      have he : k = 0 := by omega
      simpa only [he] using h)
    (fun k hk hpos => (by omega : False).elim)

end Transformer.Rotate90.CapriMicro
