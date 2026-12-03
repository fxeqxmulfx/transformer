module

public import Transformer.Rotate90.CapriMicro.DivisionControlledWindow
public import Transformer.Rotate90.CapriMicro.DivisionExitResponse

/-!
# Choosing the weight tangent at a finite cancellation

Source: `review/flat_spectrum.md`, *Prescribing the finite-window gradient coefficients*.
Strictly increasing positive controls change the first-order mix of the actual
scheduled gradients at a common finite exit point.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Finset Grokking.AdamW
open scoped Topology

/-- Apply the controlled rates up to the selected window exit and use
rate 100 at the exit to cancel the direct weight term. -/
noncomputable def divisionControlledExitRates (oldRate : ℕ → ℝ) (anchor k : ℕ)
    (amp : ℕ → ℝ) (δ : ℝ) (t : ℕ) : ℝ :=
  if t < anchor + 1 + k then divisionControlledWindowRates oldRate anchor amp δ t else 100

/-- The limiting raw buffers at the exit, with the completed native
clock at continuation index `n`. -/
noncomputable def divisionControlledExitLimitBuffer (base : ScalarState) (n k : ℕ) : ScalarState :=
  ⟨0, (9 / 10 : ℝ) ^ (k + 1) * base.moment, (98 / 100 : ℝ) ^ (k + 1) * base.variance, 2000 + n⟩

/-- Before inserting the exit batch, the cancellation and the controlled
window have used the same native updates. -/
theorem divisionControlledExit_before {seed : UInt32} {oldRate amp : ℕ → ℝ} {anchor k : ℕ}
    {δ : ℝ} {path exit : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation (divisionControlledWindowRates oldRate anchor amp δ) t seed =
      some (path t))
    (hexit : ∀ t, divisionAdamWContinuation (divisionControlledExitRates oldRate anchor k amp δ) t seed =
      some (exit t)) (m : ℕ) (hm : m ≤ anchor + 1 + k) : exit m = path m := by
  apply Option.some.inj
  exact (hexit m).symm.trans ((divisionAdamWContinuation_eq_of_rates m
    (fun j hj => by simp only [divisionControlledExitRates, hj.trans_le hm, ite_true]) seed).trans (hpath m))

/-- Every finite controlled prefix followed by cancellation uses strictly
positive rates when the control is positive and increasing. -/
theorem divisionControlledExitRates_pos {oldRate amp : ℕ → ℝ} {anchor : ℕ}
    (hp : ∀ t < anchor, 0 < oldRate t) (hamp : ∀ j, 0 < amp j)
    (hinc : ∀ j, amp j < amp (j + 1)) (k : ℕ) {δ : ℝ} (hδ : 0 < δ) :
    ∀ t, 0 < divisionControlledExitRates oldRate anchor k amp δ t := by
  intro t
  unfold divisionControlledExitRates
  split_ifs
  · exact divisionControlledWindowRates_pos hp hamp hinc hδ t
  · norm_num

/-- Positive increments give a free choice of the initial control and
each increase, which makes the prescribed rates positive. -/
theorem divisionControlledWindow_sum_controls {increment : ℕ → ℝ} (hp : ∀ j, 0 < increment j) :
    let amp j := ∑ l ∈ range (j + 1), increment l
    (∀ j, 0 < amp j) ∧ ∀ j, amp j < amp (j + 1) := by
  dsimp only
  constructor
  · intro j
    induction j with
    | zero => simpa only [Nat.zero_add, sum_range_one] using hp 0
    | succ j ih => rw [sum_range_succ]; exact add_pos ih (hp (j + 1))
  · intro j
    conv_rhs => rw [sum_range_succ]
    exact lt_add_of_pos_right _ (hp (j + 1))

/-- The native first-order moment is a geometric linear combination of
the used batch responses, including the final insertion. -/
theorem divisionMomentResponse_succ_eq_sum (response : ℕ → Weights 8 16 4)
    (k : ℕ) (i : Coordinate 8 16 4) :
    divisionMomentResponse response (k + 1) i =
      ∑ j ∈ range (k + 1), (9 / 10 : ℝ) ^ (k - j) * ((1 - 9 / 10 : ℝ) * response j i) := by
  induction k with
  | zero => simp [divisionMomentResponse]
  | succ k ih =>
    change (9 / 10 : ℝ) * divisionMomentResponse response (k + 1) i +
      (1 - 9 / 10 : ℝ) * response (k + 1) i = _
    rw [ih]
    conv_rhs => rw [sum_range_succ]
    rw [mul_sum]
    simp only [Nat.sub_self, pow_zero, one_mul]
    congr 1
    apply sum_congr rfl
    intro j hj
    have hj' := mem_range.mp hj
    rw [show k + 1 - j = k - j + 1 by omega, pow_succ]
    ring

/-- The exact cancellation reaches the same limiting point for every
control with the same launch state and window length. Its weight tangent
uses the controlled mix of the actual minibatch gradients, including
the batch at the cancellation step. -/
theorem divisionControlledExit_weight_response {seed : UInt32} {oldRate amp : ℕ → ℝ}
    {anchor : ℕ} {s : DivisionAdamWState} {path jump : ℝ → ℕ → DivisionAdamWState}
    (hs : divisionAdamWContinuation oldRate anchor seed = some s)
    (hpath : ∀ δ t, divisionAdamWContinuation (divisionControlledWindowRates oldRate anchor amp δ) t seed =
      some (path δ t)) (hamp : ∀ j, 0 < amp j) (k : ℕ)
    (hjump : ∀ δ t,
      divisionAdamWContinuation (divisionControlledExitRates oldRate anchor k amp δ) t seed = some (jump δ t))
    (hreg : ∀ j ≤ k, ∀ slot ∈ (divisionContinuationSample (path 0 (anchor + 1 + j)) (anchor + 1 + j)).2,
      let (a, b) := Reference.operands slot
      let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0
      ZeroEpsilonRegular v a b ∧ ZeroEpsilonRowNonzeroGates v a b)
    (i : Coordinate 8 16 4) :
    let n := anchor + 1 + k + 1
    let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0
    let batch j := (divisionContinuationSample (path 0 (anchor + 1 + j)) (anchor + 1 + j)).2
    let response j : Weights 8 16 4 := fun q => -amp j * divisionBatchGradient 0 v (batch j) q
    let base := (path 0 (anchor + 1)).optimizer i
    let limit := divisionControlledExitLimitBuffer base n k
    let center := -100 * (limit.moment / divisionMomentDivisor limit)
    Tendsto (fun δ => ((jump δ n).weights i - center) / δ) (𝓝[>] (0 : ℝ))
      (𝓝 (-100 * divisionMomentResponse response (k + 1) i / divisionMomentDivisor limit)) := by
  let t := anchor + 1 + k
  let n := t + 1
  let v := divisionReciprocalRateWeights s.weights (divisionNativeDirection s anchor) 0
  let batch j := (divisionContinuationSample (path 0 (anchor + 1 + j)) (anchor + 1 + j)).2
  let response j : Weights 8 16 4 := fun q => -amp j * divisionBatchGradient 0 v (batch j) q
  let base := (path 0 (anchor + 1)).optimizer i
  let μ := (9 / 10 : ℝ) ^ (k + 1) * base.moment
  let ν := (98 / 100 : ℝ) ^ (k + 1) * base.variance
  let clock := 2000 + n
  let c : ℝ := 1 - (9 / 10 : ℝ) ^ clock
  let d : ℝ := 1 - (98 / 100 : ℝ) ^ clock
  let D := fun u : ℝ => c * (Real.sqrt (u / d) + 1 / 100000000)
  have hsame (δ : ℝ) (m : ℕ) (hm : m ≤ t) : jump δ m = path δ m :=
    divisionControlledExit_before (hpath δ) (hjump δ) m hm
  have hbase (δ : ℝ) : jump δ (anchor + 1) = path δ (anchor + 1) := hsame δ _ (by dsimp [t]; omega)
  have hfixed (δ : ℝ) :
      ((jump δ (anchor + 1)).optimizer i).moment = ((jump 0 (anchor + 1)).optimizer i).moment ∧
      ((jump δ (anchor + 1)).optimizer i).variance = ((jump 0 (anchor + 1)).optimizer i).variance := by
    rw [hbase δ, hbase 0, divisionContinuation_optimizer (hpath δ) anchor i,
      divisionContinuation_optimizer (hpath 0) anchor i, divisionControlledWindow_anchor hs hpath δ,
      divisionControlledWindow_anchor hs hpath 0]
    exact ⟨rfl, rfl⟩
  have hg (j : ℕ) (hj : j < k + 1) :
      Tendsto (fun δ => divisionContinuationGradient (jump δ (anchor + 1 + j)) (anchor + 1 + j) i / δ)
        (𝓝[>] (0 : ℝ)) (𝓝 (response j i)) := by
    have he (δ : ℝ) := hsame δ (anchor + 1 + j) (by dsimp [t]; omega)
    simpa only [he] using divisionControlledWindowGradient_div_tendsto hs hpath hamp j (hreg j (by omega)) i
  obtain ⟨hm, hv⟩ := divisionContinuation_buffers_response hjump (anchor + 1) (k + 1) response i hfixed hg
  rw [hbase 0] at hm hv
  have hc : 0 < c := bias_correction_positive _ _ (by norm_num) (by norm_num) (by dsimp [clock]; omega)
  have hd : 0 < d := bias_correction_positive _ _ (by norm_num) (by norm_num) (by dsimp [clock]; omega)
  have hν : 0 ≤ ν := mul_nonneg (by positivity) (divisionContinuation_variance_nonneg (hpath 0) i (anchor + 1))
  have hzero (h : ν = 0) : μ = 0 := by
    change (98 / 100 : ℝ) ^ (k + 1) * base.variance = 0 at h
    have hbaseZero := (mul_eq_zero.mp h).resolve_left (by positivity)
    change (9 / 10 : ℝ) ^ (k + 1) * base.moment = 0
    rw [divisionContinuation_moment_eq_zero_of_variance_eq_zero (hpath 0) i (anchor + 1) hbaseZero, mul_zero]
  have hquot := divisionMomentQuotient_response hc hd (show (0 : ℝ) < 1 / 100000000 by norm_num)
    (fun δ => divisionContinuation_variance_nonneg (hjump δ) i n) hν hzero hm hv
  have hdActual (δ : ℝ) : divisionMomentDivisor ((jump δ n).optimizer i) =
      D ((jump δ n).optimizer i).variance := by
    unfold divisionMomentDivisor D c d
    rw [divisionContinuation_clock_eq (hjump δ)]
  have hW (δ : ℝ) : (jump δ n).weights i = -100 * (((jump δ n).optimizer i).moment /
      D ((jump δ n).optimizer i).variance) := by
    have hr : divisionControlledExitRates oldRate anchor k amp δ t = 100 := by
      simp only [divisionControlledExitRates, t, Nat.lt_irrefl, ite_false]
    have hw := divisionAdamW_weight_succ (hjump δ) t i
    rw [hr, show 1 - (100 : ℝ) / 100 = 0 by norm_num, zero_mul, zero_sub] at hw
    rw [hw, ← hdActual δ, show n = t + 1 by rfl, divisionContinuation_optimizer (hjump δ) t i]
    simp only [divisionMomentDivisor, divisionNativeDirection, scalarNativeStep, nextBufferDirection, div_div]
    ring
  change Tendsto (fun δ => ((jump δ n).weights i - -100 * (μ / D ν)) / δ) _
    (𝓝 (-100 * divisionMomentResponse response (k + 1) i / D ν))
  rw [mul_div_assoc (-100 : ℝ) (divisionMomentResponse response (k + 1) i) (D ν)]
  apply (hquot.const_mul (-100 : ℝ)).congr'
  apply Eventually.of_forall
  intro δ
  change -100 * ((((jump δ n).optimizer i).moment / D ((jump δ n).optimizer i).variance - μ / D ν) / δ) =
    ((jump δ n).weights i - -100 * (μ / D ν)) / δ
  rw [hW, ← mul_div_assoc, mul_sub]

example (δ : ℝ) (hδ : 0 < δ) :=
  divisionControlledExitRates_pos (oldRate := fun _ => 1) (anchor := 0) (amp := fun j => (j : ℝ) + 1)
    (fun _ _ => zero_lt_one) (fun _ => by positivity) (fun j => by push_cast; linarith) 2 hδ

example := divisionControlledWindow_sum_controls (increment := fun _ => 1) (fun _ => zero_lt_one)

example {initial : DivisionAdamWState} (hs : divisionAdamWRun 2000 17 = some initial)
    (hreg : ∀ slot : Fin 9312, let (a, b) := Reference.operands slot
      let v := divisionReciprocalRateWeights initial.weights (divisionNativeDirection initial 0) 0
      ZeroEpsilonRegular v a b ∧ ZeroEpsilonRowNonzeroGates v a b) (i : Coordinate 8 16 4) :=
  let amp (j : ℕ) : ℝ := j + 1
  divisionControlledExit_weight_response (oldRate := fun _ => 1) (anchor := 0)
    hs (fun δ t => (divisionAdamWContinuation_total (divisionControlledWindowRates (fun _ => 1) 0 amp δ) t 17).choose_spec)
    (fun _ => by dsimp [amp]; positivity) 1
    (fun δ t => (divisionAdamWContinuation_total (divisionControlledExitRates (fun _ => 1) 0 1 amp δ) t 17).choose_spec)
    (fun _ _ slot _ => hreg slot) i

end Transformer.Rotate90.CapriMicro
