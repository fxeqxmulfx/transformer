module

public import Transformer.Rotate90.CapriMicro.DivisionAdamW
public import Transformer.Rotate90.CapriMini.Total
public import Transformer.Grokking.AdamW.ScheduledParameterBox
public import Mathlib.Topology.Algebra.InfiniteSum.Real

/-!
# Summable continuations of the exact Capri Micro AdamW trajectory

Source: `review/flat_spectrum.md`, *Minibatch AdamW on the same split* and WD13.
The seed-17 prefix retains the reference sampler, both moment buffers and their
clock. A small positive geometric continuation converges arbitrarily close to
the original endpoint. This follows from a uniform bound on native AdamW
directions and does not evaluate the real-arithmetic training updates.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter
open scoped Topology
open Grokking.AdamW

/-- The former schedule through update 2000 followed by a supplied tail. -/
noncomputable def divisionAdamWExtendedRate (tail : ℕ → ℝ) (t : ℕ) : ℝ :=
  if t < 2000 then divisionAdamWRate (t + 1) else tail (t - 2000)

private noncomputable def scheduledRun (rate : ℕ → ℝ) : ℕ → Option DivisionAdamWState
  | 0 => divisionAdamWInitial
  | t + 1 => (scheduledRun rate t).bind (divisionAdamWStepWithRate (rate t) t)

private theorem initial_total : ∃ s, divisionAdamWInitial = some s := by
  obtain ⟨table, htable⟩ := CapriMini.shuffle_total (n := 9312) (by decide)
    ⟨(17 : UInt32).toNat ^^^ 0x73706C6974730002, Vector.ofFn id⟩
  obtain ⟨sampler, hsampler⟩ := CapriMini.shuffle_total (n := 4656) (by decide)
    ⟨(17 : UInt32).toNat ^^^ 0x6261746368657303, Vector.ofFn id⟩
  simp only [divisionAdamWInitial, Reference.splitOrder, Reference.firstEpoch,
    Reference.firstShuffle, htable, hsampler, Option.map_some]
  exact ⟨_, rfl⟩

private theorem step_total (rate : ℝ) (t : ℕ) (s : DivisionAdamWState) :
    ∃ next, divisionAdamWStepWithRate rate t s = some next := by
  obtain ⟨batch, hbatch⟩ := CapriMini.scheduledBatch_total _ t s.table s.sampler
  simp [divisionAdamWStepWithRate, hbatch]

private theorem scheduledRun_total (rate : ℕ → ℝ) (t : ℕ) :
    ∃ s, scheduledRun rate t = some s := by
  induction t with
  | zero => exact initial_total
  | succ t ih =>
    obtain ⟨s, hs⟩ := ih
    simpa only [scheduledRun, hs, Option.bind_some] using step_total (rate t) t s

private theorem scheduledRun_prefix (tail : ℕ → ℝ) (t : ℕ) (ht : t ≤ 2000) :
    scheduledRun (divisionAdamWExtendedRate tail) t = divisionAdamWRun t := by
  induction t with
  | zero => rfl
  | succ t ih =>
    have hlt : t < 2000 := by omega
    rw [scheduledRun, divisionAdamWRun, ih hlt.le, divisionAdamWExtendedRate, ite_eq_left hlt]
    rfl

/-- All states of the original seed-17 prefix exist without evaluating
the gradients. The reference sampler accounts for totality. -/
theorem divisionAdamW_prefix_total :
    ∃ state : ℕ → DivisionAdamWState, ∀ t ≤ 2000, divisionAdamWRun t = some (state t) := by
  let tail : ℕ → ℝ := fun _ => 0
  choose state hs using scheduledRun_total (divisionAdamWExtendedRate tail)
  exact ⟨state, fun t ht => (scheduledRun_prefix tail t ht).symm.trans (hs t)⟩

private theorem scheduledRun_tail (tail : ℕ → ℝ) (k : ℕ) :
    scheduledRun (divisionAdamWExtendedRate tail) (2000 + k) = divisionAdamWContinuation tail k := by
  induction k with
  | zero => exact scheduledRun_prefix tail 2000 le_rfl
  | succ k ih =>
    rw [← Nat.add_assoc, scheduledRun, ih, divisionAdamWContinuation,
      divisionAdamWExtendedRate, ite_eq_right (by omega), Nat.add_sub_cancel_left]

private theorem initial_optimizer {s : DivisionAdamWState} (h : divisionAdamWInitial = some s)
    (i : Coordinate 8 16 4) : s.optimizer i = seededScalarState (initialWeights 8 16 4 17 i) := by
  unfold divisionAdamWInitial at h
  cases hs : Reference.splitOrder 17 <;> cases hb : Reference.firstEpoch 17
  all_goals simp [hs, hb] at h
  subst s
  rfl

private theorem step_optimizer {rate : ℝ} {t : ℕ} {s next : DivisionAdamWState}
    (h : divisionAdamWStepWithRate rate t s = some next) :
    next.table = s.table ∧ ∃ g : Coordinate 8 16 4 → ℝ, ∀ i,
      next.optimizer i = scalarNativeStep (9 / 10) (49 / 50) (1 / 100000000) (1 / 100)
        rate (s.optimizer i) (g i) := by
  unfold divisionAdamWStepWithRate at h
  cases hb : CapriMini.scheduledBatch CapriMini.fullTraining t s.table s.sampler with
  | none => simp [hb] at h
  | some out =>
    obtain ⟨sampler, batch⟩ := out
    simp [hb] at h
    subst next
    let g (i : Coordinate 8 16 4) := (batch.map fun slot =>
      let (a, b) := Reference.operands slot
      CapriNorm.rowGradient s.weights a b (division97Label a b) i).sum / (batch.length : ℝ)
    refine ⟨rfl, g, fun i => ?_⟩
    change scalarNativeStep (9 / 10) (98 / 100) 100000000⁻¹ 100⁻¹ rate (s.optimizer i) (g i) =
      scalarNativeStep (9 / 10) (49 / 50) (1 / 100000000) (1 / 100) rate (s.optimizer i) (g i)
    rw [show (98 / 100 : ℝ) = 49 / 50 by norm_num, one_div, one_div]

private theorem step_dist (rate : ℕ → ℝ) (s : ℕ → DivisionAdamWState)
    (hs : ∀ t, scheduledRun rate t = some (s t))
    (hr : ∀ t, 0 ≤ rate t ∧ rate t ≤ 1) :
    let B := max ‖initialWeights 8 16 4 17‖ (170 : ℝ)
    ∀ t, dist (s t).weights (s (t + 1)).weights ≤ (B / 100 + 17 / 10) * rate t := by
  have hstep (t : ℕ) : divisionAdamWStepWithRate (rate t) t (s t) = some (s (t + 1)) := by
    simpa only [scheduledRun, hs t, Option.bind_some] using hs (t + 1)
  choose g hg using fun t => (step_optimizer (hstep t)).2
  have hi (i : Coordinate 8 16 4) :
      (s 0).optimizer i = seededScalarState (initialWeights 8 16 4 17 i) :=
    initial_optimizer (hs 0) i
  let B := max ‖initialWeights 8 16 4 17‖ (170 : ℝ)
  have hB : 0 ≤ B := (by norm_num : (0 : ℝ) ≤ 170).trans (le_max_right _ _)
  dsimp only
  intro t
  apply (dist_pi_le_iff (mul_nonneg (by positivity) (hr t).1)).2
  intro i
  let u := fun k => (s k).optimizer i
  have hlegal (k : ℕ) : 0 ≤ rate k ∧ 0 ≤ 1 - rate k * (1 / 100 : ℝ) :=
    ⟨(hr k).1, by linarith [(hr k).2]⟩
  have hp := scalar_scheduled_original_parameter_box (1 / 100000000) (1 / 100) rate u
    (fun k => g k i) (fun k => hg k i) (by simp [u, hi, seededScalarState])
    (by simp [u, hi, seededScalarState]) (by simp [u, hi, seededScalarState]) (by norm_num)
    (by norm_num) hlegal t
  have hd := scalar_scheduled_original_direction_ceiling (1 / 100000000) (1 / 100) rate u
    (fun k => g k i) (fun k => hg k i) (by simp [u, hi, seededScalarState])
    (by simp [u, hi, seededScalarState]) (by simp [u, hi, seededScalarState]) (by norm_num) t
  have hcap : |(u t).parameter| ≤ B := by
    have hinit : |(u 0).parameter| ≤ ‖initialWeights 8 16 4 17‖ := by
      rw [show u 0 = seededScalarState (initialWeights 8 16 4 17 i) from hi i]
      simpa only [seededScalarState, Real.norm_eq_abs] using
        norm_le_pi_norm (initialWeights 8 16 4 17) i
    exact hp.trans (max_le_max hinit (by norm_num))
  let d := nextBufferDirection (9 / 10) (49 / 50) (1 / 100000000)
    (u t).moment (u t).variance (g t i) (u t).clock
  rw [Real.dist_eq]
  change |(u t).parameter - (u (t + 1)).parameter| ≤ _
  have hmove : (u t).parameter - (u (t + 1)).parameter =
      (1 / 100 * (u t).parameter + d) * rate t := by
    rw [show u (t + 1) = _ from hg t i]
    dsimp only [scalarNativeStep, d]
    ring
  rw [hmove, abs_mul, abs_of_nonneg (hr t).1]
  apply mul_le_mul_of_nonneg_right _ (hr t).1
  refine (abs_add_le _ _).trans ?_
  rw [abs_mul, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 1 / 100)]
  exact add_le_add (by linarith only [hcap]) hd.le

/-- Arbitrarily small positive geometric continuations of the original seed-17
run converge. The error bound is in the sup norm of all weights. The exact table,
minibatches, both moment buffers and clock are carried through update 2000.
Source: the seed-17 training schedule and the native direction estimate of WD13. -/
theorem division_adamW_geometric_continuation {amplitude : ℝ}
    (ha : 0 < amplitude) (ha' : amplitude ≤ 1) :
    let tail (t : ℕ) := amplitude * (1 / 2 : ℝ) ^ t
    let B := max ‖initialWeights 8 16 4 17‖ (170 : ℝ)
    ∃ (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t, divisionAdamWContinuation tail t = some (state t)) ∧
      (∀ t, (state t).table = (state 0).table) ∧
      (∀ t, 0 < tail t) ∧ Tendsto tail atTop (𝓝 0) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      dist (state 0).weights w ≤ (B / 100 + 17 / 10) * (2 * amplitude) := by
  let tail (t : ℕ) := amplitude * (1 / 2 : ℝ) ^ t
  let rate := divisionAdamWExtendedRate tail
  choose s hs using scheduledRun_total rate
  have hr (t : ℕ) : 0 ≤ rate t ∧ rate t ≤ 1 := by
    dsimp only [rate, divisionAdamWExtendedRate]
    split
    · unfold divisionAdamWRate
      split
      · rename_i h
        have ht : ((t + 1 : ℕ) : ℝ) ≤ 20 := by exact_mod_cast h
        constructor <;> linarith [Nat.cast_nonneg (α := ℝ) (t + 1)]
      · let x := Real.pi * ((t + 1 - 20 : ℕ) : ℝ) / 1980
        change 0 ≤ (1 + Real.cos x) / 10 ∧ (1 + Real.cos x) / 10 ≤ 1
        constructor <;> linarith [Real.neg_one_le_cos (x := x), Real.cos_le_one (x := x)]
    · exact ⟨by dsimp [tail]; positivity,
        (mul_le_of_le_one_right ha.le (pow_le_one₀ (by norm_num) (by norm_num))).trans ha'⟩
  let state (t : ℕ) := s (2000 + t)
  let C := max ‖initialWeights 8 16 4 17‖ (170 : ℝ) / 100 + 17 / 10
  have hstates (t : ℕ) : divisionAdamWContinuation tail t = some (state t) :=
    (scheduledRun_tail tail t).symm.trans (hs (2000 + t))
  have ht (t : ℕ) : rate (2000 + t) = tail t := by simp [rate, divisionAdamWExtendedRate]
  have hdist (t : ℕ) : dist (state t).weights (state (t + 1)).weights ≤ C * tail t := by
    simpa only [state, ← Nat.add_assoc, ht, C] using step_dist rate s hs hr (2000 + t)
  have hsum : HasSum tail (2 * amplitude) := by
    simpa only [tail, mul_comm amplitude 2] using hasSum_geometric_two.mul_left amplitude
  obtain ⟨w, hw⟩ := cauchySeq_tendsto_of_complete
    (cauchySeq_of_dist_le_of_summable _ hdist (hsum.summable.mul_left C))
  refine ⟨state, w, hstates, ?_, fun t => by dsimp [tail]; positivity, ?_, hw, ?_⟩
  · intro t
    induction t with
    | zero => rfl
    | succ t ih =>
      have hst : divisionAdamWStepWithRate (tail t) (2000 + t) (state t) = some (state (t + 1)) := by
        simpa only [divisionAdamWContinuation, hstates t, Option.bind_some] using hstates (t + 1)
      exact (step_optimizer hst).1.trans ih
  · simpa only [tail, mul_zero] using
      (tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num : (0 : ℝ) ≤ 1 / 2)
        (by norm_num)).const_mul amplitude
  · simpa only [Nat.zero_add, (hsum.mul_left C).tsum_eq] using
      dist_le_tsum_of_dist_le_of_tendsto _ hdist (hsum.summable.mul_left C) hw 0

example := division_adamW_geometric_continuation (amplitude := 1 / 100000000)
  (by norm_num) (by norm_num)

end Transformer.Rotate90.CapriMicro
