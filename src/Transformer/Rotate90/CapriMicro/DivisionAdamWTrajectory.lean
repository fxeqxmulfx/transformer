module

public import Transformer.Rotate90.CapriMicro.DivisionAdamW
public import Transformer.Rotate90.CapriMini.Total
public import Transformer.Grokking.AdamW.ScheduledParameterBox
public import Mathlib.Topology.Algebra.InfiniteSum.Real

/-!
# Summable continuations of the exact Capri Micro AdamW trajectory

Source: `review/flat_spectrum.md`, *Minibatch AdamW on the same split* and WD13.
Each seeded prefix retains the reference sampler, both moment buffers and their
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

/-- Run the specified seed and its sampler with an explicit rate per update. -/
noncomputable def scheduledRun (rate : ℕ → ℝ) (completed : ℕ) (seed : UInt32 := 17) :
    Option DivisionAdamWState :=
  match completed with
  | 0 => divisionAdamWInitial seed
  | t + 1 => (scheduledRun rate t seed).bind (divisionAdamWStepWithRate (rate t) t)

private theorem initial_total (seed : UInt32) : ∃ s, divisionAdamWInitial seed = some s := by
  obtain ⟨table, htable⟩ := CapriMini.shuffle_total (n := 9312) (by decide)
    ⟨seed.toNat ^^^ 0x73706C6974730002, Vector.ofFn id⟩
  obtain ⟨sampler, hsampler⟩ := CapriMini.shuffle_total (n := 4656) (by decide)
    ⟨seed.toNat ^^^ 0x6261746368657303, Vector.ofFn id⟩
  simp only [divisionAdamWInitial, Reference.splitOrder, Reference.firstEpoch,
    Reference.firstShuffle, htable, hsampler, Option.map_some]
  exact ⟨_, rfl⟩

private theorem step_total (rate : ℝ) (t : ℕ) (s : DivisionAdamWState) :
    ∃ next, divisionAdamWStepWithRate rate t s = some next := by
  obtain ⟨batch, hbatch⟩ := CapriMini.scheduledBatch_total _ t s.table s.sampler
  simp [divisionAdamWStepWithRate, hbatch]

/-- The seed and sampler supply a state at each update for any rates. -/
theorem scheduledRun_total (rate : ℕ → ℝ) (t : ℕ) (seed : UInt32 := 17) :
    ∃ s, scheduledRun rate t seed = some s := by
  induction t with
  | zero => exact initial_total seed
  | succ t ih =>
    obtain ⟨s, hs⟩ := ih
    simpa only [scheduledRun, hs, Option.bind_some] using step_total (rate t) t s

private theorem scheduledRun_prefix (tail : ℕ → ℝ) (t : ℕ) (ht : t ≤ 2000) (seed : UInt32) :
    scheduledRun (divisionAdamWExtendedRate tail) t seed = divisionAdamWRun t seed := by
  induction t with
  | zero => rfl
  | succ t ih =>
    have hlt : t < 2000 := by omega
    rw [scheduledRun, divisionAdamWRun, ih hlt.le, divisionAdamWExtendedRate, ite_eq_left hlt]
    rfl

/-- All states of the original seeded prefix exist without evaluating
the gradients. The reference sampler accounts for totality. -/
theorem divisionAdamW_prefix_total (seed : UInt32 := 17) :
    ∃ state : ℕ → DivisionAdamWState, ∀ t ≤ 2000, divisionAdamWRun t seed = some (state t) := by
  let tail : ℕ → ℝ := fun _ => 0
  choose state hs using fun t => scheduledRun_total (divisionAdamWExtendedRate tail) t seed
  exact ⟨state, fun t ht => (scheduledRun_prefix tail t ht seed).symm.trans (hs t)⟩

/-- Appending the rates at the schedule boundary gives the defined continuation. -/
theorem scheduledRun_tail (tail : ℕ → ℝ) (k : ℕ) (seed : UInt32 := 17) :
    scheduledRun (divisionAdamWExtendedRate tail) (2000 + k) seed =
      divisionAdamWContinuation tail k seed := by
  induction k with
  | zero => exact scheduledRun_prefix tail 2000 le_rfl seed
  | succ k ih =>
    rw [← Nat.add_assoc, scheduledRun, ih, divisionAdamWContinuation,
      divisionAdamWExtendedRate, ite_eq_right (by omega), Nat.add_sub_cancel_left]

private theorem initial_optimizer {seed : UInt32} {s : DivisionAdamWState}
    (h : divisionAdamWInitial seed = some s) (i : Coordinate 8 16 4) :
    s.optimizer i = seededScalarState (initialWeights 8 16 4 seed i) := by
  unfold divisionAdamWInitial at h
  cases hs : Reference.splitOrder seed <;> cases hb : Reference.firstEpoch seed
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

/-- Consecutive states are linked by the native update at that rate. -/
theorem scheduledRun_step {seed : UInt32} {rate : ℕ → ℝ} {s : ℕ → DivisionAdamWState}
    (hs : ∀ t, scheduledRun rate t seed = some (s t)) (t : ℕ) :
    divisionAdamWStepWithRate (rate t) t (s t) = some (s (t + 1)) := by
  simpa only [scheduledRun, hs t, Option.bind_some] using hs (t + 1)

/-- The split stays fixed throughout a supplied rate schedule. -/
theorem scheduledRun_table {seed : UInt32} {rate : ℕ → ℝ} {s : ℕ → DivisionAdamWState}
    (hs : ∀ t, scheduledRun rate t seed = some (s t)) : ∀ t, (s t).table = (s 0).table := by
  intro t
  induction t with
  | zero => rfl
  | succ t ih => exact (step_optimizer (scheduledRun_step hs t)).1.trans ih

/-- Each coordinate is a scalar native history seeded at the original weights.
The seed, sampler and rates are those of the supplied scheduled run. -/
theorem scheduledRun_scalarHistory {seed : UInt32} {rate : ℕ → ℝ} {s : ℕ → DivisionAdamWState}
    (hs : ∀ t, scheduledRun rate t seed = some (s t)) (i : Coordinate 8 16 4) :
    (s 0).optimizer i = seededScalarState (initialWeights 8 16 4 seed i) ∧
      ∃ g : ℕ → ℝ, ∀ t,
        (s (t + 1)).optimizer i = scalarNativeStep (9 / 10) (49 / 50)
          (1 / 100000000) (1 / 100) (rate t) ((s t).optimizer i) (g t) := by
  choose g hg using fun t => (step_optimizer (scheduledRun_step hs t)).2
  exact ⟨initial_optimizer (hs 0) i, fun t => g t i, fun t => hg t i⟩

example (i : Coordinate 8 16 4) :
    ∃ s : ℕ → DivisionAdamWState, (∀ t, scheduledRun (fun _ => 0) t = some (s t)) ∧
      (s 0).optimizer i = seededScalarState (initialWeights 8 16 4 17 i) := by
  choose s hs using scheduledRun_total (fun _ => 0)
  exact ⟨s, hs, (scheduledRun_scalarHistory hs i).1⟩

/-- The retained buffers bound the native direction throughout the run.
Starting from any reached anchor, only subsequent rates need to preserve
the scalar decay box to bound motion by the local rate. -/
theorem scheduledRun_dist_from {seed : UInt32} (rate : ℕ → ℝ) (s : ℕ → DivisionAdamWState) (anchor : ℕ)
    (hs : ∀ t, scheduledRun rate t seed = some (s t))
    (hr : ∀ t ≥ anchor, 0 ≤ rate t ∧ rate t ≤ 1) :
    let B := max ‖(s anchor).weights‖ (170 : ℝ)
    ∀ t ≥ anchor, dist (s t).weights (s (t + 1)).weights ≤ (B / 100 + 17 / 10) * rate t := by
  let B := max ‖(s anchor).weights‖ (170 : ℝ)
  have hB : 0 ≤ B := (by norm_num : (0 : ℝ) ≤ 170).trans (le_max_right _ _)
  dsimp only
  intro t ht
  apply (dist_pi_le_iff (mul_nonneg (by positivity) (hr t ht).1)).2
  intro i
  obtain ⟨hi, g, hg⟩ := scheduledRun_scalarHistory hs i
  let u := fun k => (s k).optimizer i
  have hd := scalar_scheduled_original_direction_ceiling (1 / 100000000) (1 / 100) rate u
    g hg (by simp [u, hi, seededScalarState])
    (by simp [u, hi, seededScalarState]) (by simp [u, hi, seededScalarState]) (by norm_num)
  have hbox (k : ℕ) (hk : anchor ≤ k) : |(u k).parameter| ≤ B := by
    induction k, hk using Nat.le_induction with
    | base =>
      have hlocal : |(u anchor).parameter| ≤ ‖(s anchor).weights‖ := by
        simpa only [DivisionAdamWState.weights, Real.norm_eq_abs] using
          norm_le_pi_norm (s anchor).weights i
      exact hlocal.trans (le_max_left _ _)
    | succ k hk ih =>
      have hrate := hr k hk
      have hkeep : 0 ≤ 1 - rate k * (1 / 100 : ℝ) := by linarith [hrate.2]
      change |((s (k + 1)).optimizer i).parameter| ≤ B
      rw [hg k]
      refine (scalar_parameter_abs_step_ceiling _ _ _ _ _ _ _ _ hkeep hrate.1 (hd k).le).trans ?_
      calc
        _ ≤ (1 - rate k * (1 / 100 : ℝ)) * B + rate k * (17 / 10) := by gcongr
        _ ≤ B := by
          have hdB : (17 / 10 : ℝ) ≤ B * (1 / 100) := by
            linarith [show (170 : ℝ) ≤ B from le_max_right _ _]
          nlinarith only [mul_le_mul_of_nonneg_left hdB hrate.1]
  have hcap := hbox t ht
  let d := nextBufferDirection (9 / 10) (49 / 50) (1 / 100000000)
    (u t).moment (u t).variance (g t) (u t).clock
  rw [Real.dist_eq]
  change |(u t).parameter - (u (t + 1)).parameter| ≤ _
  have hmove : (u t).parameter - (u (t + 1)).parameter =
      (1 / 100 * (u t).parameter + d) * rate t := by
    rw [show u (t + 1) = _ from hg t]
    dsimp only [scalarNativeStep, d]
    ring
  rw [hmove, abs_mul, abs_of_nonneg (hr t ht).1]
  apply mul_le_mul_of_nonneg_right _ (hr t ht).1
  refine (abs_add_le _ _).trans ?_
  rw [abs_mul, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 1 / 100)]
  exact add_le_add (by linarith only [hcap]) (hd t).le

/-- Arbitrarily small positive geometric continuations of the specified seed's
run converge. The error bound is in the sup norm of all weights. The exact table,
minibatches, both moment buffers and clock are carried through update 2000.
Source: the seed-17 training schedule and the native direction estimate of WD13. -/
theorem division_adamW_geometric_continuation {amplitude : ℝ}
    (ha : 0 < amplitude) (ha' : amplitude ≤ 1) (seed : UInt32 := 17) :
    let tail (t : ℕ) := amplitude * (1 / 2 : ℝ) ^ t
    let B := max ‖initialWeights 8 16 4 seed‖ (170 : ℝ)
    ∃ (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t, divisionAdamWContinuation tail t seed = some (state t)) ∧
      (∀ t, (state t).table = (state 0).table) ∧
      (∀ t, 0 < tail t) ∧ Tendsto tail atTop (𝓝 0) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      dist (state 0).weights w ≤ (B / 100 + 17 / 10) * (2 * amplitude) := by
  let tail (t : ℕ) := amplitude * (1 / 2 : ℝ) ^ t
  let rate := divisionAdamWExtendedRate tail
  choose s hs using fun t => scheduledRun_total rate t seed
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
  let C := max ‖initialWeights 8 16 4 seed‖ (170 : ℝ) / 100 + 17 / 10
  have hstates (t : ℕ) : divisionAdamWContinuation tail t seed = some (state t) :=
    (scheduledRun_tail tail t seed).symm.trans (hs (2000 + t))
  have ht (t : ℕ) : rate (2000 + t) = tail t := by simp [rate, divisionAdamWExtendedRate]
  have hinit : (s 0).weights = initialWeights 8 16 4 seed := by
    funext i
    exact congrArg ScalarState.parameter (initial_optimizer (hs 0) i)
  have hdist (t : ℕ) : dist (state t).weights (state (t + 1)).weights ≤ C * tail t := by
    simpa only [state, ← Nat.add_assoc, ht, C, hinit] using
      scheduledRun_dist_from rate s 0 hs (fun k _ => hr k) (2000 + t) (Nat.zero_le _)
  have hsum : HasSum tail (2 * amplitude) := by
    simpa only [tail, mul_comm amplitude 2] using hasSum_geometric_two.mul_left amplitude
  obtain ⟨w, hw⟩ := cauchySeq_tendsto_of_complete
    (cauchySeq_of_dist_le_of_summable _ hdist (hsum.summable.mul_left C))
  refine ⟨state, w, hstates, ?_, fun t => by dsimp [tail]; positivity, ?_, hw, ?_⟩
  · exact fun t => (scheduledRun_table hs (2000 + t)).trans (scheduledRun_table hs 2000).symm
  · simpa only [tail, mul_zero] using
      (tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num : (0 : ℝ) ≤ 1 / 2)
        (by norm_num)).const_mul amplitude
  · simpa only [Nat.zero_add, (hsum.mul_left C).tsum_eq] using
      dist_le_tsum_of_dist_le_of_tendsto _ hdist (hsum.summable.mul_left C) hw 0

example := division_adamW_geometric_continuation (amplitude := 1 / 100000000)
  (by norm_num) (by norm_num) 11

end Transformer.Rotate90.CapriMicro
