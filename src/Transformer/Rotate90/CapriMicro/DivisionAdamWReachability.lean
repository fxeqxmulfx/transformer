module

public import Transformer.Rotate90.CapriMicro.DivisionAdamWStability

/-!
# Reachable strict limits of the Capri Micro AdamW continuation

Source: `review/flat_spectrum.md`, *Minibatch AdamW on the same split*.
The limit conjecture permits arbitrary positive continuation rates before
they tend to zero. A finite positive-rate prefix can reach an open region,
and a sufficiently small geometric tail keeps its limit in that region.
The direction bound still comes from the complete initialized history.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Set
open scoped Topology

/-- Rates at and beyond the completed prefix cannot change its state. -/
theorem divisionAdamWContinuation_eq_of_rates {r r' : ℕ → ℝ} (n : ℕ)
    (h : ∀ t < n, r t = r' t) (seed : UInt32 := 17) :
    divisionAdamWContinuation r n seed = divisionAdamWContinuation r' n seed := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [divisionAdamWContinuation, divisionAdamWContinuation,
      ih (fun t ht => h t (ht.trans (Nat.lt_succ_self n))), h n (Nat.lt_succ_self n)]

/-- Append a positive geometric tail after any finite positive continuation
prefix. The error bound uses the weights at that reached anchor. The moments
and sampler are carried from the original seed through every update. -/
theorem division_adamW_geometric_after {seed : UInt32} {rates : ℕ → ℝ}
    {n : ℕ} {s : DivisionAdamWState}
    (hs : divisionAdamWContinuation rates n seed = some s) (hr : ∀ t < n, 0 < rates t)
    {amplitude : ℝ} (ha : 0 < amplitude) (ha' : amplitude ≤ 1) :
    let tail (t : ℕ) := amplitude * (1 / 2 : ℝ) ^ t
    let extension (t : ℕ) := if t < n then rates t else tail (t - n)
    let C := max ‖s.weights‖ (170 : ℝ) / 100 + 17 / 10
    ∃ (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t, divisionAdamWContinuation extension t seed = some (state t)) ∧ state n = s ∧
      (∀ t, (state t).table = s.table) ∧ (∀ t, 0 < extension t) ∧
      Tendsto extension atTop (𝓝 0) ∧ Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      dist s.weights w ≤ C * (2 * amplitude) := by
  let tail (t : ℕ) := amplitude * (1 / 2 : ℝ) ^ t
  let extension (t : ℕ) := if t < n then rates t else tail (t - n)
  let rate := divisionAdamWExtendedRate extension
  let C := max ‖s.weights‖ (170 : ℝ) / 100 + 17 / 10
  choose full hfull using fun t => scheduledRun_total rate t seed
  let state (t : ℕ) := full (2000 + t)
  have hstates (t : ℕ) : divisionAdamWContinuation extension t seed = some (state t) :=
    (scheduledRun_tail extension t seed).symm.trans (hfull (2000 + t))
  have hanchor : state n = s := by
    apply Option.some.inj
    rw [← hstates n, divisionAdamWContinuation_eq_of_rates n (fun t ht => ite_eq_left ht) seed, hs]
  have htail (t : ℕ) : extension (n + t) = tail t := by simp [extension]
  have hrate (t : ℕ) : rate (2000 + t) = extension t := by simp [rate, divisionAdamWExtendedRate]
  have hpos (t : ℕ) : 0 < tail t := by dsimp [tail]; positivity
  have hsmall (t : ℕ) : tail t ≤ 1 :=
    (mul_le_of_le_one_right ha.le (pow_le_one₀ (by norm_num) (by norm_num))).trans ha'
  have hlegal (t : ℕ) (ht : 2000 + n ≤ t) : 0 ≤ rate t ∧ rate t ≤ 1 := by
    obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le ht
    rw [Nat.add_assoc, hrate, htail]
    exact ⟨(hpos k).le, hsmall k⟩
  have hdist (t : ℕ) : dist (state (n + t)).weights (state (n + t + 1)).weights ≤ C * tail t := by
    have hfullAnchor : full (2000 + n) = s := hanchor
    have hcurrent : 2000 + n + t = 2000 + (n + t) := Nat.add_assoc _ _ _
    have hnext : 2000 + n + t + 1 = 2000 + (n + t + 1) := by omega
    have hrateAt : rate (2000 + n + t) = tail t := by rw [hcurrent, hrate, htail]
    have h := scheduledRun_dist_from rate full (2000 + n) hfull hlegal (2000 + n + t) (by omega)
    rw [hrateAt, hnext, hcurrent, hfullAnchor] at h
    exact h
  have hsum : HasSum tail (2 * amplitude) := by
    simpa only [tail, mul_comm amplitude 2] using hasSum_geometric_two.mul_left amplitude
  obtain ⟨w, hw⟩ := cauchySeq_tendsto_of_complete
    (cauchySeq_of_dist_le_of_summable _ hdist (hsum.summable.mul_left C))
  have hweights : Tendsto (fun t => (state t).weights) atTop (𝓝 w) := by
    apply (tendsto_add_atTop_iff_nat n).mp
    simpa only [Nat.add_comm] using hw
  refine ⟨state, w, hstates, hanchor, ?_, ?_, ?_, hweights, ?_⟩
  · intro t
    rw [← hanchor]
    exact (scheduledRun_table hfull (2000 + t)).trans (scheduledRun_table hfull (2000 + n)).symm
  · intro t
    by_cases ht : t < n
    · simpa only [extension, ite_eq_left ht] using hr t ht
    · simpa only [extension, ite_eq_right ht] using hpos (t - n)
  · change Tendsto extension atTop (𝓝 0)
    apply (tendsto_add_atTop_iff_nat n).mp
    have hshift : (fun t => extension (t + n)) = tail := funext fun t => by rw [Nat.add_comm, htail]
    rw [hshift]
    simpa only [tail, mul_zero] using
      (tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num : (0 : ℝ) ≤ 1 / 2)
        (by norm_num)).const_mul amplitude
  · simpa only [Nat.zero_add, Nat.add_zero, hanchor, (hsum.mul_left C).tsum_eq] using
      dist_le_tsum_of_dist_le_of_tendsto _ hdist (hsum.summable.mul_left C) hw 0

/-- Any reached checkpoint in an open region admits a positive continuation
whose limit lies in the same region, with every rate before the checkpoint
preserved. Source: the continuation in the original division conjecture. -/
theorem division_adamW_limit_mem_of_reached_open {seed : UInt32} {S : Set (Weights 8 16 4)}
    (hS : IsOpen S)
    {rates : ℕ → ℝ} {n : ℕ} {s : DivisionAdamWState}
    (hs : divisionAdamWContinuation rates n seed = some s) (hr : ∀ t < n, 0 < rates t)
    (hmem : s.weights ∈ S) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t < n, rate t = rates t) ∧ (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      state n = s ∧ (∀ t, (state t).table = s.table) ∧ (∀ t, 0 < rate t) ∧
      Tendsto rate atTop (𝓝 0) ∧ Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧ w ∈ S := by
  obtain ⟨radius, hradius, hball⟩ := Metric.isOpen_iff.mp hS s.weights hmem
  let C := max ‖s.weights‖ (170 : ℝ) / 100 + 17 / 10
  have hC : 0 < C := by dsimp only [C]; positivity
  let amplitude := min 1 (radius / (4 * C))
  have ha : 0 < amplitude := lt_min (by norm_num) (by positivity)
  let rate (t : ℕ) := if t < n then rates t else amplitude * (1 / 2 : ℝ) ^ (t - n)
  obtain ⟨state, w, hrun, hanchor, htable, hpos, hrate, hw, hdist⟩ :=
    division_adamW_geometric_after hs hr ha (min_le_left _ _)
  have hcap : amplitude * (4 * C) ≤ radius :=
    (le_div_iff₀ (by positivity)).mp (min_le_right _ _)
  refine ⟨rate, state, w, fun t ht => ite_eq_left ht, hrun, hanchor, htable, hpos, hrate, hw, ?_⟩
  apply hball (Metric.mem_ball.mpr ?_)
  rw [dist_comm]
  change dist s.weights w ≤ C * (2 * amplitude) at hdist
  linarith

/-- The strict version of the division limit problem is equivalent to finite
reachability after update 2000. An open neighborhood of a strict limit
contains a reached checkpoint. Conversely, the checkpoint can be followed
by a geometric tail. This equivalence uses the original split throughout. -/
theorem division_adamW_strict_limit_iff_reached (χ : MulChar (ZMod 97) ℂ) :
    (∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t, divisionAdamWContinuation rate t = some (state t)) ∧
      (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      w ∈ divisionStrictBounds (divisionObserved (state 0).table) χ) ↔
    ∃ (n : ℕ) (rates : ℕ → ℝ) (s : DivisionAdamWState),
      divisionAdamWContinuation rates n = some s ∧ (∀ t < n, 0 < rates t) ∧
      s.weights ∈ divisionStrictBounds (divisionObserved s.table) χ := by
  constructor
  · rintro ⟨rate, state, w, hstates, hpos, _, hw, hmem⟩
    have he := hw.eventually
      ((isOpen_divisionStrictBounds _ χ).mem_nhds hmem)
    obtain ⟨n, hn⟩ := eventually_atTop.mp he
    choose full hfull using scheduledRun_total (divisionAdamWExtendedRate rate)
    have hstate (t : ℕ) : state t = full (2000 + t) := Option.some.inj
      ((hstates t).symm.trans ((scheduledRun_tail rate t).symm.trans (hfull (2000 + t))))
    have htable : (state n).table = (state 0).table := by
      rw [hstate n, hstate 0]
      exact (scheduledRun_table hfull (2000 + n)).trans (scheduledRun_table hfull 2000).symm
    exact ⟨n, rate, state n, hstates n, fun t _ => hpos t, htable.symm ▸ hn n le_rfl⟩
  · rintro ⟨n, rates, s, hs, hpos, hmem⟩
    obtain ⟨rate, state, w, _, hstates, _, htable, hrate, hlim, hw, hstrict⟩ :=
      division_adamW_limit_mem_of_reached_open (isOpen_divisionStrictBounds _ χ) hs hpos hmem
    exact ⟨rate, state, w, hstates, hrate, hlim, hw, htable 0 ▸ hstrict⟩

example : ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
    rate 0 = 2 ∧ (∀ t, divisionAdamWContinuation rate t = some (state t)) ∧
    Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧ dist w (state 1).weights < 1 := by
  let rates : ℕ → ℝ := fun _ => 2
  obtain ⟨s, hs⟩ := scheduledRun_total (divisionAdamWExtendedRate rates) 2001
  have hstart : divisionAdamWContinuation rates 1 = some s :=
    (scheduledRun_tail rates 1).symm.trans hs
  obtain ⟨rate, state, w, hrate, hrun, hanchor, _, _, _, hw, hmem⟩ :=
    division_adamW_limit_mem_of_reached_open (S := Metric.ball s.weights 1)
      Metric.isOpen_ball hstart (fun _ _ => by norm_num [rates])
      (Metric.mem_ball_self (by norm_num))
  exact ⟨rate, state, w, hrate 0 (by decide), hrun, hw, hanchor.symm ▸ Metric.mem_ball.mp hmem⟩

example (χ : MulChar (ZMod 97) ℂ) {rates : ℕ → ℝ} {n : ℕ} {s : DivisionAdamWState}
    (hs : divisionAdamWContinuation rates n = some s) (hr : ∀ t < n, 0 < rates t)
    (hmem : s.weights ∈ divisionStrictBounds (divisionObserved s.table) χ) :=
  division_adamW_limit_mem_of_reached_open (isOpen_divisionStrictBounds _ χ) hs hr hmem

example := division_adamW_strict_limit_iff_reached (1 : MulChar (ZMod 97) ℂ)

end Transformer.Rotate90.CapriMicro
