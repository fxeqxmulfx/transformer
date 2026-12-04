module

public import Transformer.Rotate90.CapriMicro.DivisionCycleMaps

/-!
# Assigning different learning rates to the native batch phases

Source: `review/flat_spectrum.md`, *Rate-independent balance on the periodic sampler*.
Positive periodic rates in decay coordinates give vanishing native
rates. A full cycle is one exact averaging step with the prescribed
relative weight on each adaptive direction.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Filter
open scoped Topology

private theorem effective_le_period_sum {p : ℕ} (hp : 0 < p) {effective : ℕ → ℝ}
    (hperiod : Function.Periodic effective p) (hpos : ∀ t, 0 ≤ effective t) (t : ℕ) :
    effective t ≤ ∑ r ∈ range p, effective r := by
  have he := hperiod.nat_mul (t / p) (t % p)
  change effective (t % p + (t / p) * p) = effective (t % p) at he
  rw [Nat.mul_comm (t / p) p, Nat.mod_add_div] at he
  rw [he]
  exact single_le_sum (fun r _ => hpos r) (mem_range.mpr (Nat.mod_lt _ hp))

private theorem effective_sum_at_period {p : ℕ} {effective : ℕ → ℝ}
    (hperiod : Function.Periodic effective p) (n : ℕ) :
    (∑ t ∈ range (n * p), effective t) = (n : ℝ) * ∑ r ∈ range p, effective r := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Nat.succ_mul, sum_range_add, ih, Nat.cast_succ, add_mul, one_mul]
    congr 1
    exact sum_congr rfl fun r _ => by
      rw [Nat.add_comm]
      exact hperiod.nat_mul n r

/-- Positive periodic effective rates give a strictly positive native
continuation schedule tending to zero. -/
theorem divisionNativeRate_periodic {initial : ℝ} (hi : 0 < initial)
    {p : ℕ} (hp : 0 < p) {effective : ℕ → ℝ}
    (hperiod : Function.Periodic effective p) (hpos : ∀ t, 0 < effective t) :
    (∀ t, 0 < divisionNativeRate initial effective t) ∧
      Tendsto (divisionNativeRate initial effective) atTop (𝓝 0) := by
  let M := ∑ r ∈ range p, effective r
  have hM : 0 < M := sum_pos (fun r _ => hpos r) (nonempty_range_iff.mpr hp.ne')
  have hsum : Tendsto (fun t => ∑ k ∈ range t, effective k) atTop atTop := by
    have h := ((tendsto_natCast_atTop_atTop (R := ℝ)).comp
      (Nat.tendsto_div_const_atTop hp.ne')).atTop_mul_const hM
    refine tendsto_atTop_mono (fun t => ?_) h
    change ((t / p : ℕ) : ℝ) * M ≤ _
    rw [← effective_sum_at_period hperiod]
    exact sum_le_sum_of_subset_of_nonneg (range_mono (Nat.div_mul_le_self t p))
      (fun k _ _ => (hpos k).le)
  refine ⟨fun t => (divisionNativeRate_pos_lt hi hpos t).1, ?_⟩
  refine squeeze_zero (g := fun t => divisionDecayScale initial effective (t + 1) * M)
    (fun t => (divisionNativeRate_pos_lt hi hpos t).1.le) ?_ ?_
  · intro t
    exact mul_le_mul_of_nonneg_left (effective_le_period_sum hp hperiod (fun k => (hpos k).le) t)
      (divisionDecayScale_pos hi (fun t => (hpos t).le) _).le
  · have hscale := (divisionDecayScale_tendsto_zero_of_sum (initial := initial) hsum).comp
      (tendsto_add_atTop_nat 1)
    simpa only [Function.comp_apply, zero_mul] using hscale.mul_const M

/-- The scale at the start of a tail times one period's total effective
rate bounds each native rate on that tail. -/
theorem divisionNativeRate_periodic_le_from {initial : ℝ} (hi : 0 < initial)
    {p : ℕ} (hp : 0 < p) {effective : ℕ → ℝ}
    (hperiod : Function.Periodic effective p) (hpos : ∀ t, 0 ≤ effective t)
    {start t : ℕ} (ht : start ≤ t) :
    divisionNativeRate initial effective t ≤
      divisionDecayScale initial effective (start + 1) * ∑ r ∈ range p, effective r := by
  have hmass (k : ℕ) : 0 ≤ ∑ r ∈ range k, effective r := sum_nonneg fun r _ => hpos r
  have hmono : (∑ r ∈ range (start + 1), effective r) ≤ ∑ r ∈ range (t + 1), effective r :=
    sum_le_sum_of_subset_of_nonneg (range_mono (Nat.add_le_add_right ht 1)) (fun r _ _ => hpos r)
  have hscale : divisionDecayScale initial effective (t + 1) ≤
      divisionDecayScale initial effective (start + 1) := by
    have hden (k : ℕ) : 0 < initial⁻¹ + (∑ r ∈ range k, effective r) / 100 :=
      add_pos_of_pos_of_nonneg (inv_pos.mpr hi) (div_nonneg (hmass k) (by norm_num))
    unfold divisionDecayScale
    exact (inv_le_inv₀ (hden _) (hden _)).mpr
      (add_le_add le_rfl (div_le_div_of_nonneg_right hmono (by norm_num)))
  exact mul_le_mul hscale (effective_le_period_sum hp hperiod hpos t) (hpos t)
    (divisionDecayScale_pos hi hpos (start + 1)).le

/-- Any strictly positive share on each phase can be repeated in the
effective rates, with a strictly positive vanishing native schedule. -/
theorem divisionNativeRate_of_phase_shares {initial : ℝ} (hi : 0 < initial)
    {p : ℕ} (hp : 0 < p) (share : Fin p → ℝ) (hshare : ∀ r, 0 < share r) :
    ∃ effective : ℕ → ℝ, Function.Periodic effective p ∧ (∀ t, 0 < effective t) ∧
      (∀ r : Fin p, effective r = share r) ∧
      (∀ t, 0 < divisionNativeRate initial effective t) ∧
      Tendsto (divisionNativeRate initial effective) atTop (𝓝 0) := by
  let effective (t : ℕ) := share ⟨t % p, Nat.mod_lt _ hp⟩
  have hper (t : ℕ) : effective (t + p) = effective t := by
    unfold effective
    congr 1
    exact Fin.ext (Nat.add_mod_right t p)
  have hpos (t : ℕ) : 0 < effective t := hshare _
  refine ⟨effective, hper, hpos, ?_, divisionNativeRate_periodic hi hp hper hpos⟩
  intro r
  unfold effective
  congr 1
  exact Fin.ext (Nat.mod_eq_of_lt r.isLt)

/-- At a period boundary, rebasing preserves the effective phase rates. -/
theorem divisionDecayScale_rebase_period (initial : ℝ) {p : ℕ} {effective : ℕ → ℝ}
    (hperiod : Function.Periodic effective p) (n t : ℕ) :
    divisionDecayScale initial effective (n * p + t) =
      divisionDecayScale (divisionDecayScale initial effective (n * p)) effective t := by
  rw [divisionDecayScale_rebase]
  congr 1
  funext k
  rw [Nat.add_comm]
  exact hperiod.nat_mul n k

/-- The original native rate agrees with its rebase at a period boundary. -/
theorem divisionNativeRate_rebase_period (initial : ℝ) {p : ℕ} {effective : ℕ → ℝ}
    (hperiod : Function.Periodic effective p) (n t : ℕ) :
    divisionNativeRate initial effective (n * p + t) =
      divisionNativeRate (divisionDecayScale initial effective (n * p)) effective t := by
  unfold divisionNativeRate
  rw [Nat.add_assoc, divisionDecayScale_rebase_period initial hperiod]
  congr 1
  rw [Nat.add_comm (n * p)]
  exact hperiod.nat_mul n t

/-- The exact block update is a mixture of the starting weights and
the rate-weighted directions computed with the moving native state. -/
theorem divisionContinuation_periodic_rate_block_from {initial : ℝ} (hi : 0 < initial)
    {p : ℕ} (hp : 0 < p) {effective : ℕ → ℝ}
    (hperiod : Function.Periodic effective p) (hpos : ∀ t, 0 < effective t)
    {seed : UInt32} {native : ℕ → ℝ} {s : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation native t seed = some (s t))
    (anchor : ℕ) (hrate : ∀ t, native (anchor + t) = divisionNativeRate initial effective t)
    (n : ℕ) (i : Coordinate 8 16 4) :
    let total := ∑ r ∈ range p, effective r
    let a := divisionCycleBlockGain initial total n
    (s (anchor + (n + 1) * p)).weights i = (1 - a) * (s (anchor + n * p)).weights i +
      a * (-100 * ((∑ r ∈ range p, effective r *
        divisionNativeDirection (s (anchor + (n * p + r))) (anchor + (n * p + r)) i) / total)) := by
  let M := ∑ r ∈ range p, effective r
  let C := 100 * initial⁻¹
  let x (k : ℕ) := (s (anchor + k * p)).weights i
  let d (t : ℕ) := divisionNativeDirection (s (anchor + t)) (anchor + t) i
  let S (k : ℕ) := ∑ t ∈ range (k * p), effective t * d t
  let D := ∑ r ∈ range p, effective r * d (n * p + r)
  have hM : 0 < M := sum_pos (fun r _ => hpos r) (nonempty_range_iff.mpr hp.ne')
  have hC : 0 < C := by dsimp only [C]; positivity
  have hscaled (k : ℕ) : (C + (k : ℝ) * M) * x k = 100 * ((s anchor).weights i / initial - S k) := by
    have h := divisionAdamW_weight_eq_direction_sum_from hi (fun t => (hpos t).le) hpath anchor hrate (k * p) i
    rw [divisionDecayScale, effective_sum_at_period hperiod] at h
    change x k = (initial⁻¹ + (k : ℝ) * M / 100)⁻¹ * ((s anchor).weights i / initial - S k) at h
    rw [h]
    dsimp only [C]
    have hk : 0 < initial⁻¹ + (k : ℝ) * M / 100 := by positivity
    field_simp [hk.ne']
  have hS : S (n + 1) = S n + D := by
    dsimp only [S, D]
    rw [Nat.add_mul, one_mul, sum_range_add]
    congr 1
    exact sum_congr rfl fun r _ => by
      have he : effective (r + n * p) = effective r := hperiod.nat_mul n r
      rw [Nat.add_comm (n * p), he]
  have hd : 0 < C + ((n : ℝ) + 1) * M := by positivity
  let a := M / (C + ((n : ℝ) + 1) * M)
  change x (n + 1) = (1 - a) * x n + a * (-100 * (D / M))
  have hnext := hscaled (n + 1)
  rw [hS, Nat.cast_add, Nat.cast_one] at hnext
  calc
    _ = ((C + (n : ℝ) * M) * x n - 100 * D) / (C + ((n : ℝ) + 1) * M) := by
      apply (eq_div_iff hd.ne').mpr
      linear_combination hnext - hscaled n
    _ = _ := by
      dsimp only [a]
      field_simp [hd.ne', hM.ne']
      ring

/-- The block formula when the periodic rates start at update 2,000. -/
theorem divisionContinuation_periodic_rate_block {initial : ℝ} (hi : 0 < initial)
    {p : ℕ} (hp : 0 < p) {effective : ℕ → ℝ}
    (hperiod : Function.Periodic effective p) (hpos : ∀ t, 0 < effective t)
    {seed : UInt32} {s : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation (divisionNativeRate initial effective) t seed = some (s t))
    (n : ℕ) (i : Coordinate 8 16 4) :
    let total := ∑ r ∈ range p, effective r
    let a := divisionCycleBlockGain initial total n
    (s ((n + 1) * p)).weights i = (1 - a) * (s (n * p)).weights i +
      a * (-100 * ((∑ r ∈ range p, effective r *
        divisionNativeDirection (s (n * p + r)) (n * p + r) i) / total)) := by
  simpa only [Nat.zero_add] using
    divisionContinuation_periodic_rate_block_from hi hp hperiod hpos hpath 0
      (fun t => by rw [Nat.zero_add]) n i

example := divisionNativeRate_periodic (initial := 1) zero_lt_one
  (p := 10) (by decide) (effective := fun _ => 1) (fun _ => rfl) (fun _ => zero_lt_one)

example := divisionNativeRate_of_phase_shares (initial := 1) zero_lt_one
  (p := 10) (by decide) (fun r => (r.val : ℝ) + 1) (fun _ => by positivity)

end Transformer.Rotate90.CapriMicro
