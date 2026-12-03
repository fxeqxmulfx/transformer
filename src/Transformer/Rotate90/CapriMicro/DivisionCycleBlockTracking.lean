module

public import Transformer.Rotate90.CapriMicro.DivisionCycleFiniteTracking
public import Transformer.Rotate90.CapriMicro.DivisionCycleAverageTracking

/-!
# Finite tracking over a whole native cycle

Source: `review/flat_spectrum.md`, *A finite entry test for the native attraction region*.
Motion within a period controls the gradients and both buffers. The same
direction bound applies to every positive weighted average of the period.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset

/-- Summing the finite step bounds controls every displacement within a block. -/
theorem dist_add_le_of_cycle_steps {E : Type*} [PseudoMetricSpace E] (w : ℕ → E)
    (start period : ℕ) (step : ℝ)
    (hstep : ∀ r < period, dist (w (start + r)) (w (start + r + 1)) ≤ step) :
    ∀ r ≤ period, dist (w (start + r)) (w start) ≤ (r : ℝ) * step := by
  intro r
  induction r with
  | zero => simp
  | succ r ih =>
    intro hr
    have h := (dist_triangle (w (start + r + 1)) (w (start + r)) (w start)).trans
      (add_le_add ((dist_comm _ _).le.trans (hstep r (by omega))) (ih (by omega)))
    rw [Nat.add_assoc] at h
    rw [Nat.cast_succ]
    linarith only [h]

/-- On a period that stays in the gradient region, maintain the two raw
buffer budgets and bound the weighted native direction at the start weights. -/
theorem divisionCycle_finite_block_tracking_from_of_modulus {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (anchor n : ℕ) (coeff : ℕ → ℝ) (hc : ∀ r, 0 < coeff r)
    (hbatch : ∀ r < p, (divisionContinuationSample (s (anchor + n * p + r)) (anchor + n * p + r)).2 = batch (anchor + n * p + r))
    {U : Set (Weights 8 16 4)} (hU : ∀ r ≤ p, (s (anchor + n * p + r)).weights ∈ U)
    {B step cap em ev : ℝ} (modulus : ℝ → ℝ) (hmod : IsDivisionCycleModulus modulus) (hstep₀ : 0 ≤ step)
    (hB : ∀ i k w, w ∈ U → |divisionCycleGradient w batch i k| ≤ B)
    (hL : ∀ i k w v, w ∈ U → v ∈ U →
      |divisionCycleGradient w batch i k - divisionCycleGradient v batch i k| ≤ modulus (dist w v))
    (hstep : ∀ r < p, dist (s (anchor + n * p + r)).weights (s (anchor + n * p + r + 1)).weights ≤ step)
    (hcap : ∀ r < p, (98 / 100 : ℝ) ^ (2001 + (anchor + n * p + r)) ≤ cap) (hcap' : cap < 1)
    (hm : modulus step ≤ em / 10) (hv : 2 * B * (modulus step) ≤ ev / 50)
    (hstart : DivisionCycleBuffersClose (s (anchor + n * p)) p batch (anchor + n * p) em ev) :
    let total := ∑ r ∈ range p, coeff r
    let scale := modulus ((p : ℝ) * step)
    DivisionCycleBuffersClose (s (anchor + n * p + p)) p batch (anchor + n * p + p) em ev ∧
      ∀ i, |((∑ r ∈ range p, coeff r * divisionNativeDirection (s (anchor + n * p + r)) (anchor + n * p + r) i) / total) -
        ((∑ r ∈ range p, coeff r * divisionFrozenCycleDirection (s (anchor + n * p)).weights p batch i (anchor + r)) / total)| ≤
        divisionCycleDirectionError B cap (em + scale) (ev + 2 * B * scale) := by
  let w (t : ℕ) := (s t).weights
  let t := anchor + n * p
  have hbase : w t ∈ U := by simpa only [w, t, Nat.add_zero] using hU 0 (Nat.zero_le _)
  have hB₀ : 0 ≤ B := (abs_nonneg _).trans (hB (.inl (0, (0, 0))) 0 _ hbase)
  have hchange {x y : Weights 8 16 4} {D : ℝ} (hx : x ∈ U) (hy : y ∈ U)
      (hd : dist x y ≤ D) (i : Coordinate 8 16 4) (k : ℕ) :
      |divisionCycleGradient x batch i k - divisionCycleGradient y batch i k| ≤ modulus D ∧
      |divisionCycleGradient x batch i k ^ 2 - divisionCycleGradient y batch i k ^ 2| ≤ 2 * B * (modulus D) := by
    have h := (hL i k x y hx hy).trans (hmod.monotone hd)
    exact ⟨h, (abs_sq_sub_le_of_bounds (hB i k x hx) (hB i k y hy)).trans
      (mul_le_mul_of_nonneg_left h (by positivity))⟩
  have hbuffers (r : ℕ) : r ≤ p → DivisionCycleBuffersClose (s (t + r)) p batch (t + r) em ev := by
    induction r with
    | zero => intro _; simpa only [Nat.add_zero] using hstart
    | succ r ih =>
      intro hr
      have hnext : w (t + r + 1) ∈ U := by simpa only [w, t, Nat.add_assoc] using hU (r + 1) hr
      have h := hchange (hU r (by omega)) hnext (hstep r (by omega))
      simpa only [t, Nat.add_assoc] using divisionCycleBuffersClose_succ hpath hp (hbatch r (by omega))
        (ih (by omega)) hm hv (fun i k => (h i k).1) (fun i k => (h i k).2)
  refine ⟨hbuffers p le_rfl, fun i => ?_⟩
  let e := divisionCycleDirectionError B cap (em + modulus ((p : ℝ) * step))
    (ev + 2 * B * (modulus ((p : ℝ) * step)))
  let d (r : ℕ) := divisionNativeDirection (s (t + r)) (t + r) i
  let f (r : ℕ) := divisionFrozenCycleDirection (w t) p batch i r
  let M := ∑ r ∈ range p, coeff r
  have hM : 0 < M := sum_pos (fun r _ => hc r) (nonempty_range_iff.mpr hp.ne')
  have hD (r : ℕ) (hr : r < p) : |d r - f (anchor + r)| ≤ e := by
    have hspan := dist_add_le_of_cycle_steps w t p step hstep r hr.le
    have hcast : (r : ℝ) ≤ p := by exact_mod_cast hr.le
    have h := hchange (hU r hr.le) hbase (hspan.trans (mul_le_mul_of_nonneg_right hcast hstep₀)) i
    have hh := divisionCycle_direction_error_le hpath hp (hbatch r hr) (hbuffers r hr.le)
      (hcap r hr) hcap' (w t) i (fun k => hB i k _ hbase) (fun k => (h k).1) (fun k => (h k).2)
    have he : f (t + r) = f (anchor + r) := by
      have hh' : f (anchor + r + n * p) = f (anchor + r) :=
        (divisionFrozenCycleDirection_periodic (w t) p hp hperiod i).nat_mul n (anchor + r)
      rw [add_right_comm anchor r (n * p)] at hh'
      exact hh'
    change |d r - f (t + r)| ≤ e at hh
    rwa [he] at hh
  change |(∑ r ∈ range p, coeff r * d r) / M - (∑ r ∈ range p, coeff r * f (anchor + r)) / M| ≤ e
  rw [← sub_div, ← sum_sub_distrib]
  simp only [← mul_sub, abs_div, abs_of_pos hM]
  apply (div_le_iff₀ hM).mpr
  calc
    _ ≤ ∑ r ∈ range p, |coeff r * (d r - f (anchor + r))| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ r ∈ range p, coeff r * e := by
      apply sum_le_sum
      intro r hr
      rw [abs_mul, abs_of_pos (hc r)]
      exact mul_le_mul_of_nonneg_left (hD r (mem_range.mp hr)) (hc r).le
    _ = e * M := by rw [mul_comm e]; exact (sum_mul _ _ _).symm

/-- Finite block tracking with a linear gradient modulus. -/
theorem divisionCycle_finite_block_tracking_from {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (anchor n : ℕ) (coeff : ℕ → ℝ) (hc : ∀ r, 0 < coeff r)
    (hbatch : ∀ r < p, (divisionContinuationSample (s (anchor + n * p + r)) (anchor + n * p + r)).2 = batch (anchor + n * p + r))
    {U : Set (Weights 8 16 4)} (hU : ∀ r ≤ p, (s (anchor + n * p + r)).weights ∈ U)
    {B L step cap em ev : ℝ} (hL₀ : 0 ≤ L) (hstep₀ : 0 ≤ step)
    (hB : ∀ i k w, w ∈ U → |divisionCycleGradient w batch i k| ≤ B)
    (hL : ∀ i k w v, w ∈ U → v ∈ U →
      |divisionCycleGradient w batch i k - divisionCycleGradient v batch i k| ≤ L * dist w v)
    (hstep : ∀ r < p, dist (s (anchor + n * p + r)).weights (s (anchor + n * p + r + 1)).weights ≤ step)
    (hcap : ∀ r < p, (98 / 100 : ℝ) ^ (2001 + (anchor + n * p + r)) ≤ cap) (hcap' : cap < 1)
    (hm : L * step ≤ em / 10) (hv : 2 * B * (L * step) ≤ ev / 50)
    (hstart : DivisionCycleBuffersClose (s (anchor + n * p)) p batch (anchor + n * p) em ev) :
    let total := ∑ r ∈ range p, coeff r
    let scale := L * ((p : ℝ) * step)
    DivisionCycleBuffersClose (s (anchor + n * p + p)) p batch (anchor + n * p + p) em ev ∧
      ∀ i, |((∑ r ∈ range p, coeff r * divisionNativeDirection (s (anchor + n * p + r)) (anchor + n * p + r) i) / total) -
        ((∑ r ∈ range p, coeff r * divisionFrozenCycleDirection (s (anchor + n * p)).weights p batch i (anchor + r)) / total)| ≤
        divisionCycleDirectionError B cap (em + scale) (ev + 2 * B * scale) := by
  exact divisionCycle_finite_block_tracking_from_of_modulus hpath hp hperiod anchor n coeff hc
    hbatch hU (fun d => L * d) (IsDivisionCycleModulus.linear hL₀) hstep₀ hB hL hstep hcap hcap'
    hm hv hstart

/-- Finite block tracking at the original phase origin. -/
theorem divisionCycle_finite_block_tracking {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (n : ℕ) (coeff : ℕ → ℝ) (hc : ∀ r, 0 < coeff r)
    (hbatch : ∀ r < p, (divisionContinuationSample (s (n * p + r)) (n * p + r)).2 = batch (n * p + r))
    {U : Set (Weights 8 16 4)} (hU : ∀ r ≤ p, (s (n * p + r)).weights ∈ U)
    {B L step cap em ev : ℝ} (hL₀ : 0 ≤ L) (hstep₀ : 0 ≤ step)
    (hB : ∀ i k w, w ∈ U → |divisionCycleGradient w batch i k| ≤ B)
    (hL : ∀ i k w v, w ∈ U → v ∈ U →
      |divisionCycleGradient w batch i k - divisionCycleGradient v batch i k| ≤ L * dist w v)
    (hstep : ∀ r < p, dist (s (n * p + r)).weights (s (n * p + r + 1)).weights ≤ step)
    (hcap : ∀ r < p, (98 / 100 : ℝ) ^ (2001 + (n * p + r)) ≤ cap) (hcap' : cap < 1)
    (hm : L * step ≤ em / 10) (hv : 2 * B * (L * step) ≤ ev / 50)
    (hstart : DivisionCycleBuffersClose (s (n * p)) p batch (n * p) em ev) :
    let total := ∑ r ∈ range p, coeff r
    let scale := L * ((p : ℝ) * step)
    DivisionCycleBuffersClose (s (n * p + p)) p batch (n * p + p) em ev ∧
      ∀ i, |((∑ r ∈ range p, coeff r * divisionNativeDirection (s (n * p + r)) (n * p + r) i) / total) -
        ((∑ r ∈ range p, coeff r * divisionFrozenCycleDirection (s (n * p)).weights p batch i r) / total)| ≤
        divisionCycleDirectionError B cap (em + scale) (ev + 2 * B * scale) := by

  simpa only [Nat.zero_add] using divisionCycle_finite_block_tracking_from hpath hp hperiod 0
    n coeff hc (by simpa only [Nat.zero_add] using hbatch) (by simpa only [Nat.zero_add] using hU)
    hL₀ hstep₀ hB hL (by simpa only [Nat.zero_add] using hstep) (by simpa only [Nat.zero_add] using hcap)
    hcap' hm hv (by simpa only [Nat.zero_add] using hstart)

example (r : ℕ) (hr : r ≤ 5) : dist (r : ℝ) 0 ≤ r := by
  have h := dist_add_le_of_cycle_steps (fun k : ℕ => (k : ℝ)) 0 5 1 (fun k _ => by
    simp only [Nat.zero_add, Nat.cast_add, Nat.cast_one, Real.dist_eq, sub_add_eq_sub_sub, sub_self]
    norm_num) r hr
  simpa only [Nat.zero_add, Nat.cast_zero, mul_one] using h

end Transformer.Rotate90.CapriMicro
