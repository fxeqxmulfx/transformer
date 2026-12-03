module

public import Transformer.Rotate90.CapriMicro.DivisionCycleFiniteTracking
public import Mathlib.Data.Set.Finite.Lattice

/-!
# Finite damping of the initial buffer mismatch

Source: `review/flat_spectrum.md`, *Warming the retained buffers before attraction*.
The two native buffers have finite errors at any reached state. Over a
finite interval their initial discrepancies are multiplied by the
corresponding powers of the AdamW coefficients.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Grokking.AdamW

/-- The finite parameter set gives a common initial bound for the two
raw discrepancies. No estimate on the entry moments is needed. -/
theorem divisionCycleBuffersClose_exists_bound (s : DivisionAdamWState) (p : ℕ)
    (batch : ℕ → List (Fin 9312)) (t : ℕ) :
    ∃ bound : ℝ, 0 ≤ bound ∧ DivisionCycleBuffersClose s p batch t bound bound := by
  let g (i : Coordinate 8 16 4) := divisionCycleGradient s.weights batch i
  let m (i : Coordinate 8 16 4) := |(s.optimizer i).moment - periodicMoment (9 / 10) p (g i) t|
  let v (i : Coordinate 8 16 4) := |(s.optimizer i).variance -
    periodicMoment (98 / 100) p (fun k => g i k ^ 2) t|
  let error (i : Coordinate 8 16 4) := m i + v i
  obtain ⟨upper, hupper⟩ := (Set.finite_range error).bddAbove
  refine ⟨max 0 upper, le_max_left _ _, ?_⟩
  intro i
  change m i ≤ max 0 upper ∧ v i ≤ max 0 upper
  have hb : error i ≤ max 0 upper := (hupper (Set.mem_range_self i)).trans (le_max_right _ _)
  exact ⟨(le_add_of_nonneg_right (show 0 ≤ v i from abs_nonneg _)).trans hb,
    (le_add_of_nonneg_left (show 0 ≤ m i from abs_nonneg _)).trans hb⟩

/-- If each step moves the raw references by at most the specified
fractions of their error budgets, the inherited mismatch decays
geometrically over that finite interval. -/
theorem divisionCycleBuffersClose_on_interval {seed : UInt32} {rate : ℕ → ℝ}
    {s : ℕ → DivisionAdamWState} (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (s t))
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (start length : ℕ)
    (hbatch : ∀ k < length, (divisionContinuationSample (s (start + k)) (start + k)).2 = batch (start + k))
    {initialMean initialVariance em ev : ℝ} (hem : 0 ≤ em) (hev : 0 ≤ ev)
    (hstart : DivisionCycleBuffersClose (s start) p batch start initialMean initialVariance)
    (hmean : ∀ k < length, ∀ i t, |divisionCycleGradient (s (start + k)).weights batch i t -
      divisionCycleGradient (s (start + k + 1)).weights batch i t| ≤ em / 10)
    (hvar : ∀ k < length, ∀ i t, |divisionCycleGradient (s (start + k)).weights batch i t ^ 2 -
      divisionCycleGradient (s (start + k + 1)).weights batch i t ^ 2| ≤ ev / 50) :
    ∀ k ≤ length, DivisionCycleBuffersClose (s (start + k)) p batch (start + k)
      ((9 / 10 : ℝ) ^ k * initialMean + em) ((98 / 100 : ℝ) ^ k * initialVariance + ev) := by
  intro k
  induction k with
  | zero =>
    intro _
    simpa only [Nat.add_zero, pow_zero, one_mul] using
      hstart.mono (le_add_of_nonneg_right hem) (le_add_of_nonneg_right hev)
  | succ k ih =>
    intro hk
    have hkl : k < length := by omega
    have he := divisionCycleBuffersClose_step hpath hp (hbatch k hkl) (ih hkl.le)
      (hmean k hkl) (hvar k hkl)
    rw [Nat.add_assoc] at he
    refine he.mono ?_ ?_
    · rw [pow_succ]
      ring_nf
      exact le_rfl
    · rw [pow_succ]
      ring_nf
      exact le_rfl

example (s : DivisionAdamWState) := divisionCycleBuffersClose_exists_bound s 1 (fun _ => []) 0

end Transformer.Rotate90.CapriMicro
