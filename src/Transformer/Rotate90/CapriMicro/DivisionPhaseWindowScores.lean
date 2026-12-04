module

public import Transformer.Rotate90.CapriMicro.DivisionPhaseFeasibility

/-!
# Finite histories for linearized division scores

Source: `review/flat_spectrum.md`, *Testing feasibility of a phase
mixture*. A finite window gives lower and upper bounds on each score
slope. Every strict feasible mixture is certified by all sufficiently
long windows at the same frozen weights.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Filter Matrix Grokking.AdamW
open scoped Topology

noncomputable local instance : DecidableEq (Coordinate 8 16 4) := Classical.decEq _

/-- A lower slope estimate obtained by subtracting the coordinatewise
history error weighted by the score's coordinate sensitivities. -/
noncomputable def divisionPhaseWindowSlopeLower {I : Type*} (w : Weights 8 16 4)
    {p : ℕ} (batch : ℕ → List (Fin 9312)) (derivative : I → Weights 8 16 4 →L[ℝ] ℝ)
    (B : ℝ) (length : ℕ) : Matrix I (Fin p) ℝ :=
  fun i j => derivative i (divisionFrozenPhaseWindowVelocity w p batch j length) -
    divisionCycleWindowDirectionError B length * ∑ k, |derivative i (Pi.single k 1)|

/-- The finite-history lower bound underestimates the slope by at most
twice the weighted history error. -/
theorem divisionPhaseWindowSlopeLower_bounds {I : Type*} (w : Weights 8 16 4)
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)} (hperiod : Function.Periodic batch p)
    (derivative : I → Weights 8 16 4 →L[ℝ] ℝ) {B : ℝ}
    (hB : ∀ k t, |divisionBatchGradient CapriMini.epsilon w (batch t) k| ≤ B)
    (length : ℕ) (i : I) (j : Fin p) :
    let score := derivative i (divisionFrozenPhaseVelocity w p batch j)
    let lower := divisionPhaseWindowSlopeLower w batch derivative B length i j
    lower ≤ score ∧ score ≤
      lower + 2 * divisionCycleWindowDirectionError B length * ∑ k, |derivative i (Pi.single k 1)| := by
  let E := divisionCycleWindowDirectionError B length
  let v := divisionFrozenPhaseVelocity w p batch j
  let v₀ := divisionFrozenPhaseWindowVelocity w p batch j length
  let D := derivative i
  have herror : |D v - D v₀| ≤ E * ∑ k, |D (Pi.single k 1)| := by
    rw [← map_sub, continuousLinearMap_apply_as_sum, mul_sum]
    refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun k _ => ?_)
    rw [abs_mul]
    exact mul_le_mul_of_nonneg_right
      (abs_divisionFrozenPhaseVelocity_sub_window w hp hperiod k (hB k) j length) (abs_nonneg _)
  obtain ⟨hl, hu⟩ := abs_le.mp herror
  change D v₀ - E * (∑ k, |D (Pi.single k 1)|) ≤ D v ∧
    D v ≤ D v₀ - E * (∑ k, |D (Pi.single k 1)|) + 2 * E * (∑ k, |D (Pi.single k 1)|)
  constructor <;> linarith only [hl, hu]

/-- The error of the truncated AdamW history tends to zero for any
fixed gradient bound and with the native positive optimizer epsilon. -/
theorem tendsto_divisionCycleWindowDirectionError (B : ℝ) :
    Tendsto (divisionCycleWindowDirectionError B) atTop (𝓝 0) := by
  have h₁ : Tendsto (fun n : ℕ => (9 / 10 : ℝ) ^ n) atTop (𝓝 0) :=
    tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num) (by norm_num)
  have h₂ : Tendsto (fun n : ℕ => (98 / 100 : ℝ) ^ n) atTop (𝓝 0) :=
    tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num) (by norm_num)
  change Tendsto (fun n : ℕ =>
    B * ((9 / 10 : ℝ) ^ n + (17 / 10) * Real.sqrt ((98 / 100 : ℝ) ^ n)) / (1 / 100000000))
    atTop (𝓝 0)
  simpa only [Real.sqrt_zero, mul_zero, add_zero, zero_div] using
    ((h₁.add (h₂.sqrt.const_mul (17 / 10))).const_mul B).div_const (1 / 100000000)

/-- Strict phase feasibility is equivalent to passing the conservative
lower-slope test for all sufficiently long finite histories. -/
theorem divisionPhaseMixture_dual_iff_eventually_window_lower {I : Type*} [Fintype I]
    (w : Weights 8 16 4) {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)}
    (hperiod : Function.Periodic batch p)
    (derivative : I → Weights 8 16 4 →L[ℝ] ℝ) {B : ℝ}
    (hB : ∀ k t, |divisionBatchGradient CapriMini.epsilon w (batch t) k| ≤ B) :
    (∀ dual : I → ℝ, (∀ i, 0 ≤ dual i) → 0 < ∑ i, dual i →
      ∃ j : Fin p, 0 < ∑ i, dual i * derivative i (divisionFrozenPhaseVelocity w p batch j)) ↔
    ∀ᶠ n in atTop, ∀ dual : I → ℝ, (∀ i, 0 ≤ dual i) → 0 < ∑ i, dual i →
      ∃ j : Fin p, 0 < ∑ i, dual i * divisionPhaseWindowSlopeLower w batch derivative B n i j := by
  let A : Matrix I (Fin p) ℝ := fun i j => derivative i (divisionFrozenPhaseVelocity w p batch j)
  let lower := divisionPhaseWindowSlopeLower w (p := p) batch derivative B
  change (∀ dual : I → ℝ, (∀ i, 0 ≤ dual i) → 0 < ∑ i, dual i →
      ∃ j, 0 < ∑ i, dual i * A i j) ↔
    ∀ᶠ n in atTop, ∀ dual : I → ℝ, (∀ i, 0 ≤ dual i) → 0 < ∑ i, dual i →
      ∃ j, 0 < ∑ i, dual i * lower n i j
  constructor
  · intro h
    obtain ⟨a, ha, hpos⟩ := (exists_positive_phase_mixture_iff A).mpr h
    have hs : ∀ᶠ n in atTop, ∀ i, 0 < ∑ j, a j * lower n i j := by
      apply eventually_all.mpr
      intro i
      let cost n := 2 * divisionCycleWindowDirectionError B n * ∑ k, |derivative i (Pi.single k 1)|
      let total := ∑ j, a j * A i j
      have ht : Tendsto (fun n => total - cost n * ∑ j, a j) atTop (𝓝 total) := by
        simpa only [cost, mul_zero, zero_mul, sub_zero] using
          (((tendsto_divisionCycleWindowDirectionError B).const_mul 2).mul_const
            (∑ k, |derivative i (Pi.single k 1)|)).mul_const (∑ j, a j)
            |>.const_sub total
      filter_upwards [ht.eventually_const_lt (hpos i)] with n hn
      apply hn.trans_le
      calc
        total - cost n * ∑ j, a j = ∑ j, a j * (A i j - cost n) := by
          simp only [total, mul_sub, sum_sub_distrib, ← sum_mul]
          ring
        _ ≤ ∑ j, a j * lower n i j := by
          apply sum_le_sum
          intro j _
          have hj := (divisionPhaseWindowSlopeLower_bounds w hp hperiod derivative hB n i j).2
          exact mul_le_mul_of_nonneg_left (sub_le_iff_le_add.mpr hj) (ha j)
    exact hs.mono fun n hn => (exists_positive_phase_mixture_iff (lower n)).mp ⟨a, ha, hn⟩
  · intro h dual hnn hmass
    obtain ⟨n, hn⟩ := h.exists
    obtain ⟨j, hj⟩ := hn dual hnn hmass
    exact ⟨j, hj.trans_le (sum_le_sum fun i _ =>
      mul_le_mul_of_nonneg_left
        (divisionPhaseWindowSlopeLower_bounds w hp hperiod derivative hB n i j).1 (hnn i))⟩

example (w : Weights 8 16 4) (derivative : Unit → Weights 8 16 4 →L[ℝ] ℝ) :=
  divisionPhaseMixture_dual_iff_eventually_window_lower w (p := 1) zero_lt_one
    (batch := fun _ => []) (fun _ => rfl) derivative (B := 0)
    (fun _ _ => by simp [divisionBatchGradient])

end Transformer.Rotate90.CapriMicro
