module

public import Transformer.Rotate90.CapriMicro.DivisionAdamWRatePerturbation
public import Transformer.Grokking.AdamW.DecayCoordinates
public import Mathlib.Analysis.PSeries

/-!
# Learning-rate conversion in scale coordinates for Capri Micro

Source: `review/flat_spectrum.md`, *AdamW in coordinates that absorb decay*.
Any positive schedule in the changing coordinates specifies legal native
rates below 100. The scale is determined by a running sum of the
prescribed effective rates.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Filter
open scoped Topology

/-- The multiplier taking the effective parameter to native weight units. -/
noncomputable def divisionDecayScale (initial : ℝ) (rate : ℕ → ℝ) (t : ℕ) : ℝ :=
  (initial⁻¹ + (∑ k ∈ range t, rate k) / 100)⁻¹

/-- The native rate corresponding to each step in the moving coordinates. -/
noncomputable def divisionNativeRate (initial : ℝ) (rate : ℕ → ℝ) (t : ℕ) : ℝ :=
  divisionDecayScale initial rate (t + 1) * rate t

/-- The moving scale can be rebased at any later update. -/
theorem divisionDecayScale_rebase (initial : ℝ) (rate : ℕ → ℝ) (anchor t : ℕ) :
    divisionDecayScale initial rate (anchor + t) =
      divisionDecayScale (divisionDecayScale initial rate anchor) (fun k => rate (anchor + k)) t := by
  unfold divisionDecayScale
  rw [inv_inv, sum_range_add, add_div, add_assoc]

/-- Rebasing the moving scale at a later update preserves the original
native rate when the effective schedule is shifted by the same amount. -/
theorem divisionNativeRate_rebase (initial : ℝ) (rate : ℕ → ℝ) (anchor t : ℕ) :
    divisionNativeRate initial rate (anchor + t) =
      divisionNativeRate (divisionDecayScale initial rate anchor) (fun k => rate (anchor + k)) t := by
  unfold divisionNativeRate
  rw [Nat.add_assoc, divisionDecayScale_rebase]

theorem divisionDecayScale_zero (initial : ℝ) (rate : ℕ → ℝ) :
    divisionDecayScale initial rate 0 = initial := by
  simp [divisionDecayScale]

theorem divisionDecayScale_pos {initial : ℝ} (hi : 0 < initial) {rate : ℕ → ℝ}
    (hr : ∀ t, 0 ≤ rate t) (t : ℕ) : 0 < divisionDecayScale initial rate t := by
  have hs : 0 ≤ ∑ k ∈ range t, rate k := sum_nonneg fun k _ => hr k
  unfold divisionDecayScale
  positivity

theorem divisionDecayScale_succ {initial : ℝ} (hi : 0 < initial) {rate : ℕ → ℝ}
    (hr : ∀ t, 0 ≤ rate t) (t : ℕ) :
    divisionDecayScale initial rate (t + 1) =
      divisionDecayScale initial rate t * (1 - divisionNativeRate initial rate t / 100) := by
  let a := initial⁻¹ + (∑ k ∈ range t, rate k) / 100
  have hs : 0 ≤ ∑ k ∈ range t, rate k := sum_nonneg fun k _ => hr k
  have ha : 0 < a := by dsimp only [a]; positivity
  let b := rate t / 100
  have ha' : 0 < a + b := add_pos_of_pos_of_nonneg ha (div_nonneg (hr t) (by norm_num))
  have he : initial⁻¹ + (∑ k ∈ range (t + 1), rate k) / 100 = a + rate t / 100 := by
    rw [sum_range_succ]
    dsimp only [a]
    ring
  simp only [divisionNativeRate, divisionDecayScale, he]
  change (a + b)⁻¹ = a⁻¹ * (1 - ((a + b)⁻¹ * rate t) / 100)
  rw [mul_div_assoc]
  change (a + b)⁻¹ = a⁻¹ * (1 - (a + b)⁻¹ * b)
  field_simp [ha.ne', ha'.ne']
  ring

/-- Positive effective rates always give positive native rates with a
strictly positive native decay factor at each step. -/
theorem divisionNativeRate_pos_lt {initial : ℝ} (hi : 0 < initial) {rate : ℕ → ℝ}
    (hrate : ∀ t, 0 < rate t) (t : ℕ) : 0 < divisionNativeRate initial rate t ∧
      divisionNativeRate initial rate t < 100 := by
  have hpos := divisionDecayScale_pos hi (fun t => (hrate t).le)
  have hscale := divisionDecayScale_succ hi (fun t => (hrate t).le) t
  have hd : 0 < 1 - divisionNativeRate initial rate t / 100 := by
    apply pos_of_mul_pos_right _ (hpos t).le
    rw [← hscale]
    exact hpos (t + 1)
  exact ⟨mul_pos (hpos (t + 1)) (hrate t), by linarith only [hd]⟩

/-- With nonnegative rates the decay scale is bounded by its anchor value. -/
theorem divisionDecayScale_le_initial {initial : ℝ} (hi : 0 < initial) {rate : ℕ → ℝ}
    (hr : ∀ t, 0 ≤ rate t) (t : ℕ) : divisionDecayScale initial rate t ≤ initial := by
  have hsum : 0 ≤ ∑ k ∈ range t, rate k := sum_nonneg fun k _ => hr k
  have hbase : 0 < initial⁻¹ := by positivity
  unfold divisionDecayScale
  calc
    _ ≤ (initial⁻¹)⁻¹ := (inv_le_inv₀ (by positivity) (by positivity)).2 (by linarith only [hsum])
    _ = initial := inv_inv _

/-- A downward effective scale keeps native rates vanishing whenever
the effective rates themselves tend to zero. -/
theorem divisionNativeRate_tendsto_zero {initial : ℝ} (hi : 0 < initial) {rate : ℕ → ℝ}
    (hr : ∀ t, 0 ≤ rate t) (ht : Tendsto rate atTop (𝓝 0)) :
    Tendsto (divisionNativeRate initial rate) atTop (𝓝 0) := by
  apply squeeze_zero (fun t => mul_nonneg (divisionDecayScale_pos hi hr (t + 1)).le (hr t))
    (fun t => mul_le_mul_of_nonneg_right (divisionDecayScale_le_initial hi hr (t + 1)) (hr t))
  simpa only [mul_zero] using ht.const_mul initial

example (t : ℕ) := divisionDecayScale_pos (initial := 1) zero_lt_one
  (rate := fun _ => 1) (fun _ => zero_le_one) t

example (t : ℕ) := divisionDecayScale_succ (initial := 1) zero_lt_one
  (rate := fun _ => 1) (fun _ => zero_le_one) t

example (t : ℕ) := divisionNativeRate_pos_lt (initial := 1) zero_lt_one
  (rate := fun _ => 1) (fun _ => zero_lt_one) t

example : Tendsto (divisionNativeRate 1 (fun _ => 0)) atTop (𝓝 0) :=
  divisionNativeRate_tendsto_zero zero_lt_one (fun _ => le_rfl) tendsto_const_nhds

/-- The weight scale tends to zero when the cumulative effective rate
grows without bound. -/
theorem divisionDecayScale_tendsto_zero_of_sum {initial : ℝ} {rate : ℕ → ℝ}
    (hSum : Tendsto (fun t => ∑ k ∈ range t, rate k) atTop atTop) :
    Tendsto (divisionDecayScale initial rate) atTop (𝓝 0) := by
  apply tendsto_inv_atTop_zero.comp
  apply tendsto_atTop_add_const_left atTop initial⁻¹
  simpa only [div_eq_mul_inv] using hSum.atTop_mul_const (by norm_num : 0 < (100 : ℝ)⁻¹)

theorem divisionEffectiveRate_const_sum_tendsto {step : ℝ} (hs : 0 < step) :
    Tendsto (fun t => ∑ _ ∈ range t, step) atTop atTop := by
  simpa only [sum_const, card_range, nsmul_eq_mul] using
    (tendsto_natCast_atTop_atTop (R := ℝ)).atTop_mul_const hs

/-- Even a fixed positive effective rate gives a vanishing native
schedule because of the decay accumulated in the moving scale. -/
theorem divisionNativeRate_const_tendsto_zero (initial : ℝ) {step : ℝ} (hs : 0 < step) :
    Tendsto (divisionNativeRate initial (fun _ => step)) atTop (𝓝 0) := by
  have h := divisionDecayScale_tendsto_zero_of_sum (initial := initial)
    (divisionEffectiveRate_const_sum_tendsto hs)
  have h' := h.comp (tendsto_add_atTop_nat 1)
  change Tendsto (fun t => divisionDecayScale initial (fun _ => step) (t + 1) * step) atTop (𝓝 0)
  simpa only [Function.comp_apply, zero_mul] using h'.mul_const step

example : Tendsto (divisionDecayScale 1 (fun _ => 1)) atTop (𝓝 0) :=
  divisionDecayScale_tendsto_zero_of_sum (divisionEffectiveRate_const_sum_tendsto zero_lt_one)

example : Tendsto (divisionNativeRate (Real.sqrt 2) (fun _ => 1)) atTop (𝓝 0) :=
  divisionNativeRate_const_tendsto_zero _ zero_lt_one

/-- In native boundary units, an effective rate of one fifth gives a
shifted harmonic schedule with first rate (100/501). -/
theorem divisionNativeRate_const_oneFifth (t : ℕ) :
    divisionNativeRate 1 (fun _ => 1 / 5) t = 100 / ((t : ℝ) + 501) := by
  simp only [divisionNativeRate, divisionDecayScale, sum_const, card_range, nsmul_eq_mul,
    Nat.cast_add, Nat.cast_one, inv_one]
  have h : 1 + ((t : ℝ) + 1) * (1 / 5) / 100 = ((t : ℝ) + 501) / 500 := by ring
  rw [h]
  have ht : ((t : ℝ) + 501) ≠ 0 := (by positivity : 0 < (t : ℝ) + 501).ne'
  field_simp
  ring

/-- The concrete continuation (100/(t+501)) has infinite total rate. -/
theorem divisionNativeRate_const_oneFifth_not_summable :
    ¬Summable (divisionNativeRate 1 (fun _ => 1 / 5)) := by
  intro hs
  apply Real.not_summable_natCast_inv
  apply (summable_nat_add_iff 501).mp
  refine (hs.mul_left (1 / 100 : ℝ)).congr fun t => ?_
  rw [divisionNativeRate_const_oneFifth, Nat.cast_add, Nat.cast_ofNat]
  ring

end Transformer.Rotate90.CapriMicro
