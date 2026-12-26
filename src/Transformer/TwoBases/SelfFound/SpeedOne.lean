module

public import Transformer.TwoBases.SelfFound.DescentOne
public import Transformer.TwoBases.SelfFound.SpeedUnit

/-!
# One unit finds one character at every rate that fits its start

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
fast, for the steps `dataDescend` of `DescentData`.

`one_unit_of_rate`: let the features be orthogonal and of one size, and let the residual have the
form that it has in a layer. For every number, almost every start that the rate `1 / (number + 1)`
fits (`FitsRate`) ends with a single character. The exceptions are a null set for each number, and
there are countably many numbers, so almost every start does well at every rate that fits it.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology MeasureTheory Matrix
open scoped ComplexConjugate
open Transformer.Landscape.SaddleAvoidance

private lemma norm_mix_le {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V] {first second : V}
    {one two reach : ℝ} (one_nonneg : 0 ≤ one) (two_nonneg : 0 ≤ two) (sum : one + two = 1)
    (first_le : ‖first‖ ≤ reach) (second_le : ‖second‖ ≤ reach) :
    ‖one • first + two • second‖ ≤ reach := by
  refine (norm_add_le _ _).trans ?_
  rw [norm_smul, norm_smul, Real.norm_of_nonneg one_nonneg, Real.norm_of_nonneg two_nonneg]
  calc one * ‖first‖ + two * ‖second‖ ≤ one * reach + two * reach :=
        add_le_add (mul_le_mul_of_nonneg_left first_le one_nonneg)
          (mul_le_mul_of_nonneg_left second_le two_nonneg)
    _ = reach := by rw [← add_mul, sum, one_mul]

/-- Units whose three functions are at most `reach` in size form a convex set. -/
lemma convex_within {A B C : Type*} [Fintype A] [Fintype B] [Fintype C] (reach : ℝ) :
    Convex ℝ {weights : UnitWeights A B C | Within reach (vectorsOf (unitOf weights))} := by
  intro first first_mem second second_mem one two one_nonneg two_nonneg sum
  have own : vectorsOf (unitOf (one • first + two • second)) =
      one • vectorsOf (unitOf first) + two • vectorsOf (unitOf second) := by
    rw [map_add, map_smul, map_smul]
    rfl
  rw [Set.mem_ofPred_eq, own]
  exact ⟨norm_mix_le one_nonneg two_nonneg sum first_mem.first second_mem.first,
    norm_mix_le one_nonneg two_nonneg sum first_mem.second second_mem.second,
    norm_mix_le one_nonneg two_nonneg sum first_mem.third second_mem.third⟩

/-- The bound on the second derivative after a change of scale. -/
lemma bend_scaled {scale gain root reach : ℝ} (scale_pos : 0 < scale) (cube : scale ^ 3 = gain)
    (root_nonneg : 0 ≤ root) (reach_nonneg : 0 ≤ reach) :
    bend 1 (gain * root) (scale * reach) = scale * bend (√gain) (gain * root) reach ∧
      bend 1 (gain * root) (21 / 20 * (scale * reach)) ≤
        194481 / 160000 * (scale * bend (√gain) (gain * root) reach) := by
  have gain_nonneg : 0 ≤ gain := cube ▸ pow_nonneg scale_pos.le 3
  have one : 0 ≤ gain * root * (scale * reach) :=
    mul_nonneg (mul_nonneg gain_nonneg root_nonneg) (mul_nonneg scale_pos.le reach_nonneg)
  have four : scale ^ 4 = scale * gain := by rw [← cube]; ring
  simp only [bend, Real.sq_sqrt gain_nonneg]
  constructor
  · rw [mul_pow, four]
    ring
  · rw [mul_pow, mul_pow, four]
    nlinarith

variable {A B D I : Type*} [Fintype A] [Fintype B] [Fintype D] [DecidableEq A] [Fintype I]
  [DecidableEq I] {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {features : D → A → ℂ}
  {mass featureMass margin : ℝ}

/-- **One unit finds one character at every rate that fits its start.** -/
theorem one_unit_of_rate (parts : IsParts part) (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass) (nonzero : part ≠ 0)
    (margin_pos : 0 < margin) (mass_le : mass ≤ margin ^ 3) (number : ℕ) :
    ∀ᵐ start : ProductUnit A B A, FitsRate featureMass margin number start →
      ∃ i unit, SingleWave wave part i unit ∧ Tendsto
        (fun step => (dataDescend (1 / ((number : ℝ) + 1)) features
          (formData features wave part))^[step] start) atTop (𝓝 unit) := by
  obtain ⟨scale, scale_pos, cube⟩ := exists_scale orthogonal.mass_pos
  have gain_pos := orthogonal.mass_pos
  set table := (featureMass : ℂ) • formTable wave part with table_eq
  have table_ne : table ≠ 0 := fun zero => nonzero (by
    funext i
    have h := partOf_form waves featureMass i (part := part)
    rw [← table_eq, zero] at h
    have total_ne : ((featureMass * mass : ℝ) : ℂ) ≠ 0 :=
      Complex.ofReal_ne_zero.mpr (mul_pos orthogonal.mass_pos waves.mass_pos).ne'
    refine (smul_eq_zero.mp (h.symm.trans ?_)).resolve_left total_ne
    ext a c
    simp [partOf])
  have number_pos : 0 < (number : ℝ) + 1 := by positivity
  set rate := 1 / ((number : ℝ) + 1) / scale with rate_eq
  have rate_pos : 0 < rate := by positivity
  have small : rate * (99 / 100 * (((number : ℝ) + 1) * scale)) < 1 := by
    rw [rate_eq]
    field_simp
    norm_num
  have haar : (volume : Measure (ProductUnit A B A)).IsAddHaarMeasure := by
    have pair_haar : (volume : Measure ((B → ℂ) × (A → ℂ))).IsAddHaarMeasure :=
      Measure.prod.instIsAddHaarMeasure _ _
    exact Measure.prod.instIsAddHaarMeasure _ _
  have borel : BorelSpace (ProductUnit A B A) :=
    have pair_borel : BorelSpace ((B → ℂ) × (A → ℂ)) := Prod.borelSpace
    Prod.borelSpace
  filter_upwards [ae_of_continuousLinearEquiv (((LinearEquiv.smulOfNeZero ℝ (ProductUnit A B A)
    scale scale_pos.ne').toContinuousLinearEquiv).trans unitOf.symm)
      (ae_keeps_functions_of_curve table_ne rate_pos small)] with start found fits
  have same_start : (((LinearEquiv.smulOfNeZero ℝ (ProductUnit A B A) scale
      scale_pos.ne').toContinuousLinearEquiv).trans unitOf.symm) start =
        unitOf.symm (scale • start) := rfl
  rw [same_start] at found
  set run := fun step => (dataDescend (1 / ((number : ℝ) + 1)) features
    (formData features wave part))^[step] start with run_eq
  have weights_eq (step : ℕ) :
      unitOf (tableRun table rate (unitOf.symm (scale • start)) step) = scale • run step := by
    rw [tableRun, iterate_descend, ContinuousLinearEquiv.apply_symm_apply, run_eq]
    simp only
    rw [iterate_dataDescend_eq orthogonal scale_pos.ne' cube, smul_inv_smul₀ scale_pos.ne',
      seen_formData orthogonal]
  obtain ⟨curved, inside, gap, gap_pos, apart⟩ := fits.run parts waves orthogonal margin_pos mass_le
  set reach := reachOf (totalSize start) margin
  have reach_pos : 0 < reach := reachOf_pos (totalSize_nonneg start) margin_pos
  have strong := tableStrength_form (gain := featureMass) parts waves gain_pos
  have strength_nonneg : 0 ≤ featureMass * √mass := mul_nonneg gain_pos.le (Real.sqrt_nonneg _)
  obtain ⟨same, larger⟩ := bend_scaled scale_pos cube (Real.sqrt_nonneg mass) reach_pos.le
  have scaled (step : ℕ) : Within (scale * reach)
      (vectorsOf (unitOf (tableRun table rate (unitOf.symm (scale • start)) step))) := by
    rw [weights_eq, vectorsOf_smul]
    exact (inside step).smul scale_pos.le le_rfl
  have bend_le :
      bend (√featureMass) (featureMass * √mass) reach ≤ 13 / 16 * ((number : ℝ) + 1) := by
    rwa [one_div_mul_eq_div, div_le_iff₀ number_pos] at curved
  have curve_le : bend 1 (featureMass * √mass) (21 / 20 * (scale * reach)) ≤
      99 / 100 * (((number : ℝ) + 1) * scale) := by
    have := mul_le_mul_of_nonneg_left bend_le scale_pos.le
    have : 0 < scale * ((number : ℝ) + 1) := by positivity
    linarith
  have step_small : rate * bend 1 (featureMass * √mass) (scale * reach) ≤ 1 := by
    rw [same, ← mul_assoc, rate_eq, div_mul_cancel₀ _ scale_pos.ne']
    linarith
  obtain ⟨limit, tends, critical, saddle, first_ne, second_ne, last_ne⟩ := found
    (fun step point member => (norm_fderiv_gradient_le strength_nonneg strong (by positivity)
      ((convex_within _).segment_subset (scaled step) (scaled (step + 1)) member)).trans curve_le)
    (fun step => by
      have h := tableLoss_step_le strength_nonneg strong (scaled step) rate_pos step_small
      have next : tableRun table rate (unitOf.symm (scale • start)) (step + 1) =
          gradientStep (tableLoss table) rate (tableRun table rate (unitOf.symm (scale • start))
            step) := Function.iterate_succ_apply' _ _ _
      rw [next]
      exact h)
    ⟨√(3 * (scale * reach) ^ 2), fun step => Real.le_sqrt_of_sq_le (by
      have all := (within_iff_lengths (by positivity)).mp (scaled step)
      rw [norm_sq_eq_roleSize, Fin.sum_univ_three, ← lengths_vectorsOf]
      linarith [all 0, all 1, all 2])⟩
    ⟨scale ^ 2 * gap, by positivity, fun step role other differ => by
      have own (role : Fin 3) : roleSize (scale • run step) role =
          scale ^ 2 * roleSize (run step) role := by
        fin_cases role <;> exact size_sq_time_smul _ _
      rw [weights_eq, own, own, ← mul_sub, abs_mul, abs_of_nonneg (sq_nonneg scale)]
      exact mul_le_mul_of_nonneg_left (apart step role other differ) (sq_nonneg scale)⟩
  obtain ⟨i, single⟩ := singleWave_of_critical parts waves critical saddle first_ne second_ne
    last_ne
  refine ⟨i, scale⁻¹ • unitOf limit, single.smul (inv_ne_zero scale_pos.ne'), ?_⟩
  have back := ((unitOf.continuous.tendsto limit).comp tends).const_smul scale⁻¹
  refine back.congr fun step => ?_
  have h := weights_eq step
  simp only [Function.comp_apply]
  exact (congrArg (scale⁻¹ • ·) h).trans (inv_smul_smul₀ scale_pos.ne' _)

/-- Eight data share one channel, and their label is `1`. -/
example := one_unit_of_rate isParts_diagonal (isOrthogonal_diagonal (J := Fin 1))
  (features := fun (_ : Fin 8) _ => 1) isOrthogonal_shared diagonalPart_ne_zero one_pos
  (by norm_num) 1000

end Transformer.TwoBases.SelfFound
