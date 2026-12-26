module

public import Transformer.TwoBases.SelfFound.DescentRest
public import Transformer.TwoBases.SelfFound.DescentUnit

/-!
# Gradient descent on the data finds one character in one unit

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
steps `dataDescend` of `DescentData` on half the squared error of one unit on the data.

* `one_unit_of_descent`: let the features be orthogonal and of one size, and let the residual have
  the form that it has in a layer. Then for almost every start and every rate `1 / (count + 1)` with
  a large `count` the run converges to a unit with a single character.
* `gatheredRules` writes the same runs as runs on the table that a unit sees (`gatheredRules_seen`).
  The theorems on whole layers in `TrainingStarts` and `TrainingRates` are about rules of this kind.
  They are used for orthogonal features only.

How large `count` must be depends on the start and on the table. `one_unit_of_rate` of `SpeedOne`
says how large is enough, in the sizes of the start alone. No single rate works for almost all
starts (`no_rates_for_almost_every_start` of `SpeedLargeNetwork`). No number of steps is given.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology MeasureTheory Matrix
open scoped ComplexConjugate

variable {A B C D I : Type*} [Fintype A] [Fintype B] [Fintype C] [Fintype D]

omit [Fintype B] in
/-- A real multiple of a unit with a single wave has the same single wave. -/
lemma SingleWave.smul [DecidableEq I] {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {i : I}
    {unit : ProductUnit A B A} (single : SingleWave wave part i unit) {scale : ℝ}
    (scale_ne : scale ≠ 0) : SingleWave wave part i (scale • unit) := by
  obtain ⟨rightScale, right_ne, right⟩ := single.right
  obtain ⟨outScale, out_ne, out⟩ := single.out
  have scale_ne' : (scale : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr scale_ne
  refine ⟨?_, smul_ne_zero scale_ne single.nonzero,
    ⟨scale * rightScale, mul_ne_zero scale_ne' right_ne, ?_⟩, ⟨outScale, out_ne, ?_⟩⟩
  · rw [Prod.smul_fst, mulVec_smul, single.within]
  · funext b
    simp [right, mul_assoc]
  · funext c
    simp only [Prod.smul_snd, Prod.smul_fst, out, Pi.smul_apply, Pi.star_apply, star_smul,
      star_trivial, smul_eq_mul, Complex.real_smul]
    ring

example := (singleWave_diagonal (0 : Fin 2)).smul (scale := 3) three_ne_zero

/-- Gradient descent on the data with the rates `1 / (count + 1)`, written as a rule on the table
that a unit sees: with `scale ^ 3` the mass of the features, a run of `descend` from `scale` times
the start, scaled back. -/
noncomputable def gatheredRules (scale : ℝ) (count : ℕ) : Rule A B C := fun table start round =>
  scale⁻¹ • (descend (1 / ((count : ℝ) + 1) / scale) table)^[round] (scale • start)

/-- **For orthogonal features this rule is gradient descent on the data.** -/
lemma gatheredRules_seen [DecidableEq A] {features : D → A → ℂ} {mass scale : ℝ}
    (orthogonal : IsOrthogonal (fun i d => features d i) mass) (scale_ne : scale ≠ 0)
    (cube : scale ^ 3 = mass) (count : ℕ) (residual : D → B → C → ℂ) (start : ProductUnit A B C) :
    gatheredRules scale count (seen features residual) start =
      fun round => (dataDescend (1 / ((count : ℝ) + 1)) features residual)^[round] start :=
  funext fun round =>
    (iterate_dataDescend_eq orthogonal scale_ne cube _ residual round start).symm

example := gatheredRules_seen (features := fun (_ : Fin 8) (_ : Fin 1) => 1) isOrthogonal_shared
  two_ne_zero (by norm_num) 1 (fun _ (_ _ : Fin 1) => 1) (1, 1, 1)

/-- The rules are measurable, as `ae_exists_rates` asks. -/
theorem measurable_gatheredRules (scale : ℝ) (count round : ℕ) :
    Measurable fun input : (A → B → C → ℂ) × ProductUnit A B C =>
      gatheredRules scale count input.1 input.2 round :=
  ((measurable_iterate (measurable_descend _) round).comp
    (measurable_fst.prodMk (measurable_snd.const_smul scale))).const_smul scale⁻¹

/-- A positive number has a positive cube root. -/
lemma exists_scale {mass : ℝ} (mass_pos : 0 < mass) : ∃ scale : ℝ, 0 < scale ∧ scale ^ 3 = mass :=
  ⟨mass ^ (3 : ℝ)⁻¹, Real.rpow_pos_of_pos mass_pos _, by
    rw [← Real.rpow_natCast, ← Real.rpow_mul mass_pos.le]
    norm_num⟩

variable [DecidableEq A] [Fintype I] [DecidableEq I] {wave : I → B → ℂ} {features : D → A → ℂ}
  {mass featureMass : ℝ}

/-- **Gradient descent on the squared error on the data finds one character in one unit**, on every
residual that a unit of a layer meets, for almost every start and every rate `1 / (count + 1)` with
a large `count`. -/
theorem one_unit_of_descent (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass) (part : I → Matrix A A ℂ)
    (parts : IsParts part) (nonzero : part ≠ 0) : ∀ᵐ start : ProductUnit A B A,
      ∀ᶠ count : ℕ in atTop, ∃ i unit, SingleWave wave part i unit ∧ Tendsto
        (fun round => (dataDescend (1 / ((count : ℝ) + 1)) features
          (formData features wave part))^[round] start) atTop (𝓝 unit) := by
  obtain ⟨scale, scale_pos, cube⟩ := exists_scale orthogonal.mass_pos
  have table_ne : (featureMass : ℂ) • formTable wave part ≠ 0 := fun zero => nonzero (by
    funext i
    have h := partOf_form waves featureMass i (part := part)
    rw [zero] at h
    have total_ne : ((featureMass * mass : ℝ) : ℂ) ≠ 0 :=
      Complex.ofReal_ne_zero.mpr (mul_pos orthogonal.mass_pos waves.mass_pos).ne'
    refine (smul_eq_zero.mp (h.symm.trans ?_)).resolve_left total_ne
    ext a c
    simp [partOf])
  have vanishes : Tendsto (fun count : ℕ => 1 / ((count : ℝ) + 1) / scale) atTop (𝓝 0) := by
    simpa using (tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)).div_const scale
  have haar : (volume : Measure (ProductUnit A B A)).IsAddHaarMeasure := by
    have pair_haar : (volume : Measure ((B → ℂ) × (A → ℂ))).IsAddHaarMeasure :=
      Measure.prod.instIsAddHaarMeasure _ _
    exact Measure.prod.instIsAddHaarMeasure _ _
  have borel : BorelSpace (ProductUnit A B A) :=
    have pair_borel : BorelSpace ((B → ℂ) × (A → ℂ)) := Prod.borelSpace
    Prod.borelSpace
  filter_upwards [ae_of_continuousLinearEquiv (LinearEquiv.smulOfNeZero ℝ (ProductUnit A B A) scale
    scale_pos.ne').toContinuousLinearEquiv (ae_descent_keeps_functions table_ne
      (fun count => by positivity) vanishes)] with start found
  filter_upwards [found] with count found
  obtain ⟨limit, tends, critical, saddle, first_ne, second_ne, last_ne⟩ := found
  obtain ⟨i, single⟩ := singleWave_of_critical parts waves critical saddle first_ne second_ne
    last_ne
  refine ⟨i, scale⁻¹ • unitOf limit, single.smul (inv_ne_zero scale_pos.ne'), ?_⟩
  rw [← gatheredRules_seen orthogonal scale_pos.ne' cube, seen_formData orthogonal]
  exact tends.const_smul scale⁻¹

/-- Eight data share one channel, and their label is `1`. -/
example := one_unit_of_descent (isOrthogonal_diagonal (J := Fin 1))
  (features := fun (_ : Fin 8) _ => 1) isOrthogonal_shared diagonalPart isParts_diagonal
  diagonalPart_ne_zero

end Transformer.TwoBases.SelfFound
