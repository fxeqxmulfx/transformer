module

public import Transformer.TwoBases.SelfFound.DescentBalance
public import Transformer.TwoBases.SelfFound.SpeedCurve

/-!
# A rate that is small enough for one unit

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
fast, for the steps `dataDescend` of `DescentData`.

`FitsRate` is a condition on the rate `1 / (number + 1)` and a start, in the squared sizes of the
three functions alone: against the square of their sum, and against the cube of their sum over the
least difference of two of them. `one_unit_of_rate` is `one_unit_of_descent` with this rate: for
every number, almost every start that it fits ends with a single character. `one_unit_of_descent`
has the same for every large number, but does not say how large. The condition is enough and not
shown to be needed. A rate that is far larger fails when none of the three functions is small
(`run_diverges` of `SpeedLarge`). Between the two nothing is said.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology MeasureTheory Matrix
open scoped ComplexConjugate RealInnerProductSpace
open Transformer.Landscape.SaddleAvoidance

/-- The sum of the squared sizes of the three functions of a unit. -/
noncomputable def totalSize {A B C : Type*} [Fintype A] [Fintype B] [Fintype C]
    (unit : ProductUnit A B C) : ℝ := ∑ role, roleSize unit role

lemma totalSize_nonneg {A B C : Type*} [Fintype A] [Fintype B] [Fintype C]
    (unit : ProductUnit A B C) : 0 ≤ totalSize unit :=
  sum_nonneg fun role _ => roleSize_nonneg _ role

/-- **The rate `1 / (number + 1)` fits a start**: it is small enough, by a condition that is not
shown to be needed. `gain` is how many data share a channel, `1` in the first layer of
`a / b + c` and `96` in the second, and `margin` is `5` in both.
-/
structure FitsRate {A B C : Type*} [Fintype A] [Fintype B] [Fintype C] (gain margin : ℝ)
    (number : ℕ) (start : ProductUnit A B C) : Prop where
  /-- The rate is small against the squared sizes. -/
  small : 64 * gain * (totalSize start + margin) ^ 2 ≤ number + 1
  /-- It is small against the differences of the squared sizes. -/
  apart : ∀ role other, role ≠ other → gain * (totalSize start + margin) ^ 3 <
    (number + 1) * |roleSize start role - roleSize start other|

variable {A B D I : Type*} [Fintype A] [Fintype B] [Fintype D] [DecidableEq A] [Fintype I]
  [DecidableEq I] {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {features : D → A → ℂ}
  {mass featureMass margin : ℝ}

/-- The exact features and labels have the bounds that `SpeedRun` asks for. -/
lemma isBounded_exact (parts : IsParts part) (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass) :
    IsBounded (formOf features) (tensorOf (formData features wave part)) (√featureMass)
      (√featureMass) (featureMass * √mass) := by
  have h := isBounded_near parts waves orthogonal (other := features) (gap := 0) (error := 0)
    (by rw [sub_self]; simp [featureSize]) (Real.sqrt_pos.mpr orthogonal.mass_pos)
    (residual := formData features wave part) (by rw [sub_self]; exact norm_le_zero_iff.mpr rfl)
  have own : (√featureMass * √mass + 0) * (√featureMass + 0) = featureMass * √mass := by
    rw [add_zero, add_zero, mul_right_comm, Real.mul_self_sqrt orthogonal.mass_pos.le]
  rwa [own, sub_zero, add_zero] at h

omit [DecidableEq A] in
/-- The table that a layer sees has the strength of its characters. -/
lemma tableStrength_form (parts : IsParts part) (waves : IsOrthogonal wave mass) {gain : ℝ}
    (gain_pos : 0 < gain) :
    TableStrength ((gain : ℂ) • formTable wave part) (gain * √mass) := fun unit => by
  have one := correlation_form (wave := wave) parts gain unit
  have two := correlation_form (wave := wave) parts 1 unit
  rw [Complex.ofReal_one, one_smul, one_mul] at two
  rw [one, ← two, abs_mul, abs_of_pos gain_pos, mul_assoc]
  exact mul_le_mul_of_nonneg_left (abs_correlation_form_le parts waves unit) gain_pos.le

/-- Finitely many positive numbers have a positive lower bound. -/
lemma exists_pos_le {J : Type*} [Finite J] {value : J → ℝ} (positive : ∀ j, 0 < value j) :
    ∃ least > 0, ∀ j, least ≤ value j := by
  obtain empty | nonempty := isEmpty_or_nonempty J
  · exact ⟨1, one_pos, fun j => empty.elim j⟩
  · obtain ⟨j, least⟩ := Finite.exists_min value
    exact ⟨value j, positive j, least⟩

/-- **A run from a start that the rate fits**, on the data of a layer: it stays within reach, the
rate leaves room for the second derivative, and the squared sizes stay apart. -/
lemma FitsRate.run {number : ℕ} {start : ProductUnit A B A}
    (fits : FitsRate featureMass margin number start) (parts : IsParts part)
    (waves : IsOrthogonal wave mass)
    (orthogonal : IsOrthogonal (fun i d => features d i) featureMass) (margin_pos : 0 < margin)
    (mass_le : mass ≤ margin ^ 3) :
    let run := fun step =>
      (dataDescend (1 / ((number : ℝ) + 1)) features (formData features wave part))^[step] start
    1 / ((number : ℝ) + 1) * bend (√featureMass) (featureMass * √mass)
        (reachOf (totalSize start) margin) ≤ 13 / 16 ∧
      (∀ step, Within (reachOf (totalSize start) margin) (vectorsOf (run step))) ∧
      ∃ gap > 0, ∀ step role other, role ≠ other →
        gap ≤ |roleSize (run step) role - roleSize (run step) other| := by
  intro run
  have gain_pos := orthogonal.mass_pos
  have bounded := isBounded_exact parts waves orthogonal
  have number_pos : 0 < (number : ℝ) + 1 := by positivity
  have rate_pos : 0 < 1 / ((number : ℝ) + 1) := by positivity
  have small :
      64 * featureMass * (totalSize start + margin) ^ 2 * (1 / ((number : ℝ) + 1)) ≤ 1 := by
    rw [mul_one_div]
    exact div_le_one_of_le₀ fits.small number_pos.le
  have root_sq : √mass ^ 2 ≤ margin ^ 3 := by rwa [Real.sq_sqrt waves.mass_pos.le]
  have gain_sq := Real.sq_sqrt gain_pos.le
  have volume_sq : 27 * volumeOf (vectorsOf start) ^ 2 ≤ totalSize start ^ 3 := by
    rw [volumeOf_sq, lengths_vectorsOf, totalSize, Fin.sum_univ_three]
    exact mul_mul_le_cube (roleSize_nonneg _ _) (roleSize_nonneg _ _) (roleSize_nonneg _ _)
  have stays := dataDescend_stays bounded margin_pos gain_pos (Real.sqrt_nonneg mass) root_sq
    (by linarith) (by linarith) (by nlinarith [mul_nonneg gain_pos.le (Real.sqrt_nonneg mass)])
    (le_refl (∑ role, roleSize start role)) rate_pos small
  refine ⟨(room_fits (totalSize_nonneg start) margin_pos gain_pos (Real.sqrt_nonneg mass)
    (volumeOf_nonneg (vectorsOf start)) volume_sq root_sq rate_pos small bounded.low_pos
    bounded.strength_nonneg (by linarith) (Real.sqrt_nonneg _) (by linarith)
    (by nlinarith [mul_nonneg gain_pos.le (Real.sqrt_nonneg mass)])).1,
    fun step => (stays step).1, ?_⟩
  obtain ⟨gap, gap_pos, least⟩ := exists_pos_le
    (value := fun pair : {pair : Fin 3 × Fin 3 // pair.1 ≠ pair.2} =>
      |roleSize start pair.1.1 - roleSize start pair.1.2| -
        1 / ((number : ℝ) + 1) * (featureMass * (totalSize start + margin) ^ 3))
    fun pair => by
      rw [sub_pos, one_div, inv_mul_lt_iff₀ number_pos]
      exact fits.apart _ _ pair.2
  refine ⟨gap, gap_pos, fun step role other differ => ?_⟩
  have start_apart : gap ≤ |roleSize start role - roleSize start other| -
      1 / ((number : ℝ) + 1) * (featureMass * (totalSize start + margin) ^ 3) :=
    least ⟨(role, other), differ⟩
  have moved : |roleSize (run step) role - roleSize (run step) other -
      (roleSize start role - roleSize start other)| ≤ 2 * (1 / ((number : ℝ) + 1)) *
        (dataError features (formData features wave part) start -
          dataError features (formData features wave part) (run step)) :=
    (stays step).2.2 role other
  have fall := bounded.fall_le (vectorsOf start) (vectorsOf (run step))
  have total :
      (√featureMass * volumeOf (vectorsOf start) + featureMass * √mass / √featureMass) ^ 2 ≤
        featureMass * (totalSize start + margin) ^ 3 := by
    have quotient : featureMass * √mass / √featureMass = √featureMass * √mass := by
      rw [mul_div_right_comm, Real.div_sqrt]
    rw [quotient, ← mul_add, mul_pow, gain_sq]
    exact mul_le_mul_of_nonneg_left (volume_add_root_sq_le (totalSize_nonneg start) margin_pos
      volume_sq root_sq) gain_pos.le
  rw [tripleError_vectorsOf, tripleError_vectorsOf] at fall
  have drift := mul_le_mul_of_nonneg_left (fall.trans total) rate_pos.le
  have triangle := abs_sub_abs_le_abs_sub (roleSize start role - roleSize start other)
    (roleSize (run step) role - roleSize (run step) other)
  rw [abs_sub_comm (_ - _)] at triangle
  linarith

end Transformer.TwoBases.SelfFound
