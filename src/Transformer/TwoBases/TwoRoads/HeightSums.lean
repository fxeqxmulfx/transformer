module

public import Mathlib.Analysis.SpecialFunctions.ImproperIntegrals
public import Transformer.TwoBases.TwoRoads.CappedSums

/-!
# The heights of a table against the units that write it, for powers below one

Source: `experiments/capri_milli_convergence/tracks/roads.md`: what each road costs. The weight
decay of a unit of three parts goes with the power `2 / 3` of its product.

* `integral_min_mul_rpow`: a power below one is a mean of caps.
* `sum_rpow_le_of_caps`: so if some numbers add up to no more than others under every cap, so do
  their powers.
* `sum_height_rpow_le`: hence the powers of the heights of a table, its singular values, add up to
  no more than the powers of the products of the sizes of the units that write it. This is known for
  singular values as the inequality of Rotfel'd; here it is proved from `sum_min_le`.
-/

@[expose] public section

namespace Transformer.TwoBases.TwoRoads

open Finset InnerProductSpace MeasureTheory Set

/-- A power below one as a mean of caps, and that the mean exists. -/
lemma integral_min_mul_rpow {power number : ℝ} (power_pos : 0 < power) (power_lt : power < 1)
    (number_nonneg : 0 ≤ number) :
    IntegrableOn (fun cap => min number cap * cap ^ (power - 2)) (Ioi 0) ∧
      ∫ cap in Ioi 0, min number cap * cap ^ (power - 2) =
        number ^ power / (power * (1 - power)) := by
  rcases number_nonneg.eq_or_lt with zero | positive
  · have nothing : EqOn (fun cap : ℝ => min number cap * cap ^ (power - 2)) (fun _ => 0)
        (Ioi 0) := fun cap member => by
      simp only [← zero, min_eq_left (mem_Ioi.1 member).le, zero_mul]
    refine ⟨integrableOn_zero.congr_fun nothing.symm measurableSet_Ioi, ?_⟩
    rw [setIntegral_congr_fun measurableSet_Ioi nothing, integral_zero, ← zero,
      Real.zero_rpow power_pos.ne', zero_div]
  have low : EqOn (fun cap : ℝ => min number cap * cap ^ (power - 2)) (fun cap => cap ^ (power - 1))
      (Ioc 0 number) := fun cap member => by
    simp only [min_eq_right member.2]
    rw [show power - 1 = 1 + (power - 2) by ring, Real.rpow_add member.1, Real.rpow_one]
  have high : EqOn (fun cap : ℝ => min number cap * cap ^ (power - 2))
      (fun cap => number * cap ^ (power - 2)) (Ioi number) := fun cap member => by
    simp only [min_eq_left (mem_Ioi.1 member).le]
  have first : IntegrableOn (fun cap : ℝ => cap ^ (power - 1)) (Ioc 0 number) :=
    (intervalIntegrable_iff_integrableOn_Ioc_of_le positive.le).1
      (intervalIntegral.intervalIntegrable_rpow' (by linarith))
  have second : IntegrableOn (fun cap : ℝ => number * cap ^ (power - 2)) (Ioi number) :=
    (integrableOn_Ioi_rpow_of_lt (by linarith) positive).const_mul number
  have first' := first.congr_fun low.symm measurableSet_Ioc
  have second' := second.congr_fun high.symm measurableSet_Ioi
  have whole : Ioi (0 : ℝ) = Ioc 0 number ∪ Ioi number := (Ioc_union_Ioi_eq_Ioi positive.le).symm
  refine ⟨whole ▸ first'.union second', ?_⟩
  rw [whole, setIntegral_union (Ioc_disjoint_Ioi le_rfl) measurableSet_Ioi first' second',
    setIntegral_congr_fun measurableSet_Ioc low, setIntegral_congr_fun measurableSet_Ioi high,
    ← intervalIntegral.integral_of_le positive.le, integral_rpow (.inl (by linarith)),
    integral_const_mul, integral_Ioi_rpow_of_lt (by linarith) positive]
  have shift : number ^ power = number * number ^ (power - 2 + 1) := by
    rw [show power = 1 + (power - 2 + 1) by ring, Real.rpow_add positive, Real.rpow_one]
    ring_nf
  rw [sub_add_cancel, Real.zero_rpow power_pos.ne', sub_zero, mul_div_assoc', mul_neg, ← shift]
  have less : 1 - power ≠ 0 := by linarith
  have less' : power - 2 + 1 ≠ 0 := by linarith
  field_simp
  ring

/-- The same for a sum of powers. -/
lemma integral_sum_min_mul_rpow {index : Type*} [Fintype index] {numbers : index → ℝ}
    {power : ℝ} (power_pos : 0 < power) (power_lt : power < 1)
    (nonneg : ∀ which, 0 ≤ numbers which) :
    IntegrableOn (fun cap => (∑ which, min (numbers which) cap) * cap ^ (power - 2)) (Ioi 0) ∧
      ∫ cap in Ioi 0, (∑ which, min (numbers which) cap) * cap ^ (power - 2) =
        (∑ which, numbers which ^ power) / (power * (1 - power)) := by
  have single (which : index) := integral_min_mul_rpow power_pos power_lt (nonneg which)
  simp only [sum_mul, sum_div]
  refine ⟨integrable_finsetSum _ fun which _ => (single which).1, ?_⟩
  rw [integral_finsetSum _ fun which _ => (single which).1]
  exact sum_congr rfl fun which _ => (single which).2

/-- **Numbers that add up to no more under every cap** add up to no more in every power below
one. -/
theorem sum_rpow_le_of_caps {index other : Type*} [Fintype index] [Fintype other]
    {first : index → ℝ} {second : other → ℝ} (first_nonneg : ∀ which, 0 ≤ first which)
    (second_nonneg : ∀ which, 0 ≤ second which)
    (caps : ∀ cap, 0 ≤ cap → ∑ which, min (first which) cap ≤ ∑ which, min (second which) cap)
    {power : ℝ} (power_pos : 0 < power) (power_lt : power < 1) :
    ∑ which, first which ^ power ≤ ∑ which, second which ^ power := by
  have factor : 0 < power * (1 - power) := mul_pos power_pos (sub_pos.2 power_lt)
  obtain ⟨one, one_eq⟩ := integral_sum_min_mul_rpow power_pos power_lt first_nonneg
  obtain ⟨two, two_eq⟩ := integral_sum_min_mul_rpow power_pos power_lt second_nonneg
  have order := setIntegral_mono_on one two measurableSet_Ioi fun cap member =>
    mul_le_mul_of_nonneg_right (caps cap (mem_Ioi.1 member).le)
      (Real.rpow_nonneg (mem_Ioi.1 member).le _)
  rw [one_eq, two_eq] at order
  exact (div_le_div_iff_of_pos_right factor).1 order

variable {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℂ E] [NormedAddCommGroup F]
  [InnerProductSpace ℂ F] {index unit : Type*} [Fintype index] [Fintype unit]

/-- **The powers of the heights of a table add up to no more than those of the products of the units
that write it**, for every power below one. The units take each `source which` to `height which`
times `target which`, for two orthonormal families. -/
theorem sum_height_rpow_le {target : index → E} {source : index → F}
    (target_family : Orthonormal ℂ target) (source_family : Orthonormal ℂ source)
    {written : unit → E} {read : unit → F} {height : index → ℝ}
    (height_nonneg : ∀ which, 0 ≤ height which)
    (acts : ∀ which, ∑ here, ⟪read here, source which⟫_ℂ • written here =
      (height which : ℂ) • target which) {power : ℝ} (power_pos : 0 < power)
    (power_lt : power < 1) :
    ∑ which, height which ^ power ≤ ∑ here, (‖written here‖ * ‖read here‖) ^ power :=
  sum_rpow_le_of_caps height_nonneg (fun _ => mul_nonneg (norm_nonneg _) (norm_nonneg _))
    (fun _ nonneg => sum_min_le target_family source_family height_nonneg acts nonneg) power_pos
      power_lt

/-- Two units that write three times the identity on two dimensions: the root of three twice, on
either side. -/
example : ∑ _ : Fin 2, (3 : ℝ) ^ (1 / 2 : ℝ) ≤ ∑ here : Fin 2,
    (‖((3 : ℝ) : ℂ) • EuclideanSpace.basisFun (Fin 2) ℂ here‖ *
      ‖EuclideanSpace.basisFun (Fin 2) ℂ here‖) ^ (1 / 2 : ℝ) := by
  have orthonormal := (EuclideanSpace.basisFun (Fin 2) ℂ).orthonormal
  refine sum_height_rpow_le orthonormal orthonormal (height := fun _ => 3) (fun _ => by norm_num)
    (fun which => ?_) (by norm_num) (by norm_num)
  rw [sum_eq_single which (fun here _ other => by rw [orthonormal.2 other, zero_smul])
    fun absent => (absent (Finset.mem_univ _)).elim, inner_self_eq_norm_sq_to_K,
    orthonormal.1 which]
  simp

end Transformer.TwoBases.TwoRoads
