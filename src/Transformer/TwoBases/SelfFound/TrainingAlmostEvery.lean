module

public import Mathlib.MeasureTheory.Measure.Haar.Disintegration
public import Transformer.TwoBases.SelfFound.TrainingFactors

/-!
# Almost every start has one character ahead

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
rule `alternation` of `TrainingDefs` on a table of `TrainingForm`.

A tie between two characters at the start is an equation between two sizes, so it has measure zero
(`ae_standing_ne`), and so has a function that lacks a character. Hence almost every start of a
unit has one character that stands ahead of all others (`ae_ahead`).
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix MeasureTheory Filter
open scoped ComplexConjugate

variable {A B I : Type*} [Fintype A] [Fintype B] [Fintype I] [DecidableEq I]
  {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {mass : ℝ}

omit [Fintype B] [Fintype I] [DecidableEq I] in
/-- Almost every function has a component in every space that is not zero. -/
lemma ae_mulVec_ne_zero {matrix : Matrix A A ℂ} (nonzero : matrix ≠ 0) :
    ∀ᵐ function : A → ℂ, matrix *ᵥ function ≠ 0 := by
  classical
  have h := Measure.addHaar_submodule (volume : Measure (A → ℂ))
    (LinearMap.ker (matrix.mulVecLin.restrictScalars ℝ)) (fun top => nonzero ?_)
  · rw [ae_iff]
    convert h using 2
    ext function
    simp
  · ext a c
    have := LinearMap.mem_ker.mp (top ▸ Submodule.mem_top (x := (Pi.single c 1 : A → ℂ)))
    simpa using congrFun this a

/-- The amounts of two characters as a linear map. -/
noncomputable def twoAmounts (wave : I → B → ℂ) (i j : I) : (B → ℂ) →ₗ[ℝ] ℂ × ℂ where
  toFun right := (amount wave right i, amount wave right j)
  map_add' _ _ := by simp [amount, mul_add, sum_add_distrib]
  map_smul' _ _ := by simp [amount, smul_sum, mul_left_comm]

lemma twoAmounts_surjective (waves : IsOrthogonal wave mass) {i j : I} (h : i ≠ j) :
    Function.Surjective (twoAmounts wave i j) := by
  intro target
  have mass_ne : (mass : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr waves.mass_pos.ne'
  refine ⟨∑ l, (if l = i then target.1 / mass else if l = j then target.2 / mass else 0) • wave l,
    Prod.ext ?_ ?_⟩
  · change amount wave _ i = target.1
    rw [amount_sum_wave waves, ite_eq_left rfl, div_mul_cancel₀ _ mass_ne]
  · change amount wave _ j = target.2
    rw [amount_sum_wave waves, ite_eq_right h.symm, ite_eq_left rfl, div_mul_cancel₀ _ mass_ne]

/-- The set of pairs with a tie is a null set. -/
lemma ae_ne_of_scaled {first second : ℝ} (second_pos : 0 < second) {exponent : ℝ}
    (exponent_pos : 0 < exponent) :
    ∀ᵐ pair : ℂ × ℂ, first * ‖pair.1‖ ^ exponent ≠ second * ‖pair.2‖ ^ exponent := by
  have closed : IsClosed {pair : ℂ × ℂ |
      first * ‖pair.1‖ ^ exponent = second * ‖pair.2‖ ^ exponent} := by
    refine isClosed_eq ?_ ?_
    · exact continuous_const.mul (continuous_fst.norm.rpow_const fun _ => .inr exponent_pos.le)
    · exact continuous_const.mul (continuous_snd.norm.rpow_const fun _ => .inr exponent_pos.le)
  rw [ae_iff]
  simp only [ne_eq, not_not]
  rw [Measure.volume_eq_prod, Measure.measure_prod_null closed.measurableSet]
  refine Filter.Eventually.of_forall fun first_value => ?_
  by_cases empty : ∃ other : ℂ, first * ‖first_value‖ ^ exponent = second * ‖other‖ ^ exponent
  · obtain ⟨other, tie⟩ := empty
    refine measure_mono_null (fun value value_tie => ?_)
      (Measure.addHaar_sphere volume (0 : ℂ) ‖other‖)
    have same : ‖value‖ ^ exponent = ‖other‖ ^ exponent :=
      mul_left_cancel₀ second_pos.ne' (Eq.trans (Eq.symm value_tie) tie)
    rw [mem_sphere_zero_iff_norm]
    exact Real.rpow_left_injOn exponent_pos.ne' (norm_nonneg value) (norm_nonneg other) same
  · refine measure_mono_null (fun value value_tie => empty ⟨value, value_tie⟩) measure_empty

/-- **A tie between two characters has measure zero.** -/
lemma ae_standing_ne (waves : IsOrthogonal wave mass) {i j : I} (h : i ≠ j) {first second : ℝ}
    (second_pos : 0 < second) : ∀ᵐ right : B → ℂ,
      first * ‖amount wave right i‖ ^ Real.goldenRatio ≠
        second * ‖amount wave right j‖ ^ Real.goldenRatio := by
  have haar : (volume : Measure (ℂ × ℂ)).IsAddHaarMeasure := by
    rw [Measure.volume_eq_prod]
    infer_instance
  obtain ⟨scale, -, map⟩ := (twoAmounts wave i j).exists_map_addHaar_eq_smul_addHaar volume volume
    (twoAmounts_surjective waves h)
  have tie := ae_ne_of_scaled (first := first) second_pos Real.goldenRatio_pos
  refine ae_of_ae_map (f := twoAmounts wave i j)
    (LinearMap.continuous_of_finiteDimensional _).aemeasurable
    (p := fun pair => first * ‖pair.1‖ ^ Real.goldenRatio ≠ second * ‖pair.2‖ ^ Real.goldenRatio) ?_
  rw [map]
  exact Measure.ae_smul_measure tie scale

example := ae_standing_ne (isOrthogonal_diagonal (J := Fin 2)) zero_ne_one (first := 1) one_pos

omit [Fintype I] in
/-- Almost every function has an amount of every character. -/
lemma ae_amount_ne_zero (waves : IsOrthogonal wave mass) (i : I) :
    ∀ᵐ right : B → ℂ, amount wave right i ≠ 0 := by
  have h := Measure.addHaar_submodule (volume : Measure (B → ℂ))
    (LinearMap.ker ((LinearMap.fst ℝ ℂ ℂ).comp (twoAmounts wave i i))) (fun top => ?_)
  · rw [ae_iff]
    convert h using 2
    ext right
    simp [twoAmounts]
  · have own := LinearMap.mem_ker.mp (top ▸ Submodule.mem_top (x := (wave i : B → ℂ)))
    have value := waves.inner i i
    rw [ite_eq_left rfl] at value
    exact waves.mass_pos.ne' (Complex.ofReal_eq_zero.mp (value.symm.trans own))

/-- **Almost every start has one character ahead.** On a table with a part that is not zero, almost
every start of a unit has one character whose standing is above that of all others. -/
theorem ae_ahead (waves : IsOrthogonal wave mass) (nonzero : part ≠ 0) :
    ∀ᵐ left : A → ℂ, ∀ᵐ right : B → ℂ, ∀ out : A → ℂ, ∃ leader, part leader *ᵥ left ≠ 0 ∧
      amount wave right leader ≠ 0 ∧
      ∀ i ≠ leader, standing wave part (left, right, out) i <
        standing wave part (left, right, out) leader := by
  have components : ∀ᵐ left : A → ℂ, ∀ i, part i ≠ 0 → part i *ᵥ left ≠ 0 :=
    ae_all_iff.mpr fun i => by
      by_cases h : part i = 0
      · simp [h]
      · filter_upwards [ae_mulVec_ne_zero h] with left hleft _ using hleft
  filter_upwards [components] with left hleft
  have ties : ∀ᵐ right : B → ℂ, ∀ i j, i ≠ j → part j ≠ 0 →
      size (part i *ᵥ left) * ‖amount wave right i‖ ^ Real.goldenRatio ≠
        size (part j *ᵥ left) * ‖amount wave right j‖ ^ Real.goldenRatio :=
    ae_all_iff.mpr fun i => ae_all_iff.mpr fun j => by
      by_cases h : i ≠ j ∧ part j ≠ 0
      · filter_upwards [ae_standing_ne waves h.1 (size_pos (hleft j h.2))] with right hright _ _
          using hright
      · filter_upwards with right h1 h2 using absurd ⟨h1, h2⟩ h
  filter_upwards [ties, ae_all_iff.mpr (ae_amount_ne_zero waves)] with right hties hright out
  obtain ⟨some, hsome⟩ := Function.ne_iff.mp nonzero
  obtain ⟨leader, leader_mem, top⟩ := exists_max_image (univ.filter fun i => part i ≠ 0)
    (standing wave part (left, right, out)) ⟨some, by simpa using hsome⟩
  simp only [mem_filter, mem_univ, true_and] at leader_mem top
  refine ⟨leader, hleft leader leader_mem, hright leader, fun i hi => ?_⟩
  by_cases h : part i = 0
  · have : standing wave part (left, right, out) i = 0 := by simp [standing, h, size]
    rw [this]
    exact mul_pos (size_pos (hleft leader leader_mem))
      (Real.rpow_pos_of_pos (norm_pos_iff.mpr (hright leader)) _)
  · exact (top i h).lt_of_ne (hties i leader hi leader_mem)

example := ae_ahead (isOrthogonal_diagonal (J := Fin 2)) diagonalPart_ne_zero

end Transformer.TwoBases.SelfFound
