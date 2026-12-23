module

public import Mathlib.Analysis.Real.Cardinality
public import Transformer.TwoBases.SelfFound.DynamicsTraining

/-!
# From almost every start gradient descent finds one character

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for one unit trained on the plain labels without weight decay.

* `ae_roleSquare_ne`: two functions drawn at random have different sizes. The sets on which the
  ratio of the two squared sizes has a given value are disjoint, so all but countably many of them
  have measure zero, and scaling the first function carries one of them to any other.
* `almost_every_start_finds_character`: for almost every start, gradient descent with the rate
  `1 / (n + 1)` ends in a unit that carries one character, for every large `n`. Neither a ball nor a
  gap is left. How large `n` must be depends on the start.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Filter MeasureTheory
open scoped Topology
open Transformer.Landscape.SaddleAvoidance

section Sizes

variable {index : Type*} [Fintype index]

/-- The first function of a unit scaled by a factor, the other two kept. -/
noncomputable def scaleFirst (factor : ℝ) (factor_pos : 0 < factor) :
    RoleWeights index ≃ₗ[ℝ] RoleWeights index where
  toFun weights := WithLp.toLp 2 fun place =>
    ((if place.1 = 0 then factor else 1 : ℝ) : ℂ) * weights place
  invFun weights := WithLp.toLp 2 fun place =>
    ((if place.1 = 0 then factor⁻¹ else 1 : ℝ) : ℂ) * weights place
  map_add' first second := by
    ext place
    simp [mul_add]
  map_smul' scale weights := by
    ext place
    simp
    ring
  left_inv weights := by
    ext place
    by_cases h : place.1 = 0 <;> simp [h, factor_pos.ne']
  right_inv weights := by
    ext place
    by_cases h : place.1 = 0 <;> simp [h, factor_pos.ne']

/-- Scaling the first function scales its squared size and leaves the second alone. -/
lemma roleSquare_scaleFirst (factor : ℝ) (factor_pos : 0 < factor) (weights : RoleWeights index) :
    roleSquare (scaleFirst factor factor_pos weights) 0 = factor ^ 2 * roleSquare weights 0 ∧
      roleSquare (scaleFirst factor factor_pos weights) 1 = roleSquare weights 1 := by
  constructor
  · simp only [roleSquare, Finset.mul_sum]
    refine Finset.sum_congr rfl fun place _ => ?_
    show ‖((if (0 : Fin 3) = 0 then factor else 1 : ℝ) : ℂ) * weights (0, place)‖ ^ 2 = _
    rw [ite_eq_left rfl, norm_mul, Complex.norm_real, Real.norm_eq_abs, mul_pow, sq_abs]
  · simp only [roleSquare]
    refine Finset.sum_congr rfl fun place _ => ?_
    show ‖((if (1 : Fin 3) = 0 then factor else 1 : ℝ) : ℂ) * weights (1, place)‖ ^ 2 = _
    simp

/-- **Two functions drawn at random have different sizes.** -/
theorem ae_roleSquare_ne [Nonempty index] :
    ∀ᵐ weights : RoleWeights index, roleSquare weights 0 ≠ roleSquare weights 1 := by
  classical
  set ratio : RoleWeights index → ℝ := fun weights =>
    roleSquare weights 1 / roleSquare weights 0 with hratio
  have hmeasurable : Measurable ratio :=
    (continuous_roleSquare 1).measurable.div (continuous_roleSquare 0).measurable
  have hcountable := Measure.countable_meas_level_set_pos (μ := volume) hmeasurable
  obtain ⟨factor, hfactor, hnull⟩ : ∃ factor : ℝ, 0 < factor ∧
      volume {weights : RoleWeights index | ratio weights = factor} = 0 := by
    by_contra h
    push Not at h
    have hinterval : (Set.Ioo (0 : ℝ) 1).Countable := hcountable.mono fun factor hfactor =>
      pos_iff_ne_zero.2 (h factor hfactor.1)
    rw [Cardinal.Real.Ioo_countable_iff] at hinterval
    norm_num at hinterval
  obtain ⟨place⟩ := ‹Nonempty index›
  have hempty : volume {weights : RoleWeights index | weights (0, place) = 0} = 0 := by
    set line : RoleWeights index →ₗ[ℝ] ℂ :=
      (PiLp.proj 2 (fun _ => ℂ) (0, place) : RoleWeights index →L[ℝ] ℂ).toLinearMap with hline
    have hproper : LinearMap.ker line ≠ ⊤ := fun htop => by
      have h : EuclideanSpace.single (0, place) (1 : ℂ) ∈ LinearMap.ker line :=
        htop ▸ Submodule.mem_top
      simp [hline] at h
    exact Measure.addHaar_submodule volume (LinearMap.ker line) hproper
  have hone : volume {weights : RoleWeights index | ratio weights = 1} = 0 := by
    have hroot : 0 < √factor⁻¹ := Real.sqrt_pos.2 (inv_pos.2 hfactor)
    have hpreserving := Measure.LinearMap.quasiMeasurePreserving volume
      (scaleFirst (index := index) √factor⁻¹ hroot).toLinearMap
      (LinearEquiv.isUnit_det' _).ne_zero
    refine measure_mono_null (fun weights hweights => ?_) (hpreserving.preimage_null hnull)
    show ratio (scaleFirst √factor⁻¹ hroot weights) = factor
    have hratio1 : roleSquare weights 1 / roleSquare weights 0 = 1 := hweights
    obtain ⟨h0, h1⟩ := roleSquare_scaleFirst √factor⁻¹ hroot weights
    rw [hratio]
    show _ / _ = _
    rw [h0, h1, Real.sq_sqrt (inv_pos.2 hfactor).le, div_mul_eq_div_div_swap, hratio1]
    simp
  rw [ae_iff]
  refine measure_mono_null (fun weights hweights => ?_) (measure_union_null hempty hone)
  have hequal : roleSquare weights 0 = roleSquare weights 1 := not_not.1 hweights
  by_cases hzero : roleSquare weights 0 = 0
  · exact Or.inl ((roleSquare_eq_zero_iff weights 0).1 hzero place)
  · refine Or.inr ?_
    show _ / _ = _
    rw [← hequal, div_self hzero]

example := ae_roleSquare_ne (index := ZMod 97)

end Sizes

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]

/-- **From almost every start gradient descent on the plain labels finds one character**, for every
small rate of the form `1 / (n + 1)`. The weights are drawn from any law with a density; nothing in
the loss or in the start names a character. -/
theorem almost_every_start_finds_character (turn : G ≃+ G) {law : Measure (RoleWeights G)}
    (density : law ≪ volume) :
    ∀ᵐ start ∂law, ∀ᶠ count : ℕ in atTop, ∃ character limit scale,
      CarriesCharacter turn 0 limit character 1 scale ∧
        Tendsto (fun step => (gradientStep (unitLoss turn 0) (1 / ((count : ℝ) + 1)))^[step] start)
          atTop (𝓝 limit) := by
  choose largest hlargest hfinds using fun size : ℕ => training_finds_character turn (size : ℝ)
    (gap := 1 / ((size : ℝ) + 1)) (by positivity) density
  have hall : ∀ᵐ start ∂law, ∀ size count : ℕ, 1 / ((count : ℝ) + 1) < largest size →
      ‖start‖ ≤ size → 1 / ((size : ℝ) + 1) ≤ |roleSquare start 0 - roleSquare start 1| →
      ∃ character limit scale, CarriesCharacter turn 0 limit character 1 scale ∧
        Tendsto (fun step => (gradientStep (unitLoss turn 0) (1 / ((count : ℝ) + 1)))^[step] start)
          atTop (𝓝 limit) := by
    refine ae_all_iff.2 fun size => ae_all_iff.2 fun count => ?_
    by_cases hsmall : 1 / ((count : ℝ) + 1) < largest size
    · filter_upwards [hfinds size _ (by positivity) hsmall] with start hstart _ using hstart
    · exact Eventually.of_forall fun start h => absurd h hsmall
  filter_upwards [hall, density.ae_le (ae_roleSquare_ne (index := G))] with start hstart hdifferent
  have hgap : 0 < |roleSquare start 0 - roleSquare start 1| := abs_pos.2 (sub_ne_zero.2 hdifferent)
  obtain ⟨first, hfirst⟩ := exists_nat_ge ‖start‖
  obtain ⟨second, hsecond⟩ := exists_nat_one_div_lt hgap
  have hsize : 1 / (((max first second : ℕ) : ℝ) + 1) ≤
      |roleSquare start 0 - roleSquare start 1| := by
    refine le_trans (one_div_le_one_div_of_le (by positivity) ?_) hsecond.le
    exact_mod_cast Nat.succ_le_succ (le_max_right first second)
  filter_upwards [(tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)).eventually
    (gt_mem_nhds (hlargest (max first second)))] with count hcount
  exact hstart (max first second) count hcount
    (hfirst.trans (by exact_mod_cast le_max_left first second)) hsize

example := almost_every_start_finds_character (AddEquiv.refl (ZMod 97)) (law := volume)
  Measure.AbsolutelyContinuous.rfl

end Transformer.TwoBases.SelfFound
