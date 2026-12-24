module

public import Transformer.CapriMilli.Wide.JointGap

/-!
# A much wider Capri-Milli at one learning rate: the gap grows with the units

* On a compact set of parameters on which the features are independent over the questions one gap
  serves all parameters (`exists_hasGap_of_isCompact`).
* If the units are split into groups and the units of `k` groups alone already have the gap `g`,
  then all units together have the gap `√k g` (`hasGap_of_groups`). So the square of the gap grows
  like the number of units, if the part of the good groups does not fall.

Both are chosen here. `JointRateGood.lean` takes groups of one unit for each question.
-/

@[expose] public section

namespace Transformer.CapriMilli.Wide

variable {question unit : Type*} [Fintype question] [Fintype unit]

/-- The length of a combination of the features, squared, is the sum over the units. -/
theorem norm_combination_sq (features : question → unit → ℝ) (coefficients : question → ℝ) :
    ‖∑ item, coefficients item • (WithLp.toLp 2 (features item) : EuclideanSpace ℝ unit)‖ ^ 2 =
      ∑ input, (∑ item, coefficients item * features item input) ^ 2 := by
  rw [EuclideanSpace.real_norm_sq_eq]
  refine Finset.sum_congr rfl fun input _ => ?_
  congr 1
  simp

/-- **One gap for a compact set of parameters.** -/
theorem exists_hasGap_of_isCompact {parameter : Type*} [TopologicalSpace parameter]
    {features : parameter → question → unit → ℝ}
    (continuous : ∀ item input, Continuous fun point => features point item input)
    {region : Set parameter} (compact : IsCompact region)
    (independent : ∀ point ∈ region, LinearIndependent ℝ (features point)) :
    ∃ gap > 0, ∀ point ∈ region, HasGap gap (features point) := by
  classical
  set length : parameter × EuclideanSpace ℝ question → ℝ := fun pair => ‖∑ item, pair.2 item •
    (WithLp.toLp 2 (features pair.1 item) : EuclideanSpace ℝ unit)‖ with length_eq
  have rows (item : question) : Continuous fun point =>
      (WithLp.toLp 2 (features point item) : EuclideanSpace ℝ unit) :=
    (PiLp.continuous_toLp 2 _).comp (continuous_pi fun input => continuous item input)
  have length_continuous : Continuous length := by
    refine (continuous_finsetSum _ fun item _ => ?_).norm
    exact ((PiLp.continuous_apply 2 (fun _ : question => ℝ) item).comp continuous_snd).smul
      ((rows item).comp continuous_fst)
  have closed := compact.prod (isCompact_sphere (0 : EuclideanSpace ℝ question) 1)
  rcases (region ×ˢ Metric.sphere (0 : EuclideanSpace ℝ question) 1).eq_empty_or_nonempty with
    empty | nonempty
  · refine ⟨1, one_pos, fun point member item coefficients unit_coefficient => ?_⟩
    refine absurd (Set.mk_mem_prod member (Metric.mem_sphere.2 ?_ :
      EuclideanSpace.single item (1 : ℝ) ∈ Metric.sphere (0 : EuclideanSpace ℝ question) 1))
        (Set.eq_empty_iff_forall_notMem.1 empty _)
    simp
  · obtain ⟨⟨point, direction⟩, member, least⟩ :=
      closed.exists_isMinOn nonempty length_continuous.continuousOn
    refine ⟨length (point, direction), ?_, fun other inside item coefficients one => ?_⟩
    · refine norm_pos_iff.2 fun zero => ?_
      have vanish : ∑ item, direction item • features point item = 0 := by
        have := congrArg WithLp.ofLp zero
        simpa only [WithLp.ofLp_sum, WithLp.ofLp_smul, WithLp.ofLp_zero] using this
      have none := Fintype.linearIndependent_iff.1 (independent point member.1) _ vanish
      have : direction = 0 := by
        ext item
        exact none item
      have size := mem_sphere_zero_iff_norm.1 member.2
      rw [this, norm_zero] at size
      exact zero_ne_one size
    · set whole : EuclideanSpace ℝ question := WithLp.toLp 2 coefficients with whole_eq
      have large : 1 ≤ ‖whole‖ := by
        have := PiLp.norm_apply_le whole item
        rwa [show whole item = 1 from one, norm_one] at this
      have positive : 0 < ‖whole‖ := one_pos.trans_le large
      have unit_mem : ‖whole‖⁻¹ • whole ∈ Metric.sphere (0 : EuclideanSpace ℝ question) 1 := by
        rw [mem_sphere_zero_iff_norm, norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ positive.ne']
      have bound := least (Set.mk_mem_prod inside unit_mem)
      have scaled : length (other, ‖whole‖⁻¹ • whole) = ‖whole‖⁻¹ * ‖∑ each, coefficients each •
          (WithLp.toLp 2 (features other each) : EuclideanSpace ℝ unit)‖ := by
        simp only [length_eq, PiLp.smul_apply, smul_eq_mul, mul_smul, ← Finset.smul_sum, norm_smul,
          norm_inv, norm_norm, whole_eq]
      change length (point, direction) ≤ length (other, ‖whole‖⁻¹ • whole) at bound
      rw [scaled] at bound
      exact bound.trans (mul_le_of_le_one_left (norm_nonneg _) (inv_le_one_of_one_le₀ large))

/-- **The gaps of groups of units add up.** -/
theorem hasGap_of_groups {group member : Type*} [Fintype member] {features : question → unit → ℝ}
    {place : group → member → unit}
    (different : Function.Injective fun pair : group × member => place pair.1 pair.2) {gap : ℝ}
    (gap_nonneg : 0 ≤ gap) (good : Finset group)
    (has : ∀ each ∈ good, HasGap gap fun item input => features item (place each input)) :
    HasGap (√(good.card * gap ^ 2)) features := by
  classical
  intro item coefficients one
  refine Real.sqrt_le_iff.2 ⟨norm_nonneg _, ?_⟩
  rw [norm_combination_sq]
  calc (good.card : ℝ) * gap ^ 2 = ∑ _each ∈ good, gap ^ 2 := by
        rw [Finset.sum_const, nsmul_eq_mul]
    _ ≤ ∑ each ∈ good, ∑ input,
          (∑ other, coefficients other * features other (place each input)) ^ 2 := by
        refine Finset.sum_le_sum fun each inside => ?_
        have part := pow_le_pow_left₀ gap_nonneg (has each inside item coefficients one) 2
        rwa [norm_combination_sq fun other input => features other (place each input)] at part
    _ = ∑ input ∈ (good ×ˢ Finset.univ).image fun pair : group × member => place pair.1 pair.2,
          (∑ other, coefficients other * features other input) ^ 2 := by
        rw [Finset.sum_image fun _ _ _ _ same => different same, Finset.sum_product]
    _ ≤ _ := Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun _ _ _ => sq_nonneg _

/-! The witnesses: the features of `hasGap_one` for every parameter, and one group of two units. -/

example := exists_hasGap_of_isCompact (parameter := ℝ)
  (features := fun _ (item unit : Fin 2) => if item = unit then (1 : ℝ) else 0)
  (fun _ _ => continuous_const) (isCompact_Icc (a := 0) (b := 1)) fun _ _ =>
    linearIndependent_iff_exists_hasGap.2 ⟨1, one_pos, hasGap_one⟩

example := hasGap_of_groups (group := Unit) (place := fun _ (input : Fin 2) => input)
 
  (fun _ _ same => Prod.ext rfl same) zero_le_one {()} fun _ _ => hasGap_one

end Transformer.CapriMilli.Wide
