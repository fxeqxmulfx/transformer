module

public import Transformer.CapriMilli.Wide.JointRateGood

/-!
# A much wider Capri-Milli at one learning rate: at least half of the groups of units are good

If each of many events happens with a probability of at most `p`, then more than half of them happen
with a probability of at most `2 p` (`measure_most_le`). This is Markov's inequality for the number
of the events; the events need not be independent.

`groupOf`: the units of a wide layer in groups of `few`, with less than `few` left over. So the
number of the good groups is at least a fixed part of the number of units
(`units_le_of_most_good`), except with a small probability.
-/

@[expose] public section

open MeasureTheory

namespace Transformer.CapriMilli.Wide

/-- **More than half of rare events seldom happen together.** -/
theorem measure_most_le {space group : Type*} [MeasurableSpace space] [Fintype group]
    [Nonempty group] {law : Measure space} {good : group → Set space}
    (measurable : ∀ each, MeasurableSet (good each)) {chance : ENNReal}
    (rare : ∀ each, law (good each)ᶜ ≤ chance) :
    law {point | ¬ ∃ chosen : Finset group, Fintype.card group ≤ 2 * chosen.card ∧
      ∀ each ∈ chosen, point ∈ good each} ≤ 2 * chance := by
  classical
  have count_ne : (Fintype.card group : ENNReal) ≠ 0 := by
    exact_mod_cast Fintype.card_ne_zero
  have markov := mul_meas_ge_le_lintegral (μ := law) (f := fun point =>
    2 * ∑ each, (good each)ᶜ.indicator (fun _ => (1 : ENNReal)) point)
    ((Finset.measurable_sum _ fun each _ =>
      measurable_const.indicator (measurable each).compl).const_mul 2) (Fintype.card group)
  have total : ∫⁻ point, 2 * ∑ each, (good each)ᶜ.indicator (fun _ => (1 : ENNReal)) point ∂law ≤
      Fintype.card group * (2 * chance) := by
    rw [lintegral_const_mul _ (Finset.measurable_sum _ fun each _ =>
      measurable_const.indicator (measurable each).compl), lintegral_finsetSum _ fun each _ =>
        measurable_const.indicator (measurable each).compl]
    have each_le (each : group) :
        ∫⁻ point, (good each)ᶜ.indicator (fun _ => (1 : ENNReal)) point ∂law ≤ chance := by
      rw [lintegral_indicator_const (measurable each).compl, one_mul]
      exact rare each
    refine (mul_le_mul_right (Finset.sum_le_sum fun each _ => each_le each) 2).trans_eq ?_
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    ring
  refine (measure_mono fun point few => ?_).trans
    ((ENNReal.mul_le_mul_iff_right count_ne (ENNReal.natCast_ne_top _)).1 (markov.trans total))
  have bad : ∑ each, (good each)ᶜ.indicator (fun _ => (1 : ENNReal)) point =
      (Finset.univ.filter fun each => point ∉ good each).card := by
    simp only [Set.indicator_apply, Set.mem_compl_iff, Finset.sum_boole]
  change (Fintype.card group : ENNReal) ≤ 2 * _
  rw [bad]
  by_contra seldom
  refine few ⟨Finset.univ.filter fun each => point ∈ good each, ?_, fun each member =>
    (Finset.mem_filter.1 member).2⟩
  have split := Finset.card_filter_add_card_filter_not (s := (Finset.univ : Finset group))
    fun each => point ∈ good each
  rw [Finset.card_univ] at split
  have : 2 * (Finset.univ.filter fun each => point ∉ good each).card < Fintype.card group := by
    exact_mod_cast not_le.1 seldom
  omega

/-- The units of a wide layer in groups of `few`. -/
def groupOf {few units : ℕ} (each : Fin (units / few)) (member : Fin few) : Fin units :=
  ⟨each * few + member, by
    have first := Nat.div_mul_le_self units few
    have second : (each + 1) * few ≤ units / few * few := Nat.mul_le_mul_right _ each.isLt
    have third := member.isLt
    rw [add_mul, one_mul] at second
    omega⟩

theorem groupOf_injective {few units : ℕ} :
    Function.Injective fun pair : Fin (units / few) × Fin few => groupOf pair.1 pair.2 := by
  rintro ⟨first, first_member⟩ ⟨second, second_member⟩ same
  have value : (first : ℕ) * few + first_member = second * few + second_member :=
    congrArg Fin.val same
  have positive : 0 < few := (Nat.zero_le _).trans_lt first_member.isLt
  have quotient := congrArg (· / few) value
  simp only [mul_comm _ few, Nat.mul_add_div positive, Nat.div_eq_of_lt first_member.isLt,
    Nat.div_eq_of_lt second_member.isLt, add_zero] at quotient
  have members : (first_member : ℕ) = second_member := by
    rw [quotient] at value
    omega
  exact Prod.ext (Fin.ext quotient) (Fin.ext members)

/-- With half of the groups good, the good groups have at least a quarter of the units. -/
theorem units_le_of_most_good {few units count : ℕ} (few_pos : 0 < few) (enough : few ≤ units)
    (most : units / few ≤ 2 * count) : units ≤ 4 * few * count := by
  have remainder := Nat.mod_lt units few_pos
  have split := Nat.div_add_mod units few
  have first : 1 ≤ units / few := (Nat.one_le_div_iff few_pos).2 enough
  nlinarith

/-! The witnesses: two events of the probability `0`, and `7` units in groups of `2`. -/

example := measure_most_le (law := (Measure.dirac 0 : Measure ℝ)) (group := Fin 2)
  (good := fun _ => Set.univ) (fun _ => MeasurableSet.univ) (chance := 0) (by simp)

example := units_le_of_most_good (few := 2) (units := 7) (count := 2) (by norm_num) (by norm_num)
  (by norm_num)

end Transformer.CapriMilli.Wide
