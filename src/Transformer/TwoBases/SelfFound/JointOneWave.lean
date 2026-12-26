module

public import Transformer.TwoBases.SelfFound.JointAnswers

/-!
# Networks near one wave and a table of the denominators

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

* `IsOneWaveTable`: weights that are near one wave and a table of the denominators.
* `IsOneWaveTable.no_character`: then no unit of the first layer has a Dirichlet character.
* `IsOneWaveTable.character_share_le`: nor is it near one. Of the squares of its denominators each
  character has a share of about `1 / 96`, the same for all.
* `eventually_lines`: near a network `tableNetwork` the units keep their lines and the wave.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l] {living : Finset (ZMod 97)ˣ}
  {wave : AddChar (ZMod 97) ℂ} {place : living ↪ k} {unit : l}

/-- **Weights near one wave and a table of the denominators.** One unit of the second layer has, up
to a share `tolerance`, the wave in `c` and its conjugate in the answer. For every denominator in
`living` there is one unit of the first layer that answers to it, and to each other denominator by
less than the share `tolerance` of this, and that gives, up to such a share, the wave of `a / b`.
All other units of both layers have no weights at all. -/
def IsOneWaveTable (tolerance : ℝ) (living : Finset (ZMod 97)ˣ) (wave : AddChar (ZMod 97) ℂ)
    (weights : AllWeights k l) : Prop :=
  ∃ (place : living ↪ k) (unit : l),
    (∀ j ∉ Set.range place, ∀ index, weights (.inl (j, index)) = 0) ∧
    (∀ u ≠ unit, ∀ index, weights (.inr (u, index)) = 0) ∧
    (∀ b : living, denominators weights (place b) b ≠ 0 ∧ (∀ other ≠ (b : (ZMod 97)ˣ),
      ‖denominators weights (place b) other‖ <
        tolerance * ‖denominators weights (place b) b‖) ∧
      ∃ scale ≠ 0, ∀ a, ‖numerators weights (place b) a -
        scale * wave (a / ((b : (ZMod 97)ˣ) : ZMod 97))‖ < tolerance * ‖scale‖) ∧
    (∃ scale ≠ 0, ∀ c, ‖summands weights unit c - scale * wave c‖ < tolerance * ‖scale‖) ∧
    ∃ scale ≠ 0, ∀ q, ‖outs weights unit q - scale * conj (wave q)‖ < tolerance * ‖scale‖

omit [Fintype k] [Fintype l] in
/-- **No unit of the first layer has a Dirichlet character**, for the table or its conjugate: a
character has the same size at every denominator. This excludes exact multiples of a character only;
`IsOneWaveTable.character_share_le` says how far the units are from one. -/
theorem IsOneWaveTable.no_character {tolerance : ℝ} (small : tolerance ≤ 1)
    {weights : AllWeights k l} (near : IsOneWaveTable tolerance living wave weights) (j : k)
    (character : MulChar (ZMod 97) ℂ) {scale : ℂ} (scale_ne : scale ≠ 0) :
    ¬ ∀ b : (ZMod 97)ˣ, denominators weights j b = scale * character (b : ZMod 97) := by
  intro carries
  have size (b : (ZMod 97)ˣ) : ‖denominators weights j b‖ = ‖scale‖ := by
    rw [carries, norm_mul, DirichletCharacter.unit_norm_eq_one character b, mul_one]
  obtain ⟨place, -, idle, -, lines, -⟩ := near
  by_cases used : j ∈ Set.range place
  · obtain ⟨b, rfl⟩ := used
    have : Nontrivial (ZMod 97)ˣ :=
      Fintype.one_lt_card_iff_nontrivial.mp (by rw [ZMod.card_units]; norm_num)
    obtain ⟨other, differs⟩ := exists_ne (b : (ZMod 97)ˣ)
    have less := (lines b).2.1 other differs
    rw [size, size] at less
    nlinarith [norm_pos_iff.mpr scale_ne]
  · have zero : ‖denominators weights j 1‖ = 0 := by
      rw [denominators, idle j used, norm_zero]
    rw [size] at zero
    exact scale_ne (norm_eq_zero.mp zero)

omit [Fintype k] [Fintype l] in
/-- **No unit of the first layer is near a Dirichlet character.** By the inequality of Cauchy and
Schwarz the left side is at most `96` times the squares of the denominators of the unit, and it is
that much for a multiple of the character alone. Near a table it is about once the squares, for
every character. -/
theorem IsOneWaveTable.character_share_le {tolerance : ℝ} {weights : AllWeights k l}
    (near : IsOneWaveTable tolerance living wave weights) (j : k)
    (character : MulChar (ZMod 97) ℂ) :
    ‖∑ b : (ZMod 97)ˣ, denominators weights j b * conj (character (b : ZMod 97))‖ ^ 2 ≤
      (1 + 95 * tolerance) ^ 2 * size (denominators weights j) ^ 2 := by
  obtain ⟨place, -, idle, -, lines, -⟩ := near
  by_cases used : j ∈ Set.range place
  · obtain ⟨b, rfl⟩ := used
    rw [← mul_pow]
    refine pow_le_pow_left₀ (norm_nonneg _) ?_ 2
    set own := ‖denominators weights (place b) b‖ with hown
    have each (other : (ZMod 97)ˣ) : ‖denominators weights (place b) other‖ ≤
        tolerance * own + if other = b then own - tolerance * own else 0 := by
      split_ifs with same
      · rw [same, add_sub_cancel]
      · rw [add_zero]
        exact ((lines b).2.1 other same).le
    have own_le : own ≤ size (denominators weights (place b)) := norm_apply_le_size _ _
    have total : ‖∑ other : (ZMod 97)ˣ, denominators weights (place b) other *
        conj (character (other : ZMod 97))‖ ≤ (1 + 95 * tolerance) * own := by
      refine (norm_sum_le _ _).trans ?_
      simp only [norm_mul, RCLike.norm_conj, DirichletCharacter.unit_norm_eq_one, mul_one]
      refine (sum_le_sum fun other _ => each other).trans_eq ?_
      rw [sum_add_distrib, sum_const, card_univ, card_nonzero, sum_ite_eq',
        ite_eq_left (mem_univ _), nsmul_eq_mul]
      push_cast
      ring
    refine total.trans (mul_le_mul_of_nonneg_left own_le ?_)
    by_contra negative
    have := (norm_nonneg _).trans total
    have := norm_pos_iff.mpr (lines b).1
    nlinarith
  · have zero (b) : denominators weights j b = 0 := idle j used _
    simp [zero, size]

/-- Near a network `tableNetwork` the units of the table keep their denominators and the wave. -/
lemma eventually_lines (first second : Fin 3 → ℂ) (numerator_ne : first 0 ≠ 0)
    (denominator_ne : first 1 ≠ 0) (summand_ne : second 1 ≠ 0) (out_ne : second 2 ≠ 0)
    {tolerance : ℝ} (tolerance_pos : 0 < tolerance) :
    ∀ᶠ weights in 𝓝 (tableNetwork wave place unit first second),
      (∀ b : living, denominators weights (place b) b ≠ 0 ∧ (∀ other ≠ (b : (ZMod 97)ˣ),
      ‖denominators weights (place b) other‖ <
        tolerance * ‖denominators weights (place b) b‖) ∧
      ∃ scale ≠ 0, ∀ a, ‖numerators weights (place b) a -
        scale * wave (a / ((b : (ZMod 97)ˣ) : ZMod 97))‖ < tolerance * ‖scale‖) ∧
      (∃ scale ≠ 0, ∀ c, ‖summands weights unit c - scale * wave c‖ < tolerance * ‖scale‖) ∧
      ∃ scale ≠ 0, ∀ q, ‖outs weights unit q - scale * conj (wave q)‖ < tolerance * ‖scale‖ := by
  have weight (index) := (continuous_weight (k := k) (l := l) index).tendsto
    (tableNetwork wave place unit first second)
  have root_ne : ((√97 : ℝ) : ℂ)⁻¹ ≠ 0 := inv_ne_zero sqrt_ninety_seven_ne
  have summand_scale : second 1 * ((√97 : ℝ) : ℂ)⁻¹ ≠ 0 := mul_ne_zero summand_ne root_ne
  have numerator_scale : first 0 * ((√97 : ℝ) : ℂ)⁻¹ ≠ 0 := mul_ne_zero numerator_ne root_ne
  have out_scale : second 2 * ((√97 : ℝ) : ℂ)⁻¹ ≠ 0 := mul_ne_zero out_ne root_ne
  refine ((eventually_all.mpr fun b => ?_).and ((?_ : ∀ᶠ weights in _, _).and ?_))
  · refine ((weight _).eventually_ne ?_).and ((eventually_all.mpr fun other => ?_).and ?_)
    · have h := denominators_table wave place unit first second b b
      rw [denominators, ite_eq_left rfl] at h
      rwa [h]
    · by_cases same : other = (b : (ZMod 97)ˣ)
      · exact Eventually.of_forall fun _ differs => absurd same differs
      · refine ((weight _).norm.eventually_lt ((weight _).norm.const_mul tolerance) ?_).mono
          fun _ less _ => less
        have h := denominators_table wave place unit first second b
        simp only [denominators] at h
        rw [h, h, ite_eq_left rfl, ite_eq_right (Ne.symm same), norm_zero]
        exact mul_pos tolerance_pos (norm_pos_iff.mpr denominator_ne)
    · refine (eventually_all.mpr fun a => ?_).mono fun _ h => ⟨_, numerator_scale, h⟩
      have line : Continuous fun weights : AllWeights k l => numerators weights (place b) a :=
        continuous_weight (.inl (place b, .inl a))
      have distance := (line.fun_sub (continuous_const
        (y := first 0 * ((√97 : ℝ) : ℂ)⁻¹ * wave (a / ((b : (ZMod 97)ˣ) : ZMod 97))))).norm
      refine (distance.tendsto _).eventually_lt_const ?_
      rw [numerators_table, mul_assoc, sub_self, norm_zero]
      exact mul_pos tolerance_pos (norm_pos_iff.mpr numerator_scale)
  · refine (eventually_all.mpr fun c => ?_).mono fun _ h => ⟨_, summand_scale, h⟩
    have line : Continuous fun weights : AllWeights k l => summands weights unit c :=
      continuous_weight (.inr (unit, .inr (.inl c)))
    have distance := (line.fun_sub
      (continuous_const (y := second 1 * ((√97 : ℝ) : ℂ)⁻¹ * wave c))).norm
    refine (distance.tendsto _).eventually_lt_const ?_
    rw [summands_table, mul_assoc, sub_self, norm_zero]
    exact mul_pos tolerance_pos (norm_pos_iff.mpr summand_scale)
  · refine (eventually_all.mpr fun q => ?_).mono fun _ h => ⟨_, out_scale, h⟩
    have line : Continuous fun weights : AllWeights k l => outs weights unit q :=
      continuous_weight (.inr (unit, .inr (.inr q)))
    have distance := (line.fun_sub
      (continuous_const (y := second 2 * ((√97 : ℝ) : ℂ)⁻¹ * conj (wave q)))).norm
    refine (distance.tendsto _).eventually_lt_const ?_
    rw [outs_table, mul_assoc, sub_self, norm_zero]
    exact mul_pos tolerance_pos (norm_pos_iff.mpr out_scale)

/-- This network is a table within every tolerance, so its unit has no Dirichlet character. -/
example (character : MulChar (ZMod 97) ℂ) :=
  IsOneWaveTable.no_character (k := ({1} : Finset (ZMod 97)ˣ)) (l := Unit) (tolerance := 1) le_rfl
    (living := {1}) (wave := ZMod.stdAddChar)
    (weights := tableNetwork ZMod.stdAddChar (Function.Embedding.refl _) () (fun _ => 1) fun _ => 1)
    ⟨Function.Embedding.refl _, (), fun _ outside => first_table_eq_zero _ _ _ _ _ outside,
      fun _ outside => second_table_eq_zero _ _ _ _ _ outside,
      (eventually_lines _ _ one_ne_zero one_ne_zero one_ne_zero one_ne_zero one_pos).self_of_nhds⟩
    ⟨1, mem_singleton_self _⟩ character (scale := 1) one_ne_zero

/-- The same unit is as far from a character as a table is. -/
example (character : MulChar (ZMod 97) ℂ) :=
  IsOneWaveTable.character_share_le (k := ({1} : Finset (ZMod 97)ˣ)) (l := Unit)
    (tolerance := 1 / 100) (living := {1}) (wave := ZMod.stdAddChar)
    (weights := tableNetwork ZMod.stdAddChar (Function.Embedding.refl _) () (fun _ => 1) fun _ => 1)
    ⟨Function.Embedding.refl _, (), fun _ outside => first_table_eq_zero _ _ _ _ _ outside,
      fun _ outside => second_table_eq_zero _ _ _ _ _ outside,
      (eventually_lines _ _ one_ne_zero one_ne_zero one_ne_zero one_ne_zero
        (by norm_num)).self_of_nhds⟩ ⟨1, mem_singleton_self _⟩ character

end Transformer.TwoBases.SelfFound
