module

public import Transformer.TwoBases.Cooldown.Tail

/-!
# The number of wrong answers before the cooldown does not tell the number after it

Source: `experiments/capri_milli_convergence/tracks/cooldown.md`, *The number of wrong answers*.

* `count_alone_does_not_tell`: two sets of margins with the same mean number of wrong answers. When all
  spreads fall, one keeps all but one of them, for they are triples that the minimum itself does not
  decide. The margins of the other are all alike, and its number falls as `tail` does.
-/

@[expose] public section

namespace Transformer.TwoBases.Cooldown

open Finset Real

/-- Every probability of at most one half is that of a normal draw to be above some height. -/
lemma exists_tail_eq {chance : ℝ} (chance_pos : 0 < chance) (chance_le : chance ≤ 1 / 2) :
    ∃ height, 0 ≤ height ∧ tail height = chance := by
  have continuous : Continuous tail :=
    continuous_iff_continuousAt.2 fun height => (hasDerivAt_tail height).continuousAt
  obtain ⟨far, small, nonneg⟩ := ((tendsto_tail.eventually (gt_mem_nhds chance_pos)).and
    (Filter.eventually_ge_atTop 0)).exists
  obtain ⟨height, member, equal⟩ := intermediate_value_Icc' nonneg continuous.continuousOn
    ⟨small.le, chance_le.trans_eq tail_zero.symm⟩
  exact ⟨height, member.1, equal⟩

/-- **The number before does not tell the number after.** For each whole number `wrong` of at most half
of the `count` triples there are two sets of margins with exactly this mean number of wrong answers. The
margins of the first are all alike: when all spreads have fallen by the factor `scale`, its number is
`count * tail (scale * height)`. In the second all but one of the wrong answers stay, however far the
spreads fall: they belong to triples that the minimum itself does not decide. -/
theorem count_alone_does_not_tell {count wrong : ℕ} (wrong_pos : 0 < wrong)
    (wrong_le : 2 * wrong ≤ count) : ∃ (height : ℝ) (uneven : Fin count → ℝ),
      0 ≤ height ∧ (∀ triple, 0 ≤ uneven triple) ∧ ∑ _triple : Fin count, tail height = wrong ∧
      ∑ triple, tail (uneven triple) = wrong ∧
      ∀ scale, 1 ≤ scale → (wrong : ℝ) - 1 ≤ ∑ triple, tail (scale * uneven triple) := by
  have count_pos : (0 : ℝ) < count := by exact_mod_cast (by lia : 0 < count)
  have cast_pos : (0 : ℝ) < wrong := by exact_mod_cast wrong_pos
  have cast_le : 2 * (wrong : ℝ) ≤ count := by exact_mod_cast wrong_le
  obtain ⟨height, height_nonneg, alike⟩ := exists_tail_eq (chance := wrong / count) (by positivity)
    (by rw [div_le_iff₀ count_pos]; linarith)
  have others_ge : (2 : ℝ) ≤ count - (2 * wrong - 2 : ℕ) := by
    rw [Nat.cast_sub (by lia)]
    push_cast
    linarith
  obtain ⟨far, far_nonneg, rare⟩ := exists_tail_eq
    (chance := 1 / (count - (2 * wrong - 2 : ℕ) : ℝ)) (by positivity) (by
      rw [div_le_div_iff₀ (by linarith) two_pos]
      linarith)
  -- The first `2 * wrong - 2` triples have the margin `0`, the others the height `far`.
  have split : ∀ value : ℝ, ∑ triple : Fin count, tail (value *
      if (triple : ℕ) < 2 * wrong - 2 then 0 else far) =
        (2 * wrong - 2 : ℕ) * (1 / 2) + (count - (2 * wrong - 2 : ℕ)) * tail (value * far) :=
    fun value => by
      have form : ∀ triple : Fin count, tail (value * if (triple : ℕ) < 2 * wrong - 2 then 0 else far) =
          if (triple : ℕ) < 2 * wrong - 2 then 1 / 2 else tail (value * far) := fun triple => by
        split_ifs
        · rw [mul_zero, tail_zero]
        · rfl
      rw [sum_congr rfl fun triple _ => form triple, Fin.sum_univ_eq_sum_range
        (fun triple => if triple < 2 * wrong - 2 then (1 : ℝ) / 2 else tail (value * far)) count,
        sum_ite, sum_const, sum_const, nsmul_eq_mul, nsmul_eq_mul]
      have low : #{triple ∈ range count | triple < 2 * wrong - 2} = 2 * wrong - 2 := by
        rw [show {triple ∈ range count | triple < 2 * wrong - 2} = range (2 * wrong - 2) by
          ext triple
          simp only [mem_filter, mem_range]
          lia, card_range]
      have high := card_filter_add_card_filter_not (s := range count) fun triple => triple < 2 * wrong - 2
      rw [low, card_range] at high
      have rest : (#{triple ∈ range count | ¬ triple < 2 * wrong - 2} : ℝ) =
          count - (2 * wrong - 2 : ℕ) := by
        rw [eq_sub_iff_add_eq']
        exact_mod_cast high
      rw [low, rest]
  have doubled : ((2 * wrong - 2 : ℕ) : ℝ) * (1 / 2) = wrong - 1 := by
    rw [Nat.cast_sub (by lia)]
    push_cast
    ring
  refine ⟨height, fun triple => if (triple : ℕ) < 2 * wrong - 2 then 0 else far, height_nonneg,
    fun triple => by dsimp only; split_ifs <;> simp [far_nonneg], ?_, ?_, fun scale _ => ?_⟩
  · rw [alike]
    simp [count_pos.ne', mul_div_cancel₀]
  · have whole := split 1
    simp only [one_mul] at whole
    rw [whole, rare, doubled, mul_one_div_cancel (by linarith)]
    ring
  · rw [split scale, doubled]
    have := mul_nonneg (by linarith : (0 : ℝ) ≤ count - (2 * wrong - 2 : ℕ)) (tail_nonneg (scale * far))
    linarith

end Transformer.TwoBases.Cooldown
