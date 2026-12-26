module

public import Transformer.TwoBases.Cooldown.Count

/-!
# The number of wrong answers before the cooldown does not tell the number after it

Source: `experiments/capri_milli_convergence/tracks/cooldown.md`, *The number of wrong answers*.

* `count_alone_does_not_tell`: for every whole number that is less than half of the triples, two sets of
  margins with this mean number of wrong answers. When all spreads fall far enough, the number of the one,
  whose margins are all alike, goes to `0`. The other keeps all but a half of its number, for these are
  triples that the minimum itself does not decide.
-/

@[expose] public section

namespace Transformer.TwoBases.Cooldown

open Filter Finset Real Topology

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

/-- **The number before does not tell the number after.** Let `wrong` be a whole number from `1` on that
is less than half of the `count` triples. There are two sets of nonnegative margins with exactly this
mean number of wrong answers. The margins of the first are all alike and positive: when all spreads fall
by the factor `scale`, its number goes to `0` as `scale` grows. In the second at least `wrong - 1 / 2`
answers stay wrong on the mean, however far the spreads fall: they belong to triples that the minimum
itself does not decide. For exactly half of the triples this fails (`sum_tail_eq_of_half`). -/
theorem count_alone_does_not_tell {count wrong : ℕ} (wrong_pos : 0 < wrong)
    (below : 2 * wrong < count) : ∃ (height : ℝ) (uneven : Fin count → ℝ),
      0 < height ∧ (∀ triple, 0 ≤ uneven triple) ∧ ∑ _triple : Fin count, tail height = wrong ∧
      ∑ triple, tail (uneven triple) = wrong ∧
      Tendsto (fun scale => ∑ _triple : Fin count, tail (scale * height)) atTop (𝓝 0) ∧
      ∀ scale, (wrong : ℝ) - 1 / 2 ≤ ∑ triple, tail (scale * uneven triple) := by
  have count_pos : (0 : ℝ) < count := by exact_mod_cast (by lia : 0 < count)
  have cast_pos : (0 : ℝ) < wrong := by exact_mod_cast wrong_pos
  have cast_lt : 2 * (wrong : ℝ) < count := by exact_mod_cast below
  obtain ⟨height, height_nonneg, alike⟩ := exists_tail_eq (chance := wrong / count) (by positivity)
    (by rw [div_le_iff₀ count_pos]; linarith)
  have height_pos : 0 < height := height_nonneg.lt_of_ne fun zero => by
    rw [← zero, tail_zero, div_eq_div_iff two_ne_zero count_pos.ne'] at alike
    linarith
  have doubled : ((2 * wrong - 1 : ℕ) : ℝ) = 2 * wrong - 1 := by
    rw [Nat.cast_sub (by lia)]
    push_cast
    ring
  have others_ge : (2 : ℝ) ≤ count - (2 * wrong - 1 : ℕ) := by
    have : ((2 * wrong + 1 : ℕ) : ℝ) ≤ count := by exact_mod_cast below
    push_cast at this
    linarith
  obtain ⟨far, far_nonneg, rare⟩ := exists_tail_eq
    (chance := 1 / (2 * (count - (2 * wrong - 1 : ℕ)) : ℝ)) (by positivity) (by
      rw [div_le_div_iff₀ (by linarith) two_pos]
      linarith)
  -- The first `2 * wrong - 1` triples have the margin `0`, the others the height `far`.
  have split : ∀ value : ℝ, ∑ triple : Fin count, tail (value *
      if (triple : ℕ) < 2 * wrong - 1 then 0 else far) =
        (2 * wrong - 1 : ℕ) * (1 / 2) + (count - (2 * wrong - 1 : ℕ)) * tail (value * far) :=
    fun value => by
      have form : ∀ triple : Fin count, tail (value * if (triple : ℕ) < 2 * wrong - 1 then 0 else far) =
          if (triple : ℕ) < 2 * wrong - 1 then 1 / 2 else tail (value * far) := fun triple => by
        split_ifs
        · rw [mul_zero, tail_zero]
        · rfl
      rw [sum_congr rfl fun triple _ => form triple, Fin.sum_univ_eq_sum_range
        (fun triple => if triple < 2 * wrong - 1 then (1 : ℝ) / 2 else tail (value * far)) count,
        sum_ite, sum_const, sum_const, nsmul_eq_mul, nsmul_eq_mul]
      have low : #{triple ∈ range count | triple < 2 * wrong - 1} = 2 * wrong - 1 := by
        rw [show {triple ∈ range count | triple < 2 * wrong - 1} = range (2 * wrong - 1) by
          ext triple
          simp only [mem_filter, mem_range]
          lia, card_range]
      have high := card_filter_add_card_filter_not (s := range count) fun triple => triple < 2 * wrong - 1
      rw [low, card_range] at high
      have rest : (#{triple ∈ range count | ¬ triple < 2 * wrong - 1} : ℝ) =
          count - (2 * wrong - 1 : ℕ) := by
        rw [eq_sub_iff_add_eq']
        exact_mod_cast high
      rw [low, rest]
  refine ⟨height, fun triple => if (triple : ℕ) < 2 * wrong - 1 then 0 else far, height_pos,
    fun triple => by dsimp only; split_ifs <;> simp [far_nonneg], ?_, ?_, ?_, fun scale => ?_⟩
  · rw [alike]
    simp [count_pos.ne', mul_div_cancel₀]
  · have whole := split 1
    simp only [one_mul] at whole
    rw [whole, rare, doubled]
    rw [doubled] at others_ge
    have : (count : ℝ) - (2 * wrong - 1) ≠ 0 := by linarith
    field_simp
    ring
  · simpa using (tendsto_tail.comp (tendsto_id.atTop_mul_const height_pos)).const_mul (count : ℝ)
  · rw [split scale]
    have := mul_nonneg (by linarith : (0 : ℝ) ≤ count - (2 * wrong - 1 : ℕ)) (tail_nonneg (scale * far))
    rw [doubled] at this ⊢
    linarith

end Transformer.TwoBases.Cooldown
