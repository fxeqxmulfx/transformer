module

public import Transformer.TwoBases.HiddenPairs.Defs
public import Transformer.TwoBases.HiddenPairs.FewSeen
public import Transformer.TwoBases.HiddenPairs.DecayProjection

/-!
# The sizes of the units, against the numbers of seen pairs with each answer

Source: the argument for the ordinary weight decay on the layers of
`experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*. The bounds of `Least` count the
product of the three sizes of a unit. Weight decay counts something like its power `2/3`, which is
kinder to a few large units, and then the bound of one unit is not enough.

`sum_min_level_le`: let a layer fit the seen pairs, and let `n z` be the number of seen pairs with the
answer `z`. **At every level the numbers `√(n z)`, cut off there, add up to no more than the sizes of
the units, cut off there.** So no few large units and no many small ones can do with less.

The numbers `√(n z)` are the singular values of the table of the seen pairs, whose columns are
orthogonal. The units above the level are taken out by test functions that do not see them
(`exists_test_functions`), and each of them pays the level.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] {k : Type*} [Fintype k] {left right out : k → G → ℂ}

/-- The product of the three sizes of a unit. -/
noncomputable def unitSize (left right out : k → G → ℂ) (j : k) : ℝ :=
  size (left j) * size (right j) * size (out j)

omit [AddCommGroup G] [Fintype k] in
lemma unitSize_nonneg (left right out : k → G → ℂ) (j : k) : 0 ≤ unitSize left right out j :=
  mul_nonneg (mul_nonneg (zero_le_size _) (zero_le_size _)) (zero_le_size _)

variable [DecidableEq G] {seen : Finset (G × G)}

/-- What a unit makes of the seen pairs with one answer, against the squares of its products there. -/
lemma norm_sum_seenOn_le (seen : Finset (G × G)) (first second : G → ℂ) (z : G) :
    ‖∑ pair ∈ seenOn seen 2 z, first pair.1 * second pair.2‖ ≤
      √(#(seenOn seen 2 z)) * √(∑ x, ‖first x * second (z - x)‖ ^ 2) := by
  rw [← Real.sqrt_mul (Nat.cast_nonneg _)]
  refine Real.le_sqrt_of_sq_le ?_
  have few : ∑ pair ∈ seenOn seen 2 z, ‖first pair.1 * second pair.2‖ ^ 2 ≤
      ∑ x, ‖first x * second (z - x)‖ ^ 2 := by
    rw [← sum_onLine_two fun pair => ‖first pair.1 * second pair.2‖ ^ 2]
    exact sum_le_sum_of_subset_of_nonneg (filter_subset _ _) fun _ _ _ => sq_nonneg _
  refine (pow_le_pow_left₀ (norm_nonneg _) (norm_sum_le _ _) 2).trans ?_
  exact sq_sum_le_card_mul_sum_sq.trans (mul_le_mul_of_nonneg_left few (Nat.cast_nonneg _))

/-- The seen pairs with one answer, read with a test function, are the units read with it. -/
lemma sum_units_test (fits : FitsSeen seen left right out) (test : G → ℂ) (z : G) :
    ∑ j, (∑ pair ∈ seenOn seen 2 z, left j pair.1 * right j pair.2) * ∑ w, out j w * test w =
      #(seenOn seen 2 z) * test z := by
  have pair_value (pair : G × G) (mem : pair ∈ seenOn seen 2 z) :
      ∑ j, left j pair.1 * right j pair.2 * ∑ w, out j w * test w = test z := by
    obtain ⟨on_line, inside⟩ := mem_filter.mp mem
    have answer : pair.1 + pair.2 = z := mem_onLine.mp on_line
    calc _ = ∑ w, unitScores left right out pair.1 pair.2 w * test w := by
          simp only [unitScores, mul_sum, sum_mul]
          rw [sum_comm]
          exact sum_congr rfl fun w _ => sum_congr rfl fun j _ => by ring
      _ = _ := by
          rw [sum_eq_single z (fun w _ other => ?_) fun none => absurd (mem_univ z) none]
          · rw [fits pair.1 pair.2 inside, ite_eq_left answer.symm, one_mul]
          · rw [fits pair.1 pair.2 inside, ite_eq_right (answer ▸ other), zero_mul]
  simp only [sum_mul]
  rw [sum_comm, sum_congr rfl pair_value, sum_const, nsmul_eq_mul]

/-- **At every level the units pay for the seen pairs.** -/
theorem sum_min_level_le (fits : FitsSeen seen left right out) {level : ℝ} (level_nonneg : 0 ≤ level) :
    ∑ z, min √(#(seenOn seen 2 z)) level ≤ ∑ j, min (unitSize left right out j) level := by
  classical
  set cut : Finset k := {j | level < unitSize left right out j} with cut_eq
  obtain ⟨share, test, share_nonneg, share_le, share_sum, test_self, test_cut, test_size⟩ :=
    exists_test_functions out cut
  set products : k → G → ℝ := fun j z => √(∑ x, ‖left j x * right j (z - x)‖ ^ 2) with products_eq
  have answer (z : G) : √(#(seenOn seen 2 z)) * (1 - share z) ≤
      ∑ j ∈ cutᶜ, products j z * ‖∑ w, out j w * test z w‖ := by
    rcases (seenOn seen 2 z).eq_empty_or_nonempty with none | some_seen
    · rw [none, card_empty, Nat.cast_zero, Real.sqrt_zero, zero_mul]
      positivity
    have count_pos : (0 : ℝ) < #(seenOn seen 2 z) := Nat.cast_pos.mpr some_seen.card_pos
    have root_pos := Real.sqrt_pos.mpr count_pos
    refine le_of_mul_le_mul_left ?_ root_pos
    rw [← mul_assoc, Real.mul_self_sqrt count_pos.le]
    have none : ∑ j ∈ cut, (∑ pair ∈ seenOn seen 2 z, left j pair.1 * right j pair.2) *
        ∑ w, out j w * test z w = 0 :=
      sum_eq_zero fun j mem => by rw [test_cut j mem z, mul_zero]
    have total := congrArg norm (sum_units_test fits (test z) z)
    rw [test_self, norm_mul, Complex.norm_natCast, Complex.norm_real,
      Real.norm_of_nonneg (sub_nonneg.mpr (share_le z)), ← sum_compl_add_sum cut, none,
      add_zero] at total
    rw [← total, mul_sum]
    refine (norm_sum_le _ _).trans (sum_le_sum fun j _ => ?_)
    rw [norm_mul, ← mul_assoc]
    exact mul_le_mul_of_nonneg_right (norm_sum_seenOn_le seen (left j) (right j) z) (norm_nonneg _)
  have unit (j : k) : ∑ z, products j z * ‖∑ w, out j w * test z w‖ ≤ unitSize left right out j := by
    refine (Real.sum_mul_le_sqrt_mul_sqrt _ _ _).trans ?_
    have squares : ∑ z, products j z ^ 2 = (size (left j) * size (right j)) ^ 2 := by
      rw [mul_pow, ← sum_meeting_squares]
      exact sum_congr rfl fun z _ => Real.sq_sqrt (sum_nonneg fun _ _ => sq_nonneg _)
    rw [squares, Real.sqrt_sq (mul_nonneg (zero_le_size _) (zero_le_size _))]
    exact mul_le_mul_of_nonneg_left (Real.sqrt_le_iff.mpr ⟨zero_le_size _, test_size j⟩)
      (mul_nonneg (zero_le_size _) (zero_le_size _))
  have low : ∑ z, √(#(seenOn seen 2 z)) * (1 - share z) ≤ ∑ j ∈ cutᶜ, unitSize left right out j := by
    refine (sum_le_sum fun z _ => answer z).trans ?_
    rw [sum_comm]
    exact sum_le_sum fun j _ => unit j
  calc ∑ z, min √(#(seenOn seen 2 z)) level
      ≤ ∑ z, (√(#(seenOn seen 2 z)) * (1 - share z) + level * share z) := by
        refine sum_le_sum fun z _ => ?_
        have first := mul_le_mul_of_nonneg_right (min_le_left √(#(seenOn seen 2 z)) level)
          (sub_nonneg.mpr (share_le z))
        have second := mul_le_mul_of_nonneg_right (min_le_right √(#(seenOn seen 2 z)) level)
          (share_nonneg z)
        linarith
    _ ≤ ∑ j ∈ cutᶜ, unitSize left right out j + level * #cut := by
        rw [sum_add_distrib, ← mul_sum]
        exact add_le_add low (mul_le_mul_of_nonneg_left share_sum level_nonneg)
    _ = ∑ j, min (unitSize left right out j) level := by
        rw [← sum_compl_add_sum cut]
        congr 1
        · refine sum_congr rfl fun j mem => (min_eq_left ?_).symm
          simpa [cut_eq] using mem
        · rw [sum_congr rfl fun j mem => min_eq_right (mem_filter.mp mem).2.le, sum_const,
            nsmul_eq_mul, mul_comm]

/-- The witness: the clock, with the row `0` modulo 5 hidden, at the level `1`. -/
example := sum_min_level_le (seen := {pair : ZMod 5 × ZMod 5 | pair.1 ≠ 0})
  (fitsSeen_of_fitsLabels fitsLabels_clock _) zero_le_one

end Transformer.TwoBases.HiddenPairs
