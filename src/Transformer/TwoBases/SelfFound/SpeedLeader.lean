module

public import Mathlib.Algebra.Order.BigOperators.Ring.Finset
public import Mathlib.Data.Fintype.BigOperators
public import Mathlib.Basic.Real.Basic
public import Mathlib.Tactic

/-!
# One place leads when three functions agree well

Source: the question whether product units find the two bases of `a / b + c` by themselves, here how
fast. This file is about numbers. `first`, `second` and `third` are the sizes of the three functions
of a unit in the characters, relative to their whole sizes, and `agreement` is at most the sum of
the products.

* `exists_leader`: when `3 / 4 ≤ agreement ^ 2`, one character holds at least the share `agreement`
  of all three functions.
* `sum_others_le`: the other characters then add at most `(1 - agreement ^ 2) / 2` to the sum.
* `one_sub_sq_le`: and the slopes of the agreement, which are at least what is said there, are zero
  only when the agreement is `1`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset

variable {I : Type*} [Fintype I] {first second third : I → ℝ} {agreement : ℝ}

/-- Numbers that are not negative and whose squares add up to at most `1`. -/
structure IsShare (share : I → ℝ) : Prop where
  /-- They are not negative. -/
  nonneg : ∀ i, 0 ≤ share i
  /-- Their squares add up to at most `1`. -/
  sum_sq_le : ∑ i, share i ^ 2 ≤ 1

lemma IsShare.sum_mul_le (shares : IsShare second) (shares' : IsShare third) :
    ∑ i, second i * third i ≤ 1 := by
  have h : ∑ i, second i * third i ≤ ∑ i, (second i ^ 2 / 2 + third i ^ 2 / 2) :=
    sum_le_sum fun i _ => by nlinarith [sq_nonneg (second i - third i)]
  rw [sum_add_distrib, ← sum_div, ← sum_div] at h
  linarith [shares.sum_sq_le, shares'.sum_sq_le]

/-- Two squares of the same family add up to at most `1`. -/
lemma IsShare.sq_add_sq_le (shares : IsShare first) {i j : I} (other : i ≠ j) :
    first i ^ 2 + first j ^ 2 ≤ 1 := by
  classical
  rw [← sum_pair (f := fun i => first i ^ 2) other]
  exact (sum_le_sum_of_subset_of_nonneg (subset_univ _) fun _ _ _ => sq_nonneg _).trans
    shares.sum_sq_le

private lemma exists_large (one : IsShare first) (two : IsShare second) (three : IsShare third)
    (agreement_pos : 0 < agreement) (le : agreement ≤ ∑ i, first i * second i * third i) :
    ∃ i, agreement ≤ first i := by
  have nonempty : (univ : Finset I).Nonempty := by
    by_contra empty
    rw [not_nonempty_iff_eq_empty] at empty
    rw [empty, sum_empty] at le
    linarith
  obtain ⟨i, -, top⟩ := exists_max_image univ first nonempty
  refine ⟨i, ?_⟩
  have h : ∑ j, first j * second j * third j ≤ first i * ∑ j, second j * third j := by
    rw [mul_sum]
    refine sum_le_sum fun j _ => ?_
    rw [mul_assoc]
    exact mul_le_mul_of_nonneg_right (top j (mem_univ j))
      (mul_nonneg (two.nonneg j) (three.nonneg j))
  exact le.trans (h.trans (mul_le_of_le_one_right (one.nonneg i) (two.sum_mul_le three)))

private lemma same_place (one : IsShare first) (two : IsShare second) (three : IsShare third)
    (agreement_pos : 0 < agreement) (large : 3 / 4 ≤ agreement ^ 2)
    (le : agreement ≤ ∑ i, first i * second i * third i) {i j : I}
    (first_large : agreement ≤ first i) (second_large : agreement ≤ second j) : i = j := by
  by_contra other
  have half (k : I) : (first k * second k) ^ 2 ≤ first k ^ 2 / 4 + second k ^ 2 / 4 := by
    rw [mul_pow]
    by_cases own : k = i
    · have small := two.sq_add_sq_le (own ▸ other : k ≠ j)
      have big := pow_le_pow_left₀ agreement_pos.le second_large 2
      nlinarith [sq_nonneg (first k), sq_nonneg (second k)]
    · have small := one.sq_add_sq_le own
      have big := pow_le_pow_left₀ agreement_pos.le first_large 2
      nlinarith [sq_nonneg (first k), sq_nonneg (second k)]
  have square := sum_mul_sq_le_sq_mul_sq univ (fun k => first k * second k) third
  have total : ∑ k, (first k * second k) ^ 2 ≤ 1 / 2 := by
    refine (sum_le_sum fun k _ => half k).trans ?_
    rw [sum_add_distrib, ← sum_div, ← sum_div]
    linarith [one.sum_sq_le, two.sum_sq_le]
  have upper := square.trans (mul_le_mul total three.sum_sq_le
    (sum_nonneg fun k _ => sq_nonneg _) (by norm_num))
  have lower := pow_le_pow_left₀ agreement_pos.le le 2
  linarith

/-- **One place leads in all three families.** -/
theorem exists_leader (one : IsShare first) (two : IsShare second) (three : IsShare third)
    (agreement_pos : 0 < agreement) (large : 3 / 4 ≤ agreement ^ 2)
    (le : agreement ≤ ∑ i, first i * second i * third i) :
    ∃ i, agreement ≤ first i ∧ agreement ≤ second i ∧ agreement ≤ third i := by
  have turn : agreement ≤ ∑ i, second i * first i * third i := by
    simpa only [mul_comm (second _)] using le
  have turn' : agreement ≤ ∑ i, third i * first i * second i := by
    refine le.trans_eq (sum_congr rfl fun i _ => by ring)
  have turn'' : agreement ≤ ∑ i, first i * third i * second i := by
    refine le.trans_eq (sum_congr rfl fun i _ => by ring)
  obtain ⟨i, first_large⟩ := exists_large one two three agreement_pos le
  obtain ⟨j, second_large⟩ := exists_large two one three agreement_pos turn
  obtain ⟨k, third_large⟩ := exists_large three one two agreement_pos turn'
  obtain rfl := same_place one two three agreement_pos large le first_large second_large
  obtain rfl := same_place one three two agreement_pos large turn'' first_large third_large
  exact ⟨i, first_large, second_large, third_large⟩

/-- Three families that hold all they can at the first of two places. -/
example := exists_leader (first := ![1, 0]) (second := ![1, 0]) (third := ![1, 0]) (agreement := 1)
  ⟨by simp [Fin.forall_fin_two], by simp⟩ ⟨by simp [Fin.forall_fin_two], by simp⟩
  ⟨by simp [Fin.forall_fin_two], by simp⟩ one_pos (by norm_num) (by simp)

/-- What the other places hold of one family. -/
lemma IsShare.sum_others_sq_le [DecidableEq I] (shares : IsShare first)
    (agreement_nonneg : 0 ≤ agreement) {i : I} (lead : agreement ≤ first i) :
    ∑ j ∈ univ.erase i, first j ^ 2 ≤ 1 - agreement ^ 2 := by
  have split := add_sum_erase univ (fun j => first j ^ 2) (mem_univ i)
  linarith [shares.sum_sq_le, pow_le_pow_left₀ agreement_nonneg lead 2]

/-- **The other places add little to the sum of the products.** -/
lemma sum_others_le [DecidableEq I] (one : IsShare first) (two : IsShare second)
    (three : IsShare third) (agreement_nonneg : 0 ≤ agreement) (large : 3 / 4 ≤ agreement ^ 2)
    {i : I} (first_large : agreement ≤ first i) (second_large : agreement ≤ second i)
    (third_large : agreement ≤ third i) :
    ∑ j ∈ univ.erase i, first j * second j * third j ≤ (1 - agreement ^ 2) / 2 := by
  have small (j : I) (other : j ≠ i) : third j ≤ 1 / 2 := by
    refine le_of_abs_le (abs_le_of_sq_le_sq ?_ (by norm_num))
    have := three.sq_add_sq_le other
    have := pow_le_pow_left₀ agreement_nonneg third_large 2
    linarith
  calc _ ≤ ∑ j ∈ univ.erase i, (first j ^ 2 / 4 + second j ^ 2 / 4) := by
        refine sum_le_sum fun j hj => ?_
        have h := mul_le_mul_of_nonneg_left (small j (ne_of_mem_erase hj))
          (mul_nonneg (one.nonneg j) (two.nonneg j))
        nlinarith [sq_nonneg (first j - second j)]
    _ ≤ _ := by
        rw [sum_add_distrib, ← sum_div, ← sum_div]
        linarith [one.sum_others_sq_le agreement_nonneg first_large,
          two.sum_others_sq_le agreement_nonneg second_large]

/-- **Where the agreement is not `1` it has a slope**, with a number. The rests of the three
functions beside the leader are `rest`, and the slopes are at least what the leader and the rests
say. -/
lemma one_sub_sq_le {rest slope : Fin 3 → ℝ} (agreement_pos : 0 < agreement)
    (large : 3 / 4 ≤ agreement ^ 2) (rest_nonneg : ∀ role, 0 ≤ rest role)
    (rest_sq : ∀ role, rest role ^ 2 ≤ 1 - agreement ^ 2)
    (away_zero : agreement * rest 0 - rest 1 * rest 2 ≤ slope 0)
    (away_one : agreement * rest 1 - rest 0 * rest 2 ≤ slope 1)
    (away_two : agreement * rest 2 - rest 0 * rest 1 ≤ slope 2)
    (whole : (1 - rest 1 ^ 2) * (1 - rest 2 ^ 2) - agreement ^ 2 ≤ slope 0 ^ 2) :
    1 - agreement ^ 2 ≤ 16 * (slope 0 ^ 2 + slope 1 ^ 2 + slope 2 ^ 2) := by
  have agreement_ge : 433 / 500 ≤ agreement := by
    refine le_of_abs_le (abs_le_of_sq_le_sq ?_ agreement_pos.le)
    norm_num at large ⊢
    linarith
  have half (role : Fin 3) : rest role ≤ 1 / 2 := by
    refine le_of_abs_le (abs_le_of_sq_le_sq ?_ (by norm_num))
    linarith [rest_sq role]
  have start : 1 - agreement ^ 2 ≤ slope 0 ^ 2 + rest 1 ^ 2 + rest 2 ^ 2 := by
    nlinarith [mul_nonneg (sq_nonneg (rest 1)) (sq_nonneg (rest 2))]
  have key {own next last force : ℝ} (own_nonneg : 0 ≤ own) (last_nonneg : 0 ≤ last)
      (next_le : next ≤ own) (last_le : last ≤ 1 / 2)
      (away : agreement * own - next * last ≤ force) : own ^ 2 ≤ 15 / 2 * force ^ 2 := by
    have linear : 183 / 500 * own ≤ force := by
      have one := mul_le_mul_of_nonneg_right next_le last_nonneg
      have two := mul_le_mul_of_nonneg_left last_le own_nonneg
      have three := mul_le_mul_of_nonneg_right agreement_ge own_nonneg
      linarith
    have := pow_le_pow_left₀ (by positivity) linear 2
    nlinarith [sq_nonneg own]
  have zero := rest_nonneg 0
  have one := rest_nonneg 1
  have two := rest_nonneg 2
  have squares (role : Fin 3) := sq_nonneg (slope role)
  have s0 := squares 0
  have s1 := squares 1
  have s2 := squares 2
  obtain first_top | first_low := le_total (rest 1) (rest 0)
  · obtain top | low := le_total (rest 2) (rest 0)
    · have h := key zero two first_top (half 2) away_zero
      have := pow_le_pow_left₀ one first_top 2
      have := pow_le_pow_left₀ two top 2
      linarith
    · have h := key two one low (half 1) away_two
      have := pow_le_pow_left₀ one (first_top.trans low) 2
      linarith
  · obtain top | low := le_total (rest 2) (rest 1)
    · have h := key one two first_low (half 2) away_one
      have := pow_le_pow_left₀ two top 2
      linarith
    · have h := key two one (first_low.trans low) (half 1) away_two
      have := pow_le_pow_left₀ one low 2
      linarith

end Transformer.TwoBases.SelfFound
