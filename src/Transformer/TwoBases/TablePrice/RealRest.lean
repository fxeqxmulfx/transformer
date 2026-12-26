module

public import Transformer.TwoBases.TablePrice.RealUnit

/-!
# The characters that a real unit has less of

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E; a tool of `RecordedReal.lean`.

* `share_neg`, `extraPairing_neg`: real functions have the same of a character and of its opposite.
* `sum_rest_le`: take the character of which two real functions share the most. All others but its
  opposite come in pairs, so each has at most half of what is left, and together they give little.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open scoped ComplexConjugate
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] {extra : G × G → ℝ}
  {mean norm wave overlap : ℝ} {left right : G → ℂ}

lemma double_ne_of_odd (odd : Odd (Fintype.card G)) {character : AddChar G ℂ}
    (nontrivial : character ≠ 0) : character + character ≠ 0 := fun zero =>
  neg_ne_of_odd odd nontrivial (neg_eq_of_add_eq_zero_left zero)

lemma share_neg (left_real : ∀ x, (left x).im = 0) (right_real : ∀ x, (right x).im = 0)
    (character : AddChar G ℂ) : share left right (-character) = share left right character := by
  rw [share, share, transform_neg_of_real left_real, transform_neg_of_real right_real,
    RCLike.norm_conj, RCLike.norm_conj]

lemma extraPairing_neg (extra : G × G → ℝ) (left_real : ∀ x, (left x).im = 0)
    (right_real : ∀ x, (right x).im = 0) (character : AddChar G ℂ) :
    extraPairing extra left right (-character) = extraPairing extra left right character := by
  have turned : weighedPairing extra (fun x => left x * (-character) x)
      (fun c => right c * (-character) c) 1 = conj (weighedPairing extra
        (fun x => left x * character x) (fun c => right c * character c) 1) := by
    rw [weighedPairing, weighedPairing, map_sum]
    refine sum_congr rfl fun pair _ => ?_
    simp only [map_mul, Complex.conj_ofReal, Complex.conj_eq_iff_im.mpr (left_real _),
      Complex.conj_eq_iff_im.mpr (right_real _), AddChar.neg_apply, AddChar.map_neg_eq_conj,
      Pi.one_apply, map_one]
  rw [extraPairing, extraPairing, turned, RCLike.norm_conj]

open Classical in
/-- **The characters other than one and its opposite.** They give little, for none is shared more
than the one, and none is shared more than half of what is left. -/
lemma sum_rest_le (odd : Odd (Fintype.card G)) (balanced : IsBalanced extra)
    (faint : IsFaint extra norm wave overlap) (mean_nonneg : 0 ≤ mean) (norm_nonneg : 0 ≤ norm)
    (light : 2 * norm ≤ mean * Fintype.card G) (left_real : ∀ x, (left x).im = 0)
    (right_real : ∀ x, (right x).im = 0) (left_one : size left = 1) (right_one : size right = 1)
    {most : AddChar G ℂ} (largest : ∀ other : AddChar G ℂ, other ≠ 0 →
      share left right other ≤ share left right most) :
    ∑ other ∈ (univ.erase (0 : AddChar G ℂ)).filter (fun other =>
        ¬ (other = most ∨ other = -most)), (mean ^ 2 * Fintype.card G *
          share left right other ^ 2 +
        2 * mean * (share left right other * extraPairing extra left right other)) ≤
      (mean ^ 2 * Fintype.card G / 2 - mean * norm) *
        (min (2 * share left right most) (size (beside left most) * size (beside right most)) *
          (size (beside left most) * size (beside right most))) +
        2 * mean * norm * (size (beside left most) * size (beside right most)) := by
  set rest := size (beside left most) * size (beside right most) with rest_def
  have rest_nonneg : 0 ≤ rest := mul_nonneg (zero_le_size _) (zero_le_size _)
  have all := sum_share_le left right most
  rw [← rest_def] at all
  set others := (univ.erase (0 : AddChar G ℂ)).filter fun other => ¬ (other = most ∨ other = -most)
    with others_def
  have inside : others ⊆ univ.filter fun other => other ≠ most ∧ other ≠ -most :=
    fun other member => mem_filter.mpr ⟨mem_univ _, not_or.mp (mem_filter.mp member).2⟩
  have total : ∑ other ∈ others, share left right other ≤ rest :=
    (sum_le_sum_of_subset_of_nonneg inside fun other _ _ => share_nonneg _ _ other).trans all
  have excess : 0 ≤ mean ^ 2 * Fintype.card G - 2 * mean * norm := by nlinarith
  have least_nonneg : 0 ≤ min (2 * share left right most) rest :=
    le_min (mul_nonneg zero_le_two (share_nonneg _ _ _)) rest_nonneg
  have each : ∀ other ∈ others, mean ^ 2 * Fintype.card G * share left right other ^ 2 +
      2 * mean * (share left right other * extraPairing extra left right other) ≤
      ((mean ^ 2 * Fintype.card G - 2 * mean * norm) *
        (min (2 * share left right most) rest / 2) + 2 * mean * norm) *
          share left right other := fun other member => by
    obtain ⟨inner, apart⟩ := mem_filter.mp member
    have nontrivial := ne_of_mem_erase inner
    obtain ⟨first, second⟩ := not_or.mp apart
    have here := share_nonneg left right other
    have small : share left right other ≤ min (2 * share left right most) rest / 2 := by
      rw [le_div_iff₀ two_pos]
      refine le_min (by linarith [largest other nontrivial]) ?_
      have both : ({other, -other} : Finset (AddChar G ℂ)) ⊆
          univ.filter fun other => other ≠ most ∧ other ≠ -most := fun character member => by
        refine mem_filter.mpr ⟨mem_univ _, ?_⟩
        rcases mem_insert.mp member with rfl | same
        · exact ⟨first, second⟩
        · rw [mem_singleton.mp same]
          exact ⟨fun same => second (neg_eq_iff_eq_neg.mp same),
            fun same => first (neg_inj.mp same)⟩
      have pair := (sum_le_sum_of_subset_of_nonneg both fun character _ _ =>
        share_nonneg left right character).trans all
      rw [sum_pair (neg_ne_of_odd odd nontrivial).symm, share_neg left_real right_real] at pair
      linarith
    have pairing : extraPairing extra left right other ≤ norm * (1 - share left right other) :=
      norm_shifted_pairing_le_share balanced faint norm_nonneg left_one right_one other
    have product := mul_le_mul_of_nonneg_left pairing (mul_nonneg (mul_nonneg zero_le_two
      mean_nonneg) here)
    have square := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right small here) excess
    linarith
  refine (sum_le_sum each).trans ?_
  rw [← mul_sum]
  refine (mul_le_mul_of_nonneg_left total (by positivity)).trans_eq ?_
  ring

end Transformer.TwoBases.TablePrice
