module

public import Transformer.TwoBases.TablePrice.RealRest

/-!
# The bound for a real unit

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E; a tool of `RecordedReal.lean`.

* `size_centered_meeting_le`: if the extra weights are balanced and hardly seen (`IsFaint`) and the
  bounds leave room (`HasRoom`), two real functions of size one give the answers at most `bound`.
* `re_pairing_real_le`: so a unit with real weights gets at most `bound` times its sizes.

The group has odd order, so that no character but the trivial one is its own opposite. For complex
functions the bound fails: one along a character gets `mean √|G|` out of the mean weight.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] {extra : G × G → ℝ}
  {mean norm wave overlap bound : ℝ} {left right : G → ℂ}

open Classical in
/-- **What two real functions of size one give the answers.** -/
theorem size_centered_meeting_le [Nontrivial G] (odd : Odd (Fintype.card G))
    (balanced : IsBalanced extra) (faint : IsFaint extra norm wave overlap)
    (mean_nonneg : 0 ≤ mean) (norm_nonneg : 0 ≤ norm) (wave_nonneg : 0 ≤ wave)
    (overlap_nonneg : 0 ≤ overlap) (light : 2 * norm ≤ mean * Fintype.card G)
    (bound_nonneg : 0 ≤ bound)
    (room : HasRoom (Fintype.card G) mean norm wave overlap bound)
    (left_real : ∀ x, (left x).im = 0) (right_real : ∀ x, (right x).im = 0)
    (left_one : size left = 1) (right_one : size right = 1) :
    size (centered (meeting (fun pair => mean - extra pair) left right)) ≤ bound := by
  have card_pos : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  have root_pos : 0 < √(Fintype.card G : ℝ) := Real.sqrt_pos.mpr card_pos
  have root_sq := Real.sq_sqrt card_pos.le
  have two_sq := Real.sq_sqrt (zero_le_two (α := ℝ))
  have nonempty : (univ.erase (0 : AddChar G ℂ)).Nonempty := by
    rw [← Finset.card_pos, card_erase_of_mem (mem_univ _), card_univ, AddChar.card_eq]
    exact Nat.sub_pos_of_lt Fintype.one_lt_card
  obtain ⟨most, member, largest⟩ := exists_max_image _ (share left right) nonempty
  have nontrivial := ne_of_mem_erase member
  have other := neg_ne_of_odd odd nontrivial
  have double_ne := double_ne_of_odd odd nontrivial
  have left_beside := size_beside_sq left_real other
  have right_beside := size_beside_sq right_real other
  have near := norm_shifted_pairing_le balanced faint left right other double_ne
  have alone := size_meeting_le balanced faint left_real right_real other double_ne
  have half := norm_shifted_pairing_le_share balanced faint norm_nonneg left_one right_one most
  have rest := sum_rest_le odd balanced faint mean_nonneg norm_nonneg light left_real right_real
    left_one right_one fun character nontrivial =>
      largest character (mem_erase.mpr ⟨nontrivial, mem_univ _⟩)
  have whole := size_centered_meeting_sq_le mean_nonneg extra left right
  rw [transform_neg_of_real left_real, transform_neg_of_real right_real, RCLike.norm_conj,
    RCLike.norm_conj, ← extraPairing] at near
  rw [← extraPairing, ← share] at half
  rw [left_one, one_pow] at left_beside
  rw [right_one, one_pow] at right_beside
  have share_eq : share left right most =
    ‖transform left most‖ * ‖transform right most‖ / Fintype.card G := rfl
  have pairing_nonneg : 0 ≤ extraPairing extra left right most := _root_.norm_nonneg _
  set first_rest := size (beside left most)
  set second_rest := size (beside right most)
  set first := √2 * ‖transform left most‖ / √(Fintype.card G : ℝ) with first_def
  set second := √2 * ‖transform right most‖ / √(Fintype.card G : ℝ) with second_def
  have first_nonneg : 0 ≤ first := by positivity
  have second_nonneg : 0 ≤ second := by positivity
  have first_rest_nonneg : 0 ≤ first_rest := zero_le_size _
  have second_rest_nonneg : 0 ≤ second_rest := zero_le_size _
  have first_sq : first ^ 2 + first_rest ^ 2 = 1 := by
    rw [first_def, div_pow, mul_pow, two_sq, root_sq, left_beside]
    ring
  have second_sq : second ^ 2 + second_rest ^ 2 = 1 := by
    rw [second_def, div_pow, mul_pow, two_sq, root_sq, right_beside]
    ring
  have shared_eq : first * second = 2 * share left right most := by
    rw [first_def, second_def, share_eq]
    field_simp
    rw [two_sq, root_sq]
    ring
  have part_eq : ∀ value : ℝ, value / Fintype.card G = √2 / √(Fintype.card G : ℝ) *
      (√2 * value / √(Fintype.card G : ℝ)) / 2 := fun value => by
    field_simp
    rw [two_sq, root_sq]
  have left_part := part_eq ‖transform left most‖
  have right_part := part_eq ‖transform right most‖
  rw [← first_def] at left_part
  rw [← second_def] at right_part
  obtain ⟨along, apart, along_nonneg, apart_nonneg, unit, shared_le, rest_le, across_eq⟩ :=
    exists_along first_nonneg first_rest_nonneg second_nonneg second_rest_nonneg first_sq second_sq
  have shared_nonneg := mul_nonneg first_nonneg second_nonneg
  have left_nonneg := mul_nonneg first_rest_nonneg second_rest_nonneg
  have across_nonneg : 0 ≤ first * second_rest + first_rest * second := by positivity
  have pairing_near : extraPairing extra left right most ≤
      √2 * wave * (along * apart) + norm * (first_rest * second_rest) := by
    refine near.trans_eq ?_
    rw [left_part, right_part]
    have cancel : √2 / √(Fintype.card G : ℝ) * first / 2 * (wave * √(Fintype.card G : ℝ) *
        second_rest) + √2 / √(Fintype.card G : ℝ) * second / 2 * (wave *
          √(Fintype.card G : ℝ) * first_rest) =
        √2 * wave * (first * second_rest + first_rest * second) / 2 := by
      field_simp
    rw [cancel, across_eq]
    ring
  have meeting_near : size (meeting extra left right) ≤
      wave / √(Fintype.card G : ℝ) * (first * second) + √2 / √(Fintype.card G : ℝ) * norm *
        (first * second_rest + first_rest * second) + overlap * (first_rest * second_rest) := by
    refine alone.trans_eq ?_
    rw [left_part, right_part]
    have square : √2 / √(Fintype.card G : ℝ) * first / 2 * (√2 / √(Fintype.card G : ℝ) *
        second / 2) * (wave * √(Fintype.card G : ℝ)) =
          wave / √(Fintype.card G : ℝ) * (first * second) / 2 := by
      field_simp
      rw [two_sq]
      ring
    rw [square]
    ring
  have value : share left right most = first * second / 2 := by linarith
  -- the character and its opposite give the same, and the others little
  have collected : size (centered (meeting (fun pair => mean - extra pair) left right)) ^ 2 ≤
      mean ^ 2 * Fintype.card G / 2 * (first * second) ^ 2 +
        2 * mean * (first * second * extraPairing extra left right most) +
        (mean ^ 2 * Fintype.card G / 2 - mean * norm) *
          (min (first * second) (first_rest * second_rest) * (first_rest * second_rest)) +
        2 * mean * norm * (first_rest * second_rest) +
        (wave / √(Fintype.card G : ℝ) * (first * second) + √2 / √(Fintype.card G : ℝ) * norm *
          (first * second_rest + first_rest * second) +
            overlap * (first_rest * second_rest)) ^ 2 := by
    have pair : (univ.erase (0 : AddChar G ℂ)).filter (fun character =>
        character = most ∨ character = -most) = {most, -most} := by
      ext character
      simp only [mem_filter, mem_erase, mem_univ, and_true, mem_insert, mem_singleton,
        and_iff_right_iff_imp]
      rintro (rfl | rfl)
      · exact nontrivial
      · exact neg_ne_zero.mpr nontrivial
    rw [← sum_filter_add_sum_filter_not _ (fun character => character = most ∨
      character = -most), pair, sum_pair other.symm, share_neg left_real right_real,
      extraPairing_neg extra left_real right_real] at whole
    rw [← shared_eq] at rest
    have square := pow_le_pow_left₀ (zero_le_size _) meeting_near 2
    rw [value] at whole
    linarith
  refine le_of_sq_le_sq (collected.trans ?_) bound_nonneg
  rcases room along apart along_nonneg apart_nonneg unit with below | below
  · refine (spent_mono mean_nonneg norm_nonneg wave_nonneg overlap_nonneg light shared_nonneg
      left_nonneg across_nonneg shared_le rest_le across_eq ?_).trans below
    exact mul_le_mul shared_le (pairing_near.trans (add_le_add le_rfl
      (mul_le_mul_of_nonneg_left rest_le norm_nonneg))) pairing_nonneg (sq_nonneg _)
  · refine (spent_mono mean_nonneg norm_nonneg wave_nonneg overlap_nonneg light shared_nonneg
      left_nonneg across_nonneg shared_le rest_le across_eq ?_).trans below
    rw [value] at half
    have along_le : along ^ 2 ≤ 1 := by linarith [sq_nonneg apart]
    calc _ ≤ first * second * (norm * (1 - first * second / 2)) :=
          mul_le_mul_of_nonneg_left half shared_nonneg
      _ = norm * (first * second * (1 - first * second / 2)) := by ring
      _ ≤ norm * (along ^ 2 * (1 - along ^ 2 / 2)) :=
          mul_le_mul_of_nonneg_left (by nlinarith) norm_nonneg
      _ = _ := by ring

/-- **A unit with real weights gets at most `bound` times its sizes** out of the pairs with the
weights `mean - extra pair`. -/
theorem re_pairing_real_le [Nontrivial G] (odd : Odd (Fintype.card G))
    (balanced : IsBalanced extra) (faint : IsFaint extra norm wave overlap)
    (mean_nonneg : 0 ≤ mean) (norm_nonneg : 0 ≤ norm) (wave_nonneg : 0 ≤ wave)
    (overlap_nonneg : 0 ≤ overlap) (light : 2 * norm ≤ mean * Fintype.card G)
    (bound_nonneg : 0 ≤ bound)
    (room : HasRoom (Fintype.card G) mean norm wave overlap bound)
    (left_real : ∀ x, (left x).im = 0) (right_real : ∀ x, (right x).im = 0) (out : G → ℂ) :
    (weighedPairing (fun pair => mean - extra pair) left right (centered out)).re ≤
      bound * (size left * size right * size out) := by
  by_cases left_zero : left = 0
  · simp [left_zero, weighedPairing, size]
  by_cases right_zero : right = 0
  · simp [right_zero, weighedPairing, size]
  have left_pos := (zero_le_size left).lt_of_ne' (size_ne_zero.mpr left_zero)
  have right_pos := (zero_le_size right).lt_of_ne' (size_ne_zero.mpr right_zero)
  have h := size_centered_meeting_le odd balanced faint mean_nonneg norm_nonneg wave_nonneg
    overlap_nonneg light bound_nonneg room (left := fun x => (((size left)⁻¹ : ℝ) : ℂ) * left x)
    (right := fun c => (((size right)⁻¹ : ℝ) : ℂ) * right c)
    (fun x => by simp [left_real x]) (fun c => by simp [right_real c])
    (size_unit left_pos) (size_unit right_pos)
  have scaled : weighedPairing (fun pair => mean - extra pair)
      (fun x => (((size left)⁻¹ : ℝ) : ℂ) * left x)
      (fun c => (((size right)⁻¹ : ℝ) : ℂ) * right c) (centered out) =
        (((size left)⁻¹ * (size right)⁻¹ : ℝ) : ℂ) *
          weighedPairing (fun pair => mean - extra pair) left right (centered out) := by
    simp only [weighedPairing, mul_sum]
    exact sum_congr rfl fun pair _ => by push_cast; ring
  have unit := (norm_pairing_centered_le (fun pair => mean - extra pair) _ _ out).trans
    (mul_le_mul_of_nonneg_right h (zero_le_size out))
  rw [scaled, norm_mul, Complex.norm_real, Real.norm_of_nonneg (by positivity), ← mul_inv,
    inv_mul_le_iff₀ (by positivity)] at unit
  exact (Complex.re_le_norm _).trans (unit.trans_eq (by ring))

end Transformer.TwoBases.TablePrice
