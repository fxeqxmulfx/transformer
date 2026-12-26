module

public import Transformer.TwoBases.LeadsByDecay.ThreeUnits
public import Transformer.TwoBases.TablePrice.FewWaves

/-!
# A wave written by real units: any number of units

Source: `experiments/capri_milli_mixed/README.md`, § *Weight decay and the hidden pairs*. The end of the proof
that `ThreeUnits` describes. The units are sorted by their volumes: the two loudest are bounded by
`norm_sq_two_units_le`, the others by the sum of their volumes, and `three_mul_sq_le_cube` joins the two.

* `three_mul_norm_sq_le`: with the prices `|first · second · third| ^ (2/3)` the bound is `3 |∑|² ≤ (∑ price)³`.
* `three_units_le`: the same with powers. `RealPrice` has what it means for a layer.
-/

@[expose] public section

namespace Transformer.TwoBases.LeadsByDecay

open Finset
open scoped ComplexConjugate
open Transformer.TwoBases.SelfFound
open Transformer.TwoBases.TablePrice

variable {k : Type*} [Fintype k]

/-- **Real units pay for the three waves that they have to cancel.** The numbers `root j` are the cube roots
of the volumes. -/
theorem three_mul_norm_sq_le {first second third : k → ℂ}
    (first_zero : ∑ j, conj (first j) * second j * third j = 0)
    (second_zero : ∑ j, first j * conj (second j) * third j = 0)
    (third_zero : ∑ j, first j * second j * conj (third j) = 0) {root : k → ℝ} (nonneg : ∀ j, 0 ≤ root j)
    (cube : ∀ j, root j ^ 3 = ‖first j * second j * third j‖) :
    3 * ‖∑ j, first j * second j * third j‖ ^ 2 ≤ (∑ j, root j ^ 2) ^ 3 := by
  classical
  have silent {j : k} (zero : root j = 0) : first j * second j * third j = 0 := by
    rw [← norm_eq_zero, ← cube, zero, zero_pow three_ne_zero]
  rcases isEmpty_or_nonempty k with _ | _
  · simp
  obtain ⟨one, -, one_ge⟩ := exists_max_image univ root univ_nonempty
  have volumes (j : k) : ‖conj (first j) * second j * third j‖ = root j ^ 3 ∧
      ‖first j * conj (second j) * third j‖ = root j ^ 3 ∧
      ‖first j * second j * conj (third j)‖ = root j ^ 3 := by
    simp only [cube, norm_mul, RCLike.norm_conj, and_self]
  -- With at most one unit there is nothing to cancel with.
  have alone (others : ∀ j ≠ one, root j = 0) : 3 * ‖∑ j, first j * second j * third j‖ ^ 2 ≤
      (∑ j, root j ^ 2) ^ 3 := by
    have only : root one = 0 := by
      rw [Fintype.sum_eq_single one fun j other => by
        rw [← norm_eq_zero, (volumes j).1, others j other, zero_pow three_ne_zero]] at first_zero
      have h := (volumes one).1
      rw [first_zero, norm_zero] at h
      exact pow_eq_zero_iff three_ne_zero |>.mp h.symm
    rw [sum_eq_zero fun j _ => silent (if same : j = one then same ▸ only else others j same)]
    simp only [norm_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_zero]
    positivity
  rcases (univ.erase one).eq_empty_or_nonempty with none | some
  · exact alone fun j other => by simpa [none] using mem_erase.mpr ⟨other, mem_univ j⟩
  obtain ⟨two, two_mem, two_ge⟩ := exists_max_image (univ.erase one) root some
  rcases (nonneg two).eq_or_lt with zero | positive
  · exact alone fun j other => le_antisymm
      (zero.symm ▸ two_ge j (mem_erase.mpr ⟨other, mem_univ j⟩)) (nonneg j)
  -- The two loudest units, and the rest.
  set others := (univ.erase one).erase two with others_def
  have split (value : k → ℂ) :
      ∑ j, value j = value one + value two + ∑ j ∈ others, value j := by
    rw [← add_sum_erase univ value (mem_univ one), ← add_sum_erase _ value two_mem, add_assoc]
  have split_prices : ∑ j, root j ^ 2 = root one ^ 2 + root two ^ 2 + ∑ j ∈ others, root j ^ 2 := by
    rw [← add_sum_erase univ _ (mem_univ one), ← add_sum_erase _ _ two_mem, add_assoc]
  set b := root two with b_def
  set tail := ∑ j ∈ others, root j ^ 3 with tail_def
  set rest := ∑ j ∈ others, root j ^ 2 with rest_def
  have tail_nonneg : 0 ≤ tail := sum_nonneg fun j _ => pow_nonneg (nonneg j) 3
  have rest_nonneg : 0 ≤ rest := sum_nonneg fun j _ => sq_nonneg _
  have closes {value : k → ℂ} (zero : ∑ j, value j = 0) (size : ∀ j, ‖value j‖ = root j ^ 3) :
      ‖value one + value two‖ ≤ tail := by
    rw [split, add_eq_zero_iff_eq_neg] at zero
    rw [zero, norm_neg]
    exact (norm_sum_le _ _).trans_eq (sum_congr rfl fun j _ => size j)
  have first_le := closes first_zero fun j => (volumes j).1
  have second_le := closes second_zero fun j => (volumes j).2.1
  have third_le := closes third_zero fun j => (volumes j).2.2
  have loudest : b ≤ root one := one_ge two (mem_univ two)
  have b_cube : 0 < b ^ 3 := pow_pos positive 3
  have one_pos : 0 < root one := positive.trans_le loudest
  set top := ‖first one * second one * third one + first two * second two * third two‖ with top_def
  have loses := norm_sq_two_units_le (cube one).symm (cube two).symm (pow_pos one_pos 3) b_cube first_le
    second_le third_le
  have total : ‖∑ j, first j * second j * third j‖ ≤ top + tail := by
    rw [split]
    refine (norm_add_le _ _).trans (add_le_add_right ((norm_sum_le _ _).trans_eq ?_) _)
    exact sum_congr rfl fun j _ => (cube j).symm
  -- Everything in units of the second.
  have scaled := three_mul_sq_le_cube (a := root one / b) (tail := tail / b ^ 3) (rest := rest / b ^ 2)
    (top := top / b ^ 3) ((one_le_div positive).mpr loudest) (by positivity) (by positivity) ?_ ?_ ?_
    (by positivity) ?_ ?_
  · have product := mul_le_mul_of_nonneg_left scaled (pow_pos positive 6).le
    have sum : b ^ 6 * ((root one / b) ^ 2 + 1 + rest / b ^ 2) ^ 3 = (∑ j, root j ^ 2) ^ 3 := by
      rw [split_prices]
      field_simp
    have square : b ^ 6 * (3 * (top / b ^ 3 + tail / b ^ 3) ^ 2) = 3 * (top + tail) ^ 2 := by
      field_simp
    rw [sum, square] at product
    linarith [pow_le_pow_left₀ (norm_nonneg _) total 2]
  · rw [div_le_div_iff₀ b_cube (pow_pos positive 2), tail_def, rest_def, sum_mul, sum_mul]
    refine sum_le_sum fun j member => ?_
    have le := two_ge j (mem_of_mem_erase member)
    nlinarith [mul_nonneg (mul_nonneg (sq_nonneg (root j)) (sq_nonneg b)) (sub_nonneg.mpr le)]
  · have h : tail ^ 2 ≤ rest ^ 3 := by
      have root_le : tail ≤ √rest * rest := by
        rw [tail_def, rest_def, mul_sum]
        refine sum_le_sum fun j member => ?_
        have le : root j ≤ √(∑ j ∈ others, root j ^ 2) := Real.le_sqrt_of_sq_le
          (single_le_sum (f := fun j => root j ^ 2) (fun j _ => sq_nonneg (root j)) member)
        nlinarith [mul_le_mul_of_nonneg_right le (sq_nonneg (root j))]
      calc tail ^ 2 ≤ (√rest * rest) ^ 2 := pow_le_pow_left₀ tail_nonneg root_le 2
        _ = rest ^ 3 := by rw [mul_pow, Real.sq_sqrt rest_nonneg]; ring
    rw [div_pow, div_pow, ← pow_mul, ← pow_mul]
    exact div_le_div_of_nonneg_right h (by positivity)
  · have h : root one ^ 3 - b ^ 3 ≤ tail := by
      refine le_trans ?_ first_le
      have h := norm_sub_norm_le (conj (first one) * second one * third one)
        (-(conj (first two) * second two * third two))
      rwa [norm_neg, sub_neg_eq_add, (volumes one).1, (volumes two).1] at h
    rw [div_pow, ← sub_le_iff_le_add', div_sub_one b_cube.ne']
    exact div_le_div_of_nonneg_right h b_cube.le
  · rw [div_pow, div_add_one b_cube.ne']
    refine div_le_div_of_nonneg_right ((norm_add_le _ _).trans_eq ?_) b_cube.le
    rw [← cube, ← cube]
  · have gap : (root one / b) ^ 6 + 1 - (root one / b) ^ 3 - (tail / b ^ 3) ^ 2 =
        ((root one ^ 3) ^ 2 + (b ^ 3) ^ 2 - root one ^ 3 * b ^ 3 - tail ^ 2) / b ^ 6 := by
      field_simp
    intro nonneg_gap
    rw [gap] at nonneg_gap ⊢
    have h := loses (by
      have h := mul_nonneg nonneg_gap (pow_pos positive 6).le
      rwa [div_mul_cancel₀ _ (pow_pos positive 6).ne'] at h)
    rw [← b_def] at h
    rw [div_pow top]
    refine (div_le_div_of_nonneg_right h (by positivity)).trans_eq ?_
    field_simp

/-- **A wave costs real units at least `3 ^ (1/3)` times what it costs one complex unit.** The three sums are the
waves that real units write besides the first one, and that a clock does not have. -/
theorem three_units_le {first second third : k → ℂ}
    (first_zero : ∑ j, conj (first j) * second j * third j = 0)
    (second_zero : ∑ j, first j * conj (second j) * third j = 0)
    (third_zero : ∑ j, first j * second j * conj (third j) = 0) :
    (3 : ℝ) ^ (1 / 3 : ℝ) * ‖∑ j, first j * second j * third j‖ ^ (2 / 3 : ℝ) ≤
      ∑ j, ‖first j * second j * third j‖ ^ (2 / 3 : ℝ) := by
  have h := three_mul_norm_sq_le first_zero second_zero third_zero
    (root := fun j => ‖first j * second j * third j‖ ^ (1 / 3 : ℝ)) (fun j => by positivity)
    fun j => rpow_third_cube (norm_nonneg _)
  have square (j : k) : (‖first j * second j * third j‖ ^ (1 / 3 : ℝ)) ^ 2 =
      ‖first j * second j * third j‖ ^ (2 / 3 : ℝ) := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul (norm_nonneg _)]
    norm_num
  simp only [square] at h
  refine le_of_pow_le_pow_left₀ three_ne_zero (sum_nonneg fun j _ => by positivity) ?_
  rwa [mul_pow, rpow_third_cube (by norm_num), rpow_two_thirds_cube (norm_nonneg _)]

/-- The three turned units of `TablePrice.FewWaves` cancel the three waves, and write the first one three times. They
attain the bound: `3 ^ (1/3) · 3 ^ (2/3) = 3`. -/
example : ∑ turn, thirdRoot turn * thirdRoot turn * thirdRoot turn = 3 ∧
    (3 : ℝ) ^ (1 / 3 : ℝ) * ‖∑ turn, thirdRoot turn * thirdRoot turn * thirdRoot turn‖ ^ (2 / 3 : ℝ) ≤
      ∑ turn, ‖thirdRoot turn * thirdRoot turn * thirdRoot turn‖ ^ (2 / 3 : ℝ) := by
  have root := Real.mul_self_sqrt (show (0 : ℝ) ≤ 3 by norm_num)
  refine ⟨?_, three_units_le ?_ ?_ ?_⟩ <;>
  · apply Complex.ext <;> simp [Fin.sum_univ_three, thirdRoot, Complex.mul_re, Complex.mul_im] <;> nlinarith [root]

/-- The same units for `three_mul_norm_sq_le`, all of the volume `1`. -/
example : 3 * ‖∑ turn, thirdRoot turn * thirdRoot turn * thirdRoot turn‖ ^ 2 ≤ (∑ _turn : Fin 3, (1 : ℝ) ^ 2) ^ 3 := by
  have root := Real.mul_self_sqrt (show (0 : ℝ) ≤ 3 by norm_num)
  refine three_mul_norm_sq_le ?_ ?_ ?_ (fun _ => zero_le_one) fun turn => by simp [norm_thirdRoot]
  all_goals
    apply Complex.ext <;> simp [Fin.sum_univ_three, thirdRoot, Complex.mul_re, Complex.mul_im] <;> nlinarith [root]

end Transformer.TwoBases.LeadsByDecay
