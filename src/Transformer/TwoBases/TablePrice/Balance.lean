module

public import Transformer.TwoBases.TablePrice.Certificate
public import Mathlib.LinearAlgebra.FiniteDimensional.Basic

/-!
# Balancing the weights when few pairs are hidden

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E; a tool of `FewHidden.lean`. The
hidden pairs get the weight `0`, and what they lack goes to the seen pairs of their three lines, the
pairs with the same `x`, the same `c` or the same answer.

* `balance`: a function of the pairs less its means over the three lines, with the total mean twice
  back. It is balanced (`isBalanced_balance`).
* `abs_smooth_le`: what is added to a function that lives on the hidden pairs is at most `10 / 97`
  of its largest value, if every line has at most `2 |G| / 97` hidden pairs.
* `exists_balance_eq`: so some function on the hidden pairs, of values at most `97 / 87`, has the
  balance `-1` at all of them.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset

variable {G : Type*} [AddCommGroup G] [Fintype G]

/-- What balancing adds to a function of the pairs. -/
noncomputable def smooth (function : G × G → ℝ) (pair : G × G) : ℝ :=
  2 * (∑ x, ∑ c, function (x, c)) / (Fintype.card G : ℝ) ^ 2 -
    (∑ c, function (pair.1, c) + ∑ x, function (x, pair.2) +
      ∑ x, function (x, pair.1 + pair.2 - x)) / Fintype.card G

/-- A function of the pairs, balanced over the three lines. -/
noncomputable def balance (function : G × G → ℝ) (pair : G × G) : ℝ :=
  function pair + smooth function pair

/-- The sums over the pairs with one answer sum to the total. -/
lemma sum_sum_diagonal (function : G × G → ℝ) :
    ∑ answer, ∑ x, function (x, answer - x) = ∑ x, ∑ c, function (x, c) := by
  rw [Finset.sum_comm]
  refine sum_congr rfl fun x _ => ?_
  exact Equiv.sum_comp (Equiv.subRight x) fun c => function (x, c)

lemma isBalanced_balance (function : G × G → ℝ) : IsBalanced (balance function) := by
  have card_ne : (Fintype.card G : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have columns : ∑ c, ∑ x, function (x, c) = ∑ x, ∑ c, function (x, c) := Finset.sum_comm
  have shifted : ∀ shift : G, ∑ x, ∑ y, function (y, x + shift - y) =
      ∑ x, ∑ c, function (x, c) := fun shift =>
    (Equiv.sum_comp (Equiv.addRight shift) fun answer => ∑ y, function (y, answer - y)).trans
      (sum_sum_diagonal function)
  refine ⟨fun c => ?_, fun x => ?_, fun answer => ?_⟩
  · simp only [balance, smooth, sum_add_distrib, sum_sub_distrib, ← sum_div, sum_const, card_univ,
      nsmul_eq_mul, shifted c]
    field_simp
    ring
  · have shifted_left : ∑ c, ∑ y, function (y, x + c - y) = ∑ x, ∑ c, function (x, c) := by
      simpa only [add_comm x] using shifted x
    simp only [balance, smooth, sum_add_distrib, sum_sub_distrib, ← sum_div, sum_const, card_univ,
      nsmul_eq_mul, shifted_left, columns]
    field_simp
    ring
  · have mirrored : ∑ x, ∑ y, function (y, answer - x) = ∑ x, ∑ c, function (x, c) :=
      (Equiv.sum_comp (Equiv.subLeft answer) fun c => ∑ y, function (y, c)).trans columns
    simp only [balance, smooth, sum_add_distrib, sum_sub_distrib, ← sum_div, sum_const, card_univ,
      nsmul_eq_mul, add_sub_cancel, mirrored]
    field_simp
    ring

variable [DecidableEq G]

/-- **Few pairs are hidden on every line**: at most `most` of the pairs with one `x`, of those with
one `c`, and of those with one answer. -/
def FewHidden (seen : Finset (G × G)) (most : ℕ) : Prop :=
  (∀ x, #{c | (x, c) ∉ seen} ≤ most) ∧ (∀ c, #{x | (x, c) ∉ seen} ≤ most) ∧
    ∀ answer, #{x | (x, answer - x) ∉ seen} ≤ most

variable {seen : Finset (G × G)} {most : ℕ}

/-- A sum over a line of a function that lives on the hidden pairs. -/
lemma abs_sum_line_le {function : G × G → ℝ} {value : ℝ} (lives : ∀ pair ∈ seen, function pair = 0)
    (le : ∀ pair, |function pair| ≤ value) (line : G → G × G)
    (few : #{x | line x ∉ seen} ≤ most) : |∑ x, function (line x)| ≤ most * value := by
  have reads : ∑ x, function (line x) = ∑ x with line x ∉ seen, function (line x) :=
    (sum_filter_of_ne (p := fun x => line x ∉ seen) fun x _ nonzero member =>
      nonzero (lives _ member)).symm
  rw [reads]
  calc _ ≤ ∑ x with line x ∉ seen, |function (line x)| := abs_sum_le_sum_abs _ _
    _ ≤ #{x | line x ∉ seen} • value := sum_le_card_nsmul _ _ _ fun x _ => le _
    _ ≤ most * value := by
        rw [nsmul_eq_mul]
        exact mul_le_mul_of_nonneg_right (by exact_mod_cast few) ((abs_nonneg _).trans (le 0))

/-- **What balancing adds is small**: at most `10 / 97` of the largest value. -/
lemma abs_smooth_le {function : G × G → ℝ} {value : ℝ} (few : FewHidden seen most)
    (spread : 97 * most ≤ 2 * Fintype.card G) (lives : ∀ pair ∈ seen, function pair = 0)
    (le : ∀ pair, |function pair| ≤ value) (pair : G × G) :
    |smooth function pair| ≤ 10 / 97 * value := by
  have card_pos : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  have value_nonneg : 0 ≤ value := (abs_nonneg _).trans (le 0)
  have row := fun x => abs_sum_line_le lives le (fun c => (x, c)) (few.1 x)
  have column := abs_sum_line_le lives le (fun x => (x, pair.2)) (few.2.1 _)
  have diagonal := abs_sum_line_le lives le (fun x => (x, pair.1 + pair.2 - x)) (few.2.2 _)
  have total : |∑ x, ∑ c, function (x, c)| ≤ Fintype.card G * (most * value) :=
    (abs_sum_le_sum_abs _ _).trans ((sum_le_card_nsmul _ _ _ fun x _ => row x).trans_eq (by
      rw [nsmul_eq_mul, card_univ]))
  have share : (most : ℝ) / Fintype.card G ≤ 2 / 97 := by
    rw [div_le_div_iff₀ card_pos (by norm_num), mul_comm]
    exact_mod_cast spread
  have lines : |∑ c, function (pair.1, c) + ∑ x, function (x, pair.2) +
      ∑ x, function (x, pair.1 + pair.2 - x)| ≤ 3 * (most * value) :=
    (abs_add_three _ _ _).trans (by linarith [row pair.1])
  calc |smooth function pair|
      ≤ |2 * (∑ x, ∑ c, function (x, c)) / (Fintype.card G : ℝ) ^ 2| +
        |(∑ c, function (pair.1, c) + ∑ x, function (x, pair.2) +
          ∑ x, function (x, pair.1 + pair.2 - x)) / Fintype.card G| := abs_sub _ _
    _ ≤ 2 * (Fintype.card G * (most * value)) / (Fintype.card G : ℝ) ^ 2 +
        3 * (most * value) / Fintype.card G := by
        rw [abs_div, abs_div, abs_mul, abs_of_pos card_pos, abs_two,
          abs_of_pos (pow_pos card_pos 2)]
        gcongr
    _ = 5 * (most / Fintype.card G) * value := by
        field_simp
        ring
    _ ≤ 5 * (2 / 97) * value := by gcongr
    _ = _ := by ring

/-- A function on the hidden pairs, as one on all pairs. -/
def extend (values : {pair // pair ∉ seen} → ℝ) (pair : G × G) : ℝ :=
  if hidden : pair ∉ seen then values ⟨pair, hidden⟩ else 0

/-- **Some function on the hidden pairs has the balance `-1` at each of them**, and its values are
at most `97 / 87`. -/
theorem exists_balance_eq (few : FewHidden seen most) (spread : 97 * most ≤ 2 * Fintype.card G) :
    ∃ function : G × G → ℝ, (∀ pair ∈ seen, function pair = 0) ∧
      (∀ pair, |function pair| ≤ 97 / 87) ∧ ∀ pair ∉ seen, balance function pair = -1 := by
  set solve : ({pair // pair ∉ seen} → ℝ) →ₗ[ℝ] ({pair // pair ∉ seen} → ℝ) :=
    { toFun := fun values pair => balance (extend values) pair
      map_add' := fun first second => by
        have add : ∀ pair, extend (first + second) pair = extend first pair + extend second pair :=
          fun pair => by
            unfold extend
            split_ifs <;> simp
        ext pair
        simp only [balance, smooth, add, sum_add_distrib, Pi.add_apply]
        ring
      map_smul' := fun factor values => by
        have scale : ∀ pair, extend (factor • values) pair = factor * extend values pair :=
          fun pair => by
            unfold extend
            split_ifs <;> simp
        ext pair
        simp only [balance, smooth, scale, ← mul_sum, Pi.smul_apply, smul_eq_mul,
          RingHom.id_apply]
        ring } with solve_def
  have lives : ∀ values : {pair // pair ∉ seen} → ℝ, ∀ pair ∈ seen, extend values pair = 0 :=
    fun values pair member => dite_eq_right (not_not.mpr member)
  -- the largest value is at most `97 / 87` of the largest balance
  have bounded : ∀ (values : {pair // pair ∉ seen} → ℝ) (most_balance : ℝ), 0 ≤ most_balance →
      (∀ pair, |solve values pair| ≤ most_balance) →
        ∀ pair, |extend values pair| ≤ 97 / 87 * most_balance :=
    fun values most_balance balance_nonneg le pair => by
      obtain ⟨largest, is_largest⟩ := Finite.exists_max fun pair => |extend values pair|
      refine (is_largest pair).trans ?_
      by_cases member : largest ∈ seen
      · rw [lives values largest member, abs_zero]
        positivity
      · have here := le ⟨largest, member⟩
        have added := abs_smooth_le few spread (lives values) is_largest largest
        have cut : extend values largest =
            solve values ⟨largest, member⟩ - smooth (extend values) largest := by
          simp [solve_def, balance]
        have h := abs_sub (solve values ⟨largest, member⟩) (smooth (extend values) largest)
        rw [← cut] at h
        linarith
  have injective : Function.Injective solve := by
    rw [← LinearMap.ker_eq_bot, LinearMap.ker_eq_bot']
    intro values zero
    ext pair
    have h := bounded values 0 le_rfl (fun pair => by simp [zero]) pair
    rw [mul_zero, abs_nonpos_iff, extend, dite_eq_left pair.2] at h
    exact h
  obtain ⟨values, solved⟩ := LinearMap.injective_iff_surjective.mp injective fun _ => -1
  refine ⟨extend values, lives values, fun pair => ?_, fun pair hidden => ?_⟩
  · simpa using bounded values 1 zero_le_one (fun pair => by simp [solved]) pair
  · exact congrFun solved ⟨pair, hidden⟩

/-- With no pair hidden there is nothing to balance. -/
example := exists_balance_eq (seen := (univ : Finset (ZMod 5 × ZMod 5))) (most := 0)
  ⟨fun _ => by simp, fun _ => by simp, fun _ => by simp⟩ (by simp)

end Transformer.TwoBases.TablePrice
