module

public import Transformer.TwoBases.HiddenPairs.FewHidden

/-!
# The largest margin on the seen pairs answers the hidden ones

Source: `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*: "the largest margin
over the other pairs is `γ*`, and every network that reaches it gives the hidden pair the margin `γ*`.
For more pairs: there are `δ > 0` and `p₀` such that the same holds for every prime `p ≥ p₀` and every
hidden set with at most `δ p` pairs in each row, each column and each answer." There the units add
their two inputs and square, the weights are real, and the largest margin is
`√(2/27) / (√p (p - 1))`. Here the units multiply, the weights are complex, the score is the real
part, and the size is `cost`, which like the README's norm to the third power counts a unit scaled by
`t` as `t³`.

* `margin_mul_le_cost`: if the seen pairs carry balanced and steady weights, none of them negative, a
  layer that leads by `margin` at every seen pair costs at least `margin · √|G| (|G| - 1)`. So for
  such a set of seen pairs no margin at cost `1` is above `1 / (√|G| (|G| - 1))`. The condition on the
  set is needed: with a whole row hidden, the clock without its constant character and without the
  weights that read this row still leads by `1` on every seen pair, and costs `(|G| - 1) ^ (3/2)`.
* `lead_eq_of_largest_margin` (in `MarginClock`): **if the weights of the seen pairs are positive, a
  layer that reaches this leads by exactly this margin at every pair and over every wrong candidate,
  the hidden pairs included.**
* `lead_eq_of_few_hidden` (in `EvenClock`): this holds when at most a tenth of each row, column and
  answer is hidden: the README's second statement for these units, with `δ = 1/10` and no `p₀`.

`EvenClock` also has the clock that reaches it.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open scoped ComplexConjugate
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] {k : Type*} [Fintype k]

/-- By how much the right answer of the pair `(x, y)` leads the candidate. -/
def lead (left right out : k → G → ℂ) (x y candidate : G) : ℝ :=
  (unitScores left right out x y (x + y) - unitScores left right out x y candidate).re

variable [Fintype G] {seen : Finset (G × G)} {weight : G → G → ℝ} {spread margin : ℝ}
  {left right out : k → G → ℂ}

/-- What a unit writes, less its mean over the candidates. The mean moves no lead. -/
noncomputable def centred (function : G → ℂ) : G → ℂ := without function 0

lemma centred_apply (function : G → ℂ) (z : G) :
    Fintype.card G * centred function z = ∑ q, (function z - function q) := by
  have card_ne := card_complex_ne_zero (G := G)
  simp only [centred, without, waveSum, AddChar.zero_apply, map_one, mul_one, sum_sub_distrib,
    sum_const, card_univ, nsmul_eq_mul]
  field_simp

lemma size_centred_sq (function : G → ℂ) : size (centred function) ^ 2 =
    size function ^ 2 - ‖waveSum function 0‖ ^ 2 / Fintype.card G := size_sq_without function 0

lemma size_centred_le (function : G → ℂ) : size (centred function) ≤ size function := by
  refine le_of_sq_le_sq ?_ (zero_le_size function)
  rw [size_centred_sq]
  linarith [show 0 ≤ ‖waveSum function 0‖ ^ 2 / Fintype.card G by positivity]

/-- A function that keeps its size without its mean has the mean `0`. -/
lemma centred_eq_of_size_le {function : G → ℂ} (kept : size function ≤ size (centred function)) :
    centred function = function := by
  have card_pos : (0 : ℝ) < Fintype.card G := Nat.cast_pos.mpr Fintype.card_pos
  have squares := pow_le_pow_left₀ (zero_le_size _) kept 2
  rw [size_centred_sq] at squares
  have none : ‖waveSum function 0‖ ^ 2 / Fintype.card G = 0 := le_antisymm (by linarith) (by positivity)
  have zero : waveSum function 0 = 0 := by
    simpa [card_pos.ne'] using none
  funext z
  simp [centred, without, zero]

/-- The leads of a layer, weighted and added, are what its units give with the weighted labels. -/
lemma sum_weight_mul_lead (weight : G → G → ℝ) (left right out : k → G → ℂ) :
    ∑ x, ∑ y, weight x y * ∑ q, lead left right out x y q =
      Fintype.card G *
        (∑ j, weightedPairing weight (left j) (right j) (centred (out j))).re := by
  have complex : ∑ x, ∑ y, (weight x y : ℂ) * ∑ q,
      (unitScores left right out x y (x + y) - unitScores left right out x y q) =
        Fintype.card G * ∑ j, weightedPairing weight (left j) (right j) (centred (out j)) := by
    simp only [weightedPairing]
    rw [sum_comm (s := (univ : Finset k)), mul_sum]
    refine sum_congr rfl fun x _ => ?_
    rw [sum_comm (s := (univ : Finset k)), mul_sum]
    refine sum_congr rfl fun y _ => ?_
    have unit (j : k) : (Fintype.card G : ℂ) * ((weight x y : ℂ) *
        (left j x * right j y * centred (out j) (x + y))) =
          weight x y * (left j x * right j y * ∑ q, (out j (x + y) - out j q)) := by
      rw [← centred_apply]
      ring
    rw [mul_sum (univ : Finset k), sum_congr rfl fun j _ => unit j, ← mul_sum]
    congr 1
    simp only [unitScores, ← sum_sub_distrib, ← mul_sub]
    rw [sum_comm]
    exact sum_congr rfl fun j _ => (mul_sum _ _ _).symm
  have real := congrArg Complex.re complex
  rw [← Complex.ofReal_natCast, Complex.re_ofReal_mul] at real
  rw [← real, Complex.re_sum]
  refine sum_congr rfl fun x _ => ?_
  rw [Complex.re_sum]
  refine sum_congr rfl fun y _ => ?_
  rw [Complex.re_ofReal_mul, Complex.re_sum]
  rfl

variable [DecidableEq G]

/-- The weighted leads of the seen pairs are at least the margin times `|G|² (|G| - 1)`. -/
lemma le_sum_weight_mul_lead (balanced : Balanced seen weight) (nonneg : ∀ x y, 0 ≤ weight x y)
    (leads : ∀ x y, (x, y) ∈ seen → ∀ q, q ≠ x + y → margin ≤ lead left right out x y q) :
    margin * ((Fintype.card G : ℝ) ^ 2 * (Fintype.card G - 1)) ≤
      ∑ x, ∑ y, weight x y * ∑ q, lead left right out x y q := by
  have pair (x y : G) : weight x y * (margin * (Fintype.card G - 1)) ≤
      weight x y * ∑ q, lead left right out x y q := by
    by_cases mem : (x, y) ∈ seen
    · refine mul_le_mul_of_nonneg_left ?_ (nonneg x y)
      rw [← add_sum_erase univ _ (mem_univ (x + y)), show lead left right out x y (x + y) = 0 by
        simp [lead], zero_add]
      have bound := card_nsmul_le_sum (univ.erase (x + y)) _ margin fun q outside =>
        leads x y mem q (ne_of_mem_erase outside)
      rw [card_erase_of_mem (mem_univ _), card_univ, nsmul_eq_mul,
        Nat.cast_sub Fintype.card_pos, Nat.cast_one] at bound
      linarith
    · simp [balanced.hidden x y mem]
  refine le_trans (le_of_eq ?_) (sum_le_sum fun x _ => sum_le_sum fun y _ => pair x y)
  simp only [← sum_mul, balanced.sum]
  ring

omit [DecidableEq G] in
/-- What the units give with the weighted labels is at most `√|G|` times the cost. -/
lemma re_sum_le_cost (balanced : Balanced seen weight) (spread_nonneg : 0 ≤ spread)
    (small : spread ^ 2 + 2 * spread ≤ 1) (steady : Steady spread weight)
    (left right out : k → G → ℂ) :
    (∑ j, weightedPairing weight (left j) (right j) (centred (out j))).re ≤
      √(Fintype.card G) * cost left right out := by
  refine (Complex.re_le_norm _).trans ((norm_sum_le _ _).trans ?_)
  rw [cost, mul_sum]
  refine sum_le_sum fun j _ => (norm_weightedPairing_le balanced spread_nonneg small steady _ _
    _).trans ?_
  have := mul_nonneg (zero_le_size (left j)) (zero_le_size (right j))
  gcongr
  exact size_centred_le (out j)

/-- **No margin on the seen pairs is larger than with every pair seen**: a layer that leads by
`margin` at every seen pair costs at least `margin · √|G| (|G| - 1)`. -/
theorem margin_mul_le_cost (balanced : Balanced seen weight) (nonneg : ∀ x y, 0 ≤ weight x y)
    (spread_nonneg : 0 ≤ spread) (small : spread ^ 2 + 2 * spread ≤ 1)
    (steady : Steady spread weight)
    (leads : ∀ x y, (x, y) ∈ seen → ∀ q, q ≠ x + y → margin ≤ lead left right out x y q) :
    margin * (√(Fintype.card G) * (Fintype.card G - 1)) ≤ cost left right out := by
  have card_pos : (0 : ℝ) < Fintype.card G := Nat.cast_pos.mpr Fintype.card_pos
  have root_pos := Real.sqrt_pos.mpr card_pos
  have below := le_sum_weight_mul_lead balanced nonneg leads
  rw [sum_weight_mul_lead] at below
  have above := re_sum_le_cost balanced spread_nonneg small steady left right out
  refine le_of_mul_le_mul_left ?_ (mul_pos card_pos root_pos)
  have root := Real.mul_self_sqrt card_pos.le
  calc Fintype.card G * √(Fintype.card G) *
        (margin * (√(Fintype.card G) * (Fintype.card G - 1)))
      = margin * ((Fintype.card G : ℝ) ^ 2 * (Fintype.card G - 1)) := by
        linear_combination Fintype.card G * margin * (Fintype.card G - 1) * root
    _ ≤ _ := below.trans (mul_le_mul_of_nonneg_left above card_pos.le)
    _ = _ := by ring

end Transformer.TwoBases.HiddenPairs
