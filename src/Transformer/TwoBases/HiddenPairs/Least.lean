module

public import Transformer.TwoBases.HiddenPairs.Direction

/-!
# The least layer for the seen pairs answers the hidden ones

Source: `experiments/hidden_pair_margin/README.md`, § *Question* and § *The theorem to aim at*:
"The exact statement first. For `p ≥ 7` and one hidden pair, the largest margin over the other pairs
is `γ*`, and every network that reaches it gives the hidden pair the margin `γ*`. For more pairs:
there are `δ > 0` and `p₀` such that the same holds for every prime `p ≥ p₀` and every hidden set with
at most `δ p` pairs in each row, each column and each answer." The README asks for the network of
Morwani et al. with the square as activation and for the largest margin. Here the units multiply
three complex functions, and among the layers that reproduce the labels of the seen pairs the one of
least `cost` is looked for.

* `le_cost_of_fitsSeen`: for a set of seen pairs with balanced and steady weights, every layer that
  fits the seen pairs costs at least `|G| ^ (3/2)`, as much as if every pair were seen
  (`SelfFound.least_size`).
* `fitsLabels_of_least_cost`: a layer that fits the seen pairs at this cost has one character in
  each unit and reproduces the labels of every pair, the hidden ones included.

**What it promises.** Which pairs may be hidden is a condition on the hidden set alone: weights on
the seen pairs with equal sums in every row, column and answer, near enough to `1` in one of these
directions. Then nothing of the hidden pairs has to be told: the seen ones and the least size are
enough. **What it does not.** It does not say that training finds the least layer, nor anything of a
layer near the least; it is about one operation, with `x` given; and the units, the complex weights
and the cost are those of `SelfFound` and not of Capri-Milli.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open scoped ComplexConjugate
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {seen : Finset (G × G)}
  {weight : G → G → ℝ} {spread : ℝ} {k : Type*} [Fintype k] {left right out : k → G → ℂ}

/-- The units of a layer that fits the seen pairs, paired with their weighted labels, give `|G|²`
together, because the weights do. -/
lemma sum_weightedPairing (balanced : Balanced seen weight)
    (fits : FitsSeen seen left right out) :
    ∑ j, weightedPairing weight (left j) (right j) (out j) = (Fintype.card G : ℂ) ^ 2 := by
  calc ∑ j, weightedPairing weight (left j) (right j) (out j)
      = ∑ x, ∑ y, (weight x y : ℂ) * unitScores left right out x y (x + y) := by
        simp only [weightedPairing, unitScores, mul_sum]
        rw [sum_comm]
        exact sum_congr rfl fun x _ => sum_comm
    _ = ∑ x, ∑ y, (weight x y : ℂ) := by
        refine sum_congr rfl fun x _ => sum_congr rfl fun y _ => ?_
        by_cases mem : (x, y) ∈ seen
        · simp [fits x y mem]
        · simp [balanced.hidden x y mem]
    _ = _ := by exact_mod_cast balanced.sum

omit [DecidableEq G] in
/-- `√|G|` times `|G| ^ (3/2)` is `|G|²`. -/
lemma sqrt_mul_rpow : √(Fintype.card G : ℝ) * (Fintype.card G : ℝ) ^ (3 / 2 : ℝ) =
    (Fintype.card G : ℝ) ^ 2 := by
  have card_pos : (0 : ℝ) < Fintype.card G := Nat.cast_pos.mpr Fintype.card_pos
  rw [Real.sqrt_eq_rpow, ← Real.rpow_add card_pos, ← Real.rpow_natCast]
  norm_num

/-- **The seen pairs cost as much as all pairs**: with balanced and steady weights on the seen pairs
every layer that fits them costs at least `|G| ^ (3/2)`. -/
theorem le_cost_of_fitsSeen (balanced : Balanced seen weight) (spread_nonneg : 0 ≤ spread)
    (small : spread ^ 2 + 2 * spread ≤ 1) (steady : Steady spread weight)
    (fits : FitsSeen seen left right out) :
    (Fintype.card G : ℝ) ^ (3 / 2 : ℝ) ≤ cost left right out := by
  have card_pos : (0 : ℝ) < Fintype.card G := Nat.cast_pos.mpr Fintype.card_pos
  refine le_of_mul_le_mul_left ?_ (Real.sqrt_pos.mpr card_pos)
  have total := norm_sum_le univ fun j => weightedPairing weight (left j) (right j) (out j)
  rw [sum_weightedPairing balanced fits, norm_pow, Complex.norm_natCast] at total
  rw [sqrt_mul_rpow, cost, mul_sum]
  exact total.trans (sum_le_sum fun j _ =>
    norm_weightedPairing_le balanced spread_nonneg small steady _ _ _)

/-- **At the least cost each unit is one character**: a layer that fits the seen pairs at the cost
`|G| ^ (3/2)` has in every unit that is not zero a single character. -/
theorem exists_character_of_least_cost (balanced : Balanced seen weight)
    (spread_nonneg : 0 ≤ spread) (small : spread ^ 2 + 2 * spread < 1)
    (steady : Steady spread weight) (fits : FitsSeen seen left right out)
    (least : cost left right out ≤ (Fintype.card G : ℝ) ^ (3 / 2 : ℝ)) (j : k)
    (nonzero : size (left j) * size (right j) * size (out j) ≠ 0) : ∃ character : AddChar G ℂ,
      (∃ scale ≠ 0, ∀ x, left j x = scale * character x) ∧
      (∃ scale ≠ 0, ∀ x, right j x = scale * character x) ∧
      ∃ scale ≠ 0, ∀ x, out j x = scale * conj (character x) := by
  have unit_le := fun j => norm_weightedPairing_le balanced spread_nonneg small.le steady (left j)
    (right j) (out j)
  have total := norm_sum_le univ fun j => weightedPairing weight (left j) (right j) (out j)
  rw [sum_weightedPairing balanced fits, norm_pow, Complex.norm_natCast, ← sqrt_mul_rpow] at total
  have same : ∑ j, ‖weightedPairing weight (left j) (right j) (out j)‖ =
      ∑ j, √(Fintype.card G : ℝ) * (size (left j) * size (right j) * size (out j)) := by
    refine le_antisymm (sum_le_sum fun j _ => unit_le j) ?_
    rw [← mul_sum]
    exact (mul_le_mul_of_nonneg_left least (Real.sqrt_nonneg _)).trans total
  have attained := (sum_eq_sum_iff_of_le fun j _ => unit_le j).mp same j (mem_univ j)
  exact exists_character_of_weightedPairing_eq balanced spread_nonneg small steady
    (size_ne_zero.mp (left_ne_zero_of_mul (left_ne_zero_of_mul nonzero)))
    (size_ne_zero.mp (right_ne_zero_of_mul (left_ne_zero_of_mul nonzero)))
    (size_ne_zero.mp (right_ne_zero_of_mul nonzero)) attained.ge

omit [AddCommGroup G] [DecidableEq G] in
/-- A unit of which one function is zero gives nothing to any score. -/
lemma product_eq_zero_of_size {first second third : G → ℂ}
    (zero : size first * size second * size third = 0) (x y z : G) :
    first x * second y * third z = 0 := by
  have vanish {function : G → ℂ} (none : size function = 0) : function = 0 :=
    not_ne_iff.mp (mt size_ne_zero.mpr (not_ne_iff.mpr none))
  rcases mul_eq_zero.mp zero with both | none
  · rcases mul_eq_zero.mp both with none | none <;> simp [vanish none]
  · simp [vanish none]

omit [Fintype G] [DecidableEq G] in
/-- When every unit is zero somewhere or a single character, the scores see the distance of the
candidate from the answer and nothing else. -/
lemma unitScores_of_characters [Finite G]
    (single : ∀ j, (∀ x y z, left j x * right j y * out j z = 0) ∨ ∃ character : AddChar G ℂ,
      (∃ scale ≠ 0, ∀ x, left j x = scale * character x) ∧
      (∃ scale ≠ 0, ∀ x, right j x = scale * character x) ∧
      ∃ scale ≠ 0, ∀ x, out j x = scale * conj (character x)) (x y z x' y' : G) :
    unitScores left right out x y z = unitScores left right out x' y' (z - (x + y) + (x' + y')) := by
  refine sum_congr rfl fun j _ => ?_
  rcases single j with zero | ⟨character, ⟨first, -, left_eq⟩, ⟨second, -, right_eq⟩, third, -, out_eq⟩
  · rw [zero, zero]
  · have move (x y z : G) : character x * character y * conj (character z) =
        character (x + y - z) := by
      rw [sub_eq_add_neg, AddChar.map_add_eq_mul, AddChar.map_add_eq_mul, AddChar.map_neg_eq_conj]
    calc left j x * right j y * out j z
        = first * second * third * (character x * character y * conj (character z)) := by
          rw [left_eq, right_eq, out_eq]; ring
      _ = first * second * third * (character x' * character y' *
            conj (character (z - (x + y) + (x' + y')))) := by
          rw [move, move]
          congr 2
          abel
      _ = _ := by rw [left_eq, right_eq, out_eq]; ring

/-- **The least layer for the seen pairs answers the hidden ones.** If the seen pairs carry balanced
weights that are steady with `spread < √2 - 1`, a layer that fits them at the cost `|G| ^ (3/2)`, and
none costs less, reproduces the labels of all pairs. -/
theorem fitsLabels_of_least_cost (balanced : Balanced seen weight) (spread_nonneg : 0 ≤ spread)
    (small : spread ^ 2 + 2 * spread < 1) (steady : Steady spread weight)
    (fits : FitsSeen seen left right out)
    (least : cost left right out ≤ (Fintype.card G : ℝ) ^ (3 / 2 : ℝ)) :
    FitsLabels left right out := by
  intro x y z
  obtain ⟨y', mem⟩ := balanced.exists_seen 0
  have single : ∀ j, (∀ x y z, left j x * right j y * out j z = 0) ∨ ∃ character : AddChar G ℂ,
      (∃ scale ≠ 0, ∀ x, left j x = scale * character x) ∧
      (∃ scale ≠ 0, ∀ x, right j x = scale * character x) ∧
      ∃ scale ≠ 0, ∀ x, out j x = scale * conj (character x) := by
    intro j
    by_cases nonzero : size (left j) * size (right j) * size (out j) = 0
    · exact .inl (product_eq_zero_of_size nonzero)
    · exact .inr (exists_character_of_least_cost balanced spread_nonneg small steady fits least j
        nonzero)
  rw [unitScores_of_characters single x y z 0 y', fits 0 y' mem]
  simp only [add_eq_right, sub_eq_zero]

end Transformer.TwoBases.HiddenPairs
