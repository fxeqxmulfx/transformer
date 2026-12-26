module

public import Transformer.TwoBases.SelfFound.SizeLeast

/-!
# A layer that is shown only some of the pairs

Source: `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, and
`experiments/capri_milli_mixed/README.md`, § *Pairs `(x, c)` held out whole*. A pair is `(x, c)`,
with `x = a / b` and the answer `x + c`; here it is a pair of elements of a finite abelian group
`G`, `ZMod 97` in the experiments. A pair is seen with the scores of all its candidates or not at
all. The layer is that of `SelfFound`: any number of units, each of which multiplies a function of
`x`, a function of `c` and a function of the candidate.

* `FitsSeen`: the scores are the labels at every seen pair. Nothing is asked of a hidden one.
* `cost`: the size of a layer, the sum over the units of the product of the three sizes. It is at
  most a third of the sum of their cubes (`cost_le_sum_cubes`), and equal to it when the three sizes
  of each unit agree. The cube root of that sum of cubes is the norm `L_{2,3}` of the README, up to
  the way it joins the three functions of a unit.
* `Balanced`: weights on the seen pairs that give every row, every column and every answer the same
  total, `|G|`. A row has one `x`, a column one `c`, an answer one `x + c`.
* `Steady`: in one of these three directions the weights are near `1` on every line, in the mean
  square. A hidden pair has weight `0`, so few pairs of a line may be hidden.
* `weightedPairing`: a unit paired with the table of the labels, each pair counted by its weight.

`Balanced` and `Steady` are conditions on the set of hidden pairs alone. `FewHidden` and
`HiddenLine` show sets that satisfy them.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] {k : Type*} [Fintype k]

/-- The scores of the layer are the labels at every seen pair: `1` at the right answer and `0` at
every other candidate. -/
def FitsSeen [DecidableEq G] (seen : Finset (G × G)) (left right out : k → G → ℂ) : Prop :=
  ∀ first second, (first, second) ∈ seen → ∀ answer,
    unitScores left right out first second answer = if answer = first + second then 1 else 0

/-- The size of a layer: the sum over its units of the product of the three sizes. -/
noncomputable def cost (left right out : k → G → ℂ) : ℝ :=
  ∑ j, size (left j) * size (right j) * size (out j)

/-- A unit paired with the table of the labels, the pair `(x, c)` counted `weight x c` times. -/
def weightedPairing (weight : G → G → ℝ) (left right out : G → ℂ) : ℂ :=
  ∑ x, ∑ y, (weight x y : ℂ) * (left x * right y * out (x + y))

/-- Weights that vanish on the hidden pairs and give every row, every column and every answer the
total `|G|`. When all pairs are seen the constant `1` does this. -/
structure Balanced (seen : Finset (G × G)) (weight : G → G → ℝ) : Prop where
  /-- A hidden pair has no weight. -/
  hidden : ∀ x y, (x, y) ∉ seen → weight x y = 0
  /-- The pairs with the first input `x`. -/
  row : ∀ x, ∑ y, weight x y = Fintype.card G
  /-- The pairs with the second input `y`. -/
  column : ∀ y, ∑ x, weight x y = Fintype.card G
  /-- The pairs with the answer `z`. -/
  answer : ∀ z, ∑ x, weight x (z - x) = Fintype.card G

/-- In one of the three directions, the answers, the columns or the rows, the squared distances of
the weights from `1` add up to at most `spread² · |G|` on every line. -/
def Steady (spread : ℝ) (weight : G → G → ℝ) : Prop :=
  (∀ z, ∑ x, (weight x (z - x) - 1) ^ 2 ≤ spread ^ 2 * Fintype.card G) ∨
    (∀ y, ∑ x, (weight x y - 1) ^ 2 ≤ spread ^ 2 * Fintype.card G) ∨
    ∀ x, ∑ y, (weight x y - 1) ^ 2 ≤ spread ^ 2 * Fintype.card G

omit [AddCommGroup G] in
/-- The cost is at most a third of the sum of the cubes of all sizes. -/
theorem cost_le_sum_cubes (left right out : k → G → ℂ) : cost left right out ≤
    (∑ j, (size (left j) ^ 3 + size (right j) ^ 3 + size (out j) ^ 3)) / 3 := by
  rw [cost, sum_div]
  refine sum_le_sum fun j _ => ?_
  have left_nonneg := zero_le_size (left j)
  have right_nonneg := zero_le_size (right j)
  have out_nonneg := zero_le_size (out j)
  nlinarith [mul_nonneg (add_nonneg (add_nonneg left_nonneg right_nonneg) out_nonneg)
    (add_nonneg (add_nonneg (sq_nonneg (size (left j) - size (right j)))
    (sq_nonneg (size (right j) - size (out j))))
    (sq_nonneg (size (left j) - size (out j))))]

/-- With every pair seen the constant weight is balanced, and it is steady with no spread. -/
theorem balanced_one : Balanced (univ : Finset (G × G)) fun _ _ => 1 where
  hidden x y outside := absurd (mem_univ _) outside
  row _ := by simp
  column _ := by simp
  answer _ := by simp

theorem steady_one : Steady (G := G) 0 fun _ _ => 1 := .inl fun _ => by simp

omit [Fintype G] in
/-- A layer that fits the labels of all pairs fits those that are seen. -/
theorem fitsSeen_of_fitsLabels [DecidableEq G] {left right out : k → G → ℂ}
    (fits : FitsLabels left right out) (seen : Finset (G × G)) : FitsSeen seen left right out :=
  fun first second _ answer => fits first second answer

/-- One unit of three ones on the group of one element. -/
example : FitsSeen (univ : Finset (ZMod 1 × ZMod 1)) (fun _ : Fin 1 => 1) (fun _ => 1)
    fun _ => 1 :=
  fitsSeen_of_fitsLabels (fun x y z => by simp [unitScores, Subsingleton.elim z (x + y)]) _

section Sums

variable {seen : Finset (G × G)} {weight : G → G → ℝ}

/-- All weights together are `|G|²`. -/
theorem Balanced.sum (balanced : Balanced seen weight) :
    ∑ x, ∑ y, weight x y = (Fintype.card G : ℝ) ^ 2 := by
  simp only [balanced.row, sum_const, card_univ, nsmul_eq_mul]
  ring

example : ∑ _x : ZMod 5, ∑ _y : ZMod 5, (1 : ℝ) = (Fintype.card (ZMod 5) : ℝ) ^ 2 :=
  Balanced.sum (weight := fun _ _ => 1) balanced_one

/-- With balanced weights every row has a seen pair. -/
theorem Balanced.exists_seen (balanced : Balanced seen weight) (x : G) : ∃ y, (x, y) ∈ seen := by
  by_contra! none
  have total := balanced.row x
  rw [sum_eq_zero fun y _ => balanced.hidden x y (none y)] at total
  exact Fintype.card_ne_zero (α := G) (by exact_mod_cast total.symm)

example : ∃ y, ((3 : ZMod 5), y) ∈ (univ : Finset (ZMod 5 × ZMod 5)) := balanced_one.exists_seen 3

end Sums

end Transformer.TwoBases.HiddenPairs
