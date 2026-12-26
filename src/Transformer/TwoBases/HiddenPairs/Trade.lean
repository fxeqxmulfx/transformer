module

public import Transformer.TwoBases.HiddenPairs.DisturbedPairing
public import Transformer.TwoBases.HiddenPairs.Least
public import Transformer.TwoBases.HiddenPairs.Lines

/-!
# What a layer scores at one hidden pair, read from the seen ones

Source: the argument for `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, for
product units, carried from the least layer to layers near it.

A `Trade` for a hidden pair is `1` there, `0` at the other hidden pairs, and adds up to `0` on every row,
column and answer. The clock's scores at `x + y + shift` are the same at every pair, so with a trade they
add up to `0`. Hence for any layer the traded scores add up to its `error` at the hidden pair and errors
at seen pairs (`sum_disturbed`).

`misfit` is the sum of the squared errors of the seen pairs, the loss of the seen questions. `NearLeast`
bounds the errors of the seen pairs by it and draws the conclusion.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {seen : Finset (G × G)}
  {weight trade : G → G → ℝ} {spread reach : ℝ} {k : Type*} [Fintype k]

/-- Numbers with which the seen pairs stand in for one hidden pair. -/
structure Trade (seen : Finset (G × G)) (pair : G × G) (trade : G → G → ℝ) : Prop extends
    ZeroSums trade where
  /-- The pair itself has the number `1`. -/
  one : trade pair.1 pair.2 = 1
  /-- The other hidden pairs do not take part. -/
  hidden : ∀ x y, (x, y) ∉ seen → (x, y) ≠ pair → trade x y = 0

omit [Fintype G] in
/-- The score of a candidate less its label. -/
def error (left right out : k → G → ℂ) (x y candidate : G) : ℂ :=
  unitScores left right out x y candidate - if candidate = x + y then 1 else 0

/-- The squared errors of the seen pairs, over all candidates. -/
noncomputable def misfit (seen : Finset (G × G)) (left right out : k → G → ℂ) : ℝ :=
  ∑ pair ∈ seen, ∑ candidate, ‖error left right out pair.1 pair.2 candidate‖ ^ 2

lemma misfit_nonneg (seen : Finset (G × G)) (left right out : k → G → ℂ) :
    0 ≤ misfit seen left right out := by
  unfold misfit
  positivity

/-- A layer that fits the seen pairs has no misfit. -/
lemma misfit_eq_zero {left right out : k → G → ℂ} (fits : FitsSeen seen left right out) :
    misfit seen left right out = 0 :=
  sum_eq_zero fun pair mem => sum_eq_zero fun candidate _ => by
    rw [error, fits pair.1 pair.2 mem, sub_self, norm_zero, zero_pow two_ne_zero]

/-- One error at a seen pair is at most the root of the misfit. -/
lemma norm_error_le_sqrt_misfit (left right out : k → G → ℂ)
    {pair : G × G} (mem : pair ∈ seen) (candidate : G) :
    ‖error left right out pair.1 pair.2 candidate‖ ≤ √(misfit seen left right out) := by
  refine Real.le_sqrt_of_sq_le ?_
  refine (single_le_sum (f := fun z => ‖error left right out pair.1 pair.2 z‖ ^ 2)
    (fun _ _ => sq_nonneg _) (mem_univ candidate)).trans ?_
  exact single_le_sum (f := fun pair : G × G => ∑ z, ‖error left right out pair.1 pair.2 z‖ ^ 2)
    (fun _ _ => sum_nonneg fun _ _ => sq_nonneg _) mem

omit [DecidableEq G] in
/-- The units paired with weighted labels on moved candidates give the weighted scores there. -/
lemma sum_weightedPairing_moved (weight : G → G → ℝ) (left right out : k → G → ℂ) (shift : G) :
    ∑ j, weightedPairing weight (left j) (right j) (fun z => out j (z + shift)) =
      ∑ pair : G × G, (weight pair.1 pair.2 : ℂ) *
        unitScores left right out pair.1 pair.2 (pair.1 + pair.2 + shift) := by
  simp only [weightedPairing, unitScores, mul_sum]
  rw [Fintype.sum_prod_type, sum_comm]
  exact sum_congr rfl fun x _ => sum_comm

/-- The part of the seen pairs in the disturbed sum. -/
noncomputable def seenPart (seen : Finset (G × G)) (weight trade : G → G → ℝ) (scale : ℂ)
    (left right out : k → G → ℂ) (shift : G) : ℂ :=
  ∑ pair ∈ seen, (weight pair.1 pair.2 : ℂ) *
      error left right out pair.1 pair.2 (pair.1 + pair.2) +
    scale * ∑ pair ∈ seen, (trade pair.1 pair.2 : ℂ) *
      error left right out pair.1 pair.2 (pair.1 + pair.2 + shift)

/-- **What the units give together**: `|G|²`, the error at the hidden pair, and errors at seen
pairs. -/
theorem sum_disturbed {pair : G × G} (balanced : Balanced seen weight)
    (traded : Trade seen pair trade) (outside : pair ∉ seen) (scale : ℂ) (left right out : k → G → ℂ)
    (shift : G) :
    ∑ j, (weightedPairing weight (left j) (right j) (out j) +
        scale * weightedPairing trade (left j) (right j) fun z => out j (z + shift)) =
      (Fintype.card G : ℂ) ^ 2 +
        scale * error left right out pair.1 pair.2 (pair.1 + pair.2 + shift) +
          seenPart seen weight trade scale left right out shift := by
  have score (x y z : G) : unitScores left right out x y z =
      (if z = x + y then 1 else 0) + error left right out x y z := by rw [error]; ring
  have plain := sum_weightedPairing_moved weight left right out 0
  simp only [add_zero] at plain
  have whole : ∑ index : G × G, (weight index.1 index.2 : ℂ) = (Fintype.card G : ℂ) ^ 2 := by
    rw [Fintype.sum_prod_type]
    exact_mod_cast balanced.sum
  have none : ∑ index : G × G, (trade index.1 index.2 : ℂ) = 0 := by
    rw [Fintype.sum_prod_type]
    exact_mod_cast sum_eq_zero fun x _ => traded.row x
  rw [sum_add_distrib, ← mul_sum, plain, sum_weightedPairing_moved]
  simp only [score, ite_true, add_eq_left, mul_add, sum_add_distrib, ← sum_mul, mul_one, whole, none,
    zero_mul, zero_add]
  have first : ∑ index : G × G, (weight index.1 index.2 : ℂ) *
      error left right out index.1 index.2 (index.1 + index.2) = ∑ index ∈ seen,
        (weight index.1 index.2 : ℂ) * error left right out index.1 index.2 (index.1 + index.2) :=
    (sum_subset (subset_univ seen) fun index _ out_of => by
      rw [balanced.hidden _ _ out_of, Complex.ofReal_zero, zero_mul]).symm
  have second : ∑ index : G × G, (trade index.1 index.2 : ℂ) *
      error left right out index.1 index.2 (index.1 + index.2 + shift) =
        error left right out pair.1 pair.2 (pair.1 + pair.2 + shift) + ∑ index ∈ seen,
          (trade index.1 index.2 : ℂ) *
            error left right out index.1 index.2 (index.1 + index.2 + shift) := by
    have insert_sum := sum_insert (f := fun index : G × G => (trade index.1 index.2 : ℂ) *
      error left right out index.1 index.2 (index.1 + index.2 + shift)) outside
    rw [traded.one, Complex.ofReal_one, one_mul] at insert_sum
    rw [← insert_sum]
    refine (sum_subset (subset_univ _) fun index _ out_of => ?_).symm
    rw [mem_insert, not_or] at out_of
    rw [traded.hidden _ _ out_of.2 out_of.1, Complex.ofReal_zero, zero_mul]
  rw [first, second, seenPart]
  ring

end Transformer.TwoBases.HiddenPairs
