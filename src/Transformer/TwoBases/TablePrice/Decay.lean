module

public import Transformer.TwoBases.SelfFound.SizeDecay
public import Transformer.TwoBases.TablePrice.Defs
public import Mathlib.Analysis.MeanInequalitiesPow

/-!
# The least weight decay of a layer with given scores of its units

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E. The weight decay adds the
squares of all weights. For a layer of product units with sizes `left`, `right`, `out` it is least,
at the same scores, when the three are equal in each unit, and then it is
`3 ∑ (left · right · out) ^ (2/3)`. This is not the price, and it favours few loud units.

* `Layer.rootSum_le_decay`: so every layer pays at least that.
* `Layer.exists_balanced`: and some layer with the same scores and the same kind of units pays no
  more.
* `Layer.price_rpow_le_rootSum`: that sum is at least the price to the power `2/3`.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound

/-- The cube of a power `2/3` is the square. -/
lemma rpow_two_thirds_cube {value : ℝ} (nonneg : 0 ≤ value) :
    (value ^ (2 / 3 : ℝ)) ^ 3 = value ^ 2 := by
  rw [← Real.rpow_natCast, ← Real.rpow_mul nonneg,
    show (2 / 3 : ℝ) * (3 : ℕ) = (2 : ℕ) by norm_num, Real.rpow_natCast]

namespace Layer

variable {G : Type*} [Fintype G]

/-- The product of the three sizes of a unit. -/
noncomputable def unitPrice (layer : Layer G) (j : Fin layer.width) : ℝ :=
  size (layer.left j) * size (layer.right j) * size (layer.out j)

lemma unitPrice_nonneg (layer : Layer G) (j : Fin layer.width) : 0 ≤ layer.unitPrice j :=
  mul_nonneg (mul_nonneg (zero_le_size _) (zero_le_size _)) (zero_le_size _)

/-- The sum over the units of the products of the sizes to the power `2/3`. -/
noncomputable def rootSum (layer : Layer G) : ℝ := ∑ j, layer.unitPrice j ^ (2 / 3 : ℝ)

/-- **The weight decay is at least three times that sum.** -/
theorem rootSum_le_decay (layer : Layer G) : 3 * layer.rootSum ≤ layer.decay := by
  rw [rootSum, decay, weightDecay, mul_sum]
  refine sum_le_sum fun j _ => ?_
  have mean := mul_le_mean_cube (sq_nonneg (size (layer.left j)))
    (sq_nonneg (size (layer.right j))) (sq_nonneg (size (layer.out j)))
  have power : (layer.unitPrice j ^ (2 / 3 : ℝ)) ^ 3 = size (layer.left j) ^ 2 *
      size (layer.right j) ^ 2 * size (layer.out j) ^ 2 := by
    rw [rpow_two_thirds_cube (layer.unitPrice_nonneg j), unitPrice]
    ring
  rw [← power] at mean
  linarith [le_of_pow_le_pow_left₀ three_ne_zero (by positivity) mean]

/-- The price is at most the sum of the roots, to the power `3/2`. -/
lemma price_rpow_le_rootSum (layer : Layer G) : layer.price ^ (2 / 3 : ℝ) ≤ layer.rootSum :=
  Real.rpow_sum_le_sum_rpow univ (fun j _ => layer.unitPrice_nonneg j) (by norm_num) (by norm_num)

omit [Fintype G] in
lemma smul_size [Fintype G] (factor : ℝ) (nonneg : 0 ≤ factor) (function : G → ℂ) :
    size (fun x => (factor : ℂ) * function x) = factor * size function := by
  simp only [size, norm_mul, Complex.norm_real, Real.norm_eq_abs, mul_pow, sq_abs, ← mul_sum]
  rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq nonneg]

/-- What a function of a unit is multiplied by, for all three to have the same size. -/
noncomputable def evenFactor (layer : Layer G) (j : Fin layer.width) (own : ℝ) : ℝ :=
  layer.unitPrice j ^ (1 / 3 : ℝ) / own

/-- The layer with the same units and equal sizes in each. -/
noncomputable def even (layer : Layer G) : Layer G where
  width := layer.width
  left j x := layer.evenFactor j (size (layer.left j)) * layer.left j x
  right j x := layer.evenFactor j (size (layer.right j)) * layer.right j x
  out j x := layer.evenFactor j (size (layer.out j)) * layer.out j x

lemma evenFactor_nonneg (layer : Layer G) (j : Fin layer.width) {own : ℝ} (nonneg : 0 ≤ own) :
    0 ≤ layer.evenFactor j own :=
  div_nonneg (Real.rpow_nonneg (layer.unitPrice_nonneg j) _) nonneg

lemma cube_root_unitPrice (layer : Layer G) (j : Fin layer.width) :
    (layer.unitPrice j ^ (1 / 3 : ℝ)) ^ 3 = layer.unitPrice j :=
  rpow_third_cube (layer.unitPrice_nonneg j)

lemma scores_even (layer : Layer G) (first second answer : G) :
    layer.even.scores first second answer = layer.scores first second answer := by
  refine sum_congr (s₁ := (univ : Finset (Fin layer.width))) rfl fun j _ => ?_
  change _ * layer.left j first * (_ * layer.right j second) * (_ * layer.out j answer) = _
  by_cases zero : layer.unitPrice j = 0
  · have none : layer.left j first * layer.right j second * layer.out j answer = 0 := by
      rcases mul_eq_zero.mp zero with h | h
      · rcases mul_eq_zero.mp h with h | h <;>
          simp [not_not.mp (size_ne_zero.not.mp (not_not.mpr h))]
      · simp [not_not.mp (size_ne_zero.not.mp (not_not.mpr h))]
    rw [none]
    linear_combination (layer.evenFactor j (size (layer.left j)) : ℂ) *
      layer.evenFactor j (size (layer.right j)) * layer.evenFactor j (size (layer.out j)) * none
  · have one : layer.evenFactor j (size (layer.left j)) *
        layer.evenFactor j (size (layer.right j)) *
          layer.evenFactor j (size (layer.out j)) = 1 := by
      have cube := layer.cube_root_unitPrice j
      calc _ = (layer.unitPrice j ^ (1 / 3 : ℝ)) ^ 3 / layer.unitPrice j := by
            simp only [evenFactor, unitPrice]
            ring
        _ = 1 := by rw [cube, div_self zero]
    have cast : (layer.evenFactor j (size (layer.left j)) : ℂ) *
        layer.evenFactor j (size (layer.right j)) *
          layer.evenFactor j (size (layer.out j)) = 1 := by
      exact_mod_cast one
    linear_combination layer.left j first * layer.right j second * layer.out j answer * cast

/-- **Equal sizes in each unit attain the bound.** -/
theorem decay_even (layer : Layer G) : layer.even.decay ≤ 3 * layer.rootSum := by
  rw [rootSum, decay, weightDecay, mul_sum]
  refine sum_le_sum fun j _ => ?_
  have square : ∀ function : G → ℂ,
      size (fun x => (layer.evenFactor j (size function) : ℂ) * function x) ^ 2 ≤
        layer.unitPrice j ^ (2 / 3 : ℝ) := fun function => by
    rw [smul_size _ (layer.evenFactor_nonneg j (zero_le_size function))]
    change (layer.unitPrice j ^ (1 / 3 : ℝ) / size function * size function) ^ 2 ≤ _
    calc _ ≤ (layer.unitPrice j ^ (1 / 3 : ℝ)) ^ 2 := by
          refine pow_le_pow_left₀ (mul_nonneg (div_nonneg (Real.rpow_nonneg
            (layer.unitPrice_nonneg j) _) (zero_le_size _)) (zero_le_size _)) ?_ 2
          rcases eq_or_ne (size function) 0 with zero | nonzero
          · rw [zero, mul_zero]
            exact Real.rpow_nonneg (layer.unitPrice_nonneg j) _
          · rw [div_mul_cancel₀ _ nonzero]
      _ = _ := by
          rw [← Real.rpow_natCast, ← Real.rpow_mul (layer.unitPrice_nonneg j)]
          norm_num
  have h := add_le_add (add_le_add (square (layer.left j)) (square (layer.right j)))
    (square (layer.out j))
  exact h.trans_eq (by ring)

lemma rootSum_ofUnits {k : Type*} [Fintype k] (left right out : k → G → ℂ) :
    (Layer.ofUnits left right out).rootSum =
      ∑ j, (size (left j) * size (right j) * size (out j)) ^ (2 / 3 : ℝ) :=
  Equiv.sum_comp (Fintype.equivFin k).symm fun j =>
    (size (left j) * size (right j) * size (out j)) ^ (2 / 3 : ℝ)

/-- **A layer can have its scores at a weight decay of three times the sum of the roots.** The layer
that does keeps the units, so that one that reads one pair still does and real weights stay real.
It is the least for these units (`rootSum_le_decay`) and not for the scores. -/
theorem exists_balanced (layer : Layer G) : ∃ other : Layer G,
    (∀ x c q, other.scores x c q = layer.scores x c q) ∧ (layer.ReadsOnePair → other.ReadsOnePair) ∧
      (layer.IsReal → other.IsReal) ∧ other.decay = 3 * layer.rootSum := by
  refine ⟨layer.even, layer.scores_even, fun table j => ?_, fun real j x => ?_,
    le_antisymm layer.decay_even ?_⟩
  · obtain ⟨pair, first, second⟩ := table j
    exact ⟨pair, fun x other => by simp [even, first x other],
      fun c other => by simp [even, second c other]⟩
  · obtain ⟨first, second, third⟩ := real j x
    simp [even, first, second, third]
  · refine le_trans (le_of_eq ?_) layer.even.rootSum_le_decay
    congr 1
    refine sum_congr rfl fun j _ => ?_
    congr 1
    change _ = size (fun x => (_ : ℂ) * layer.left j x) *
      size (fun x => (_ : ℂ) * layer.right j x) * size (fun x => (_ : ℂ) * layer.out j x)
    rw [smul_size _ (layer.evenFactor_nonneg j (zero_le_size _)),
      smul_size _ (layer.evenFactor_nonneg j (zero_le_size _)),
      smul_size _ (layer.evenFactor_nonneg j (zero_le_size _))]
    by_cases zero : layer.unitPrice j = 0
    · simp [evenFactor, zero]
    · have inputs := left_ne_zero_of_mul zero
      simp only [evenFactor]
      rw [div_mul_cancel₀ _ (left_ne_zero_of_mul inputs),
        div_mul_cancel₀ _ (right_ne_zero_of_mul inputs),
        div_mul_cancel₀ _ (right_ne_zero_of_mul zero)]
      linear_combination -layer.cube_root_unitPrice j

end Layer

end Transformer.TwoBases.TablePrice
