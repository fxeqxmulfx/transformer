module

public import Mathlib.Analysis.InnerProductSpace.PiL2
public import Mathlib.Analysis.Calculus.Gradient.Basic
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.Calculus.MeanValue

/-!
# Euclidean norms from coordinates, and the descent lemma on a convex set

Three facts of Euclidean space for the descent of AdamW
(`Transformer.Grokking.Protocol.AdamConvergence.Descent`):

* coordinates of absolute value at most `size` give a norm of at most `√card · size`
  (`norm_le_sqrt_card_mul`);
* a bound of every coordinate by a multiple of the coordinate of another vector is a bound of the
  norms (`norm_le_mul_norm_of_forall`);
* a function with a gradient that is `L`-Lipschitz on a convex set satisfies
  `F y ≤ F x + ⟪∇F x, y - x⟫ + L ‖y - x‖²` there (`le_add_inner_add_of_lipschitzOnWith`). The
  function need not be differentiable outside the set, which the Lyapunov function of AdamW is
  not. The mean value inequality gives the constant `L`; the usual `L / 2` needs an integral.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open scoped NNReal

variable {ι : Type*} [Fintype ι]

/-- **The norm of a vector with bounded coordinates.** -/
theorem norm_le_sqrt_card_mul {size : ℝ} (size_nonneg : 0 ≤ size) {vector : EuclideanSpace ℝ ι}
    (bounded : ∀ coordinate, |vector coordinate| ≤ size) :
    ‖vector‖ ≤ √(Fintype.card ι) * size := by
  refine le_of_sq_le_sq ?_ (by positivity)
  rw [EuclideanSpace.real_norm_sq_eq, mul_pow, Real.sq_sqrt (Nat.cast_nonneg _)]
  calc ∑ coordinate, vector coordinate ^ 2 ≤ ∑ _coordinate : ι, size ^ 2 :=
        Finset.sum_le_sum fun coordinate _ => sq_le_sq' (abs_le.1 (bounded coordinate)).1
          (abs_le.1 (bounded coordinate)).2
    _ = Fintype.card ι * size ^ 2 := by simp

/-- **Coordinatewise domination bounds the norm.** -/
theorem norm_le_mul_norm_of_forall {factor : ℝ} (factor_nonneg : 0 ≤ factor)
    {vector other : EuclideanSpace ℝ ι}
    (dominated : ∀ coordinate, |vector coordinate| ≤ factor * |other coordinate|) :
    ‖vector‖ ≤ factor * ‖other‖ := by
  refine le_of_sq_le_sq ?_ (by positivity)
  rw [EuclideanSpace.real_norm_sq_eq, mul_pow, EuclideanSpace.real_norm_sq_eq, Finset.mul_sum]
  refine Finset.sum_le_sum fun coordinate _ => ?_
  rw [← sq_abs, ← sq_abs (other coordinate), ← mul_pow]
  exact pow_le_pow_left₀ (abs_nonneg _) (dominated coordinate) 2

/-- **The descent lemma on a convex set**, for a gradient given on the set only. -/
theorem le_add_inner_add_of_lipschitzOnWith {space : Type*} [NormedAddCommGroup space]
    [InnerProductSpace ℝ space] [CompleteSpace space] {energy : space → ℝ}
    {field : space → space} {region : Set space} (convex : Convex ℝ region)
    (smooth : ∀ point ∈ region, HasGradientAt energy (field point) point) {smoothness : ℝ≥0}
    (lipschitz : LipschitzOnWith smoothness field region) {first second : space}
    (first_mem : first ∈ region) (second_mem : second ∈ region) :
    energy second ≤ energy first + inner ℝ (field first) (second - first) +
      smoothness * ‖second - first‖ ^ 2 := by
  have inside : segment ℝ first second ⊆ region := convex.segment_subset first_mem second_mem
  have linear := Convex.norm_image_sub_le_of_norm_hasFDerivWithin_le'
    (φ := InnerProductSpace.toDual ℝ space (field first))
    (C := smoothness * ‖second - first‖)
    (fun point member => (smooth point (inside member)).hasFDerivAt.hasFDerivWithinAt)
    (fun point member => by
      rw [← map_sub, LinearIsometryEquiv.norm_map]
      refine (lipschitz.norm_sub_le (inside member) first_mem).trans ?_
      exact mul_le_mul_of_nonneg_left (norm_sub_le_of_mem_segment member) smoothness.coe_nonneg)
    (convex_segment first second) (left_mem_segment ℝ first second)
    (right_mem_segment ℝ first second)
  have upper := (le_abs_self _).trans ((Real.norm_eq_abs _).symm.trans_le linear)
  rw [InnerProductSpace.toDual_apply_apply] at upper
  nlinarith

/-! The witnesses: the vectors `(1, 1)` and `(2, 2)`, and `x² / 2` on the line. -/

example := norm_le_sqrt_card_mul (size := 1) zero_le_one
  (vector := (WithLp.toLp 2 1 : EuclideanSpace ℝ (Fin 2))) fun _ => by simp

example := norm_le_mul_norm_of_forall (factor := 1 / 2) (by norm_num)
  (vector := (WithLp.toLp 2 1 : EuclideanSpace ℝ (Fin 2)))
  (other := (WithLp.toLp 2 2 : EuclideanSpace ℝ (Fin 2))) fun _ => by simp

example (first second : ℝ) := le_add_inner_add_of_lipschitzOnWith convex_univ
  (energy := fun point : ℝ => point ^ 2 / 2) (field := id)
  (fun point _ => HasDerivAt.hasGradientAt' (by simpa using (hasDerivAt_pow 2 point).div_const 2))
  LipschitzWith.id.lipschitzOnWith (Set.mem_univ first) (Set.mem_univ second)

end Transformer.Grokking.Protocol.AdamConvergence
