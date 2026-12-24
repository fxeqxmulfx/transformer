module

public import Transformer.CapriMilli.V3.Basic

/-!
# How far the parts of a block of Capri-Milli v3 move two rows apart

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`: the RMSNorm of a write,
its matrices, and the activation `f(x) = c tanh(x / c) σ(x)`. The bounds are not in the source.

`rowDistance` is the Euclidean distance of two rows. It grows by at most

* `1 / √(n(u) n(v))` under RMSNorm, where `n(u) = √(ε + mean square of u)` is the number that `u` is
  divided by (`rowDistance_rmsNorm_sq_le`), so at most `1 / √(ε + floor)` on the rows of mean square
  at least `floor` (`rowDistance_rmsNorm_le`). With `floor = 0` this is `1 / √ε < 317` for every
  two rows;
* the operator norm of a matrix (`rowDistance_dense_le`), itself at most the root of the sum of the
  squared entries (`matrixSize_le`).

The activation is in `SpreadActivation.lean`.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Landscape.Neural (dense meanSquare meanSquare_nonneg rmsNorm rmsNorm_radicand_pos)
open scoped RealInnerProductSpace

variable {input output : Type*} [Fintype input] [Fintype output]

/-- The Euclidean distance of two rows. -/
noncomputable def rowDistance (first second : input → ℝ) : ℝ :=
  ‖WithLp.toLp 2 first - WithLp.toLp 2 second‖

theorem rowDistance_nonneg (first second : input → ℝ) : 0 ≤ rowDistance first second :=
  norm_nonneg _

theorem rowDistance_self (row : input → ℝ) : rowDistance row row = 0 := by
  rw [rowDistance, sub_self, norm_zero]

theorem rowDistance_comm (first second : input → ℝ) :
    rowDistance first second = rowDistance second first := norm_sub_rev _ _

theorem rowDistance_sq (first second : input → ℝ) :
    rowDistance first second ^ 2 = ∑ channel, (first channel - second channel) ^ 2 := by
  rw [rowDistance, ← WithLp.toLp_sub, EuclideanSpace.real_norm_sq_eq]
  rfl

theorem rowDistance_triangle (first second third : input → ℝ) :
    rowDistance first third ≤ rowDistance first second + rowDistance second third :=
  norm_sub_le_norm_sub_add_norm_sub _ _ _

/-- Adding rows adds distances. -/
theorem rowDistance_add_le (first second firstWrite secondWrite : input → ℝ) (scale : ℝ) :
    rowDistance (fun channel => first channel + scale * firstWrite channel)
        (fun channel => second channel + scale * secondWrite channel) ≤
      rowDistance first second + |scale| * rowDistance firstWrite secondWrite := by
  have split : WithLp.toLp 2 (fun channel => first channel + scale * firstWrite channel) -
      WithLp.toLp 2 (fun channel => second channel + scale * secondWrite channel) =
        (WithLp.toLp 2 first - WithLp.toLp 2 second) +
          scale • (WithLp.toLp 2 firstWrite - WithLp.toLp 2 secondWrite) := by
    ext channel
    simp only [PiLp.sub_apply, PiLp.add_apply, PiLp.smul_apply, smul_eq_mul]
    ring
  rw [rowDistance, split]
  exact (norm_add_le _ _).trans_eq (by rw [norm_smul, Real.norm_eq_abs]; rfl)

/-- **RMSNorm divides the squared distance of two rows by the product of their two divisors.** With
`n(u) = √(ε + mean square of u)`, the distance of `u / n(u)` and `v / n(v)` is at most the distance
of `u` and `v` divided by the root of `n(u) n(v)`. -/
theorem rowDistance_rmsNorm_sq_le {epsilon : ℝ} (epsilon_pos : 0 < epsilon)
    (first second : input → ℝ) :
    rowDistance (rmsNorm epsilon first) (rmsNorm epsilon second) ^ 2 ≤
      rowDistance first second ^ 2 /
        (√(epsilon + meanSquare first) * √(epsilon + meanSquare second)) := by
  set firstRoot := √(epsilon + meanSquare first) with firstRoot_eq
  set secondRoot := √(epsilon + meanSquare second) with secondRoot_eq
  have firstRoot_pos : 0 < firstRoot := Real.sqrt_pos.2 (rmsNorm_radicand_pos epsilon_pos first)
  have secondRoot_pos : 0 < secondRoot := Real.sqrt_pos.2 (rmsNorm_radicand_pos epsilon_pos second)
  have size (row : input → ℝ) : ∑ channel, row channel ^ 2 =
      Fintype.card input * (√(epsilon + meanSquare row) ^ 2 - epsilon) := by
    rw [Real.sq_sqrt (rmsNorm_radicand_pos epsilon_pos row).le, add_sub_cancel_left, meanSquare]
    rcases isEmpty_or_nonempty input with empty | nonempty
    · simp
    · rw [mul_div_cancel₀ _ (by exact_mod_cast Fintype.card_ne_zero)]
  have before : ∑ channel, (first channel - second channel) ^ 2 =
      ∑ channel, first channel ^ 2 + ∑ channel, second channel ^ 2 -
        2 * ∑ channel, first channel * second channel := by
    rw [Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun channel _ => by ring
  have after : ∑ channel, (rmsNorm epsilon first channel - rmsNorm epsilon second channel) ^ 2 =
      (∑ channel, first channel ^ 2) / firstRoot ^ 2 +
        (∑ channel, second channel ^ 2) / secondRoot ^ 2 -
          2 * (∑ channel, first channel * second channel) / (firstRoot * secondRoot) := by
    rw [Finset.mul_sum, Finset.sum_div, Finset.sum_div, Finset.sum_div, ← Finset.sum_add_distrib,
      ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun channel _ => ?_
    simp only [rmsNorm, ← firstRoot_eq, ← secondRoot_eq]
    field_simp
    ring
  rw [rowDistance_sq, rowDistance_sq, before, after, size first, size second, ← firstRoot_eq,
    ← secondRoot_eq, ← sub_nonneg]
  have gain : 0 ≤ Fintype.card input * (firstRoot - secondRoot) ^ 2 *
      (1 + epsilon / (firstRoot * secondRoot)) / (firstRoot * secondRoot) := by positivity
  refine gain.trans_eq ?_
  field_simp
  ring

/-- **On rows of mean square at least `floor`, RMSNorm stretches distances by at most
`1 / √(ε + floor)`.** -/
theorem rowDistance_rmsNorm_le {epsilon floor : ℝ} (epsilon_pos : 0 < epsilon)
    (floor_nonneg : 0 ≤ floor) {first second : input → ℝ} (first_large : floor ≤ meanSquare first)
    (second_large : floor ≤ meanSquare second) :
    rowDistance (rmsNorm epsilon first) (rmsNorm epsilon second) ≤
      rowDistance first second / √(epsilon + floor) := by
  have root_pos : 0 < √(epsilon + floor) := Real.sqrt_pos.2 (by linarith)
  refine le_of_sq_le_sq ?_ (by have := rowDistance_nonneg first second; positivity)
  refine (rowDistance_rmsNorm_sq_le epsilon_pos first second).trans ?_
  rw [div_pow, pow_two √(epsilon + floor)]
  refine div_le_div_of_nonneg_left (sq_nonneg _) (by positivity) ?_
  exact mul_le_mul (Real.sqrt_le_sqrt (by linarith)) (Real.sqrt_le_sqrt (by linarith)) root_pos.le
    (Real.sqrt_nonneg _)

/-- A matrix of the network, inputs first, as a linear map of Euclidean spaces. -/
noncomputable def denseMap (matrix : input → output → ℝ) :
    EuclideanSpace ℝ input →L[ℝ] EuclideanSpace ℝ output :=
  LinearMap.toContinuousLinearMap
    { toFun := fun row => WithLp.toLp 2 (dense matrix row)
      map_add' := fun first second => by
        ext channel
        simp [dense, add_mul, Finset.sum_add_distrib]
      map_smul' := fun scale row => by
        ext channel
        simp [dense, mul_assoc, Finset.mul_sum] }

/-- The operator norm of a matrix: the largest factor by which it stretches a row. -/
noncomputable def matrixSize (matrix : input → output → ℝ) : ℝ := ‖denseMap matrix‖

theorem matrixSize_nonneg (matrix : input → output → ℝ) : 0 ≤ matrixSize matrix := norm_nonneg _

/-- **A matrix stretches distances by at most its operator norm.** -/
theorem rowDistance_dense_le (matrix : input → output → ℝ) (first second : input → ℝ) :
    rowDistance (dense matrix first) (dense matrix second) ≤
      matrixSize matrix * rowDistance first second := by
  have linear := (denseMap matrix).map_sub (WithLp.toLp 2 first) (WithLp.toLp 2 second)
  exact (congrArg norm linear).symm.trans_le ((denseMap matrix).le_opNorm _)

/-- **The operator norm is at most the root of the sum of the squared entries**, which is read off
the weights. -/
theorem matrixSize_le (matrix : input → output → ℝ) :
    matrixSize matrix ≤ √(∑ channel, ∑ unit, matrix channel unit ^ 2) := by
  refine ContinuousLinearMap.opNorm_le_bound _ (Real.sqrt_nonneg _) fun row => ?_
  refine le_of_sq_le_sq ?_ (by positivity)
  rw [mul_pow, Real.sq_sqrt (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _),
    EuclideanSpace.real_norm_sq_eq, EuclideanSpace.real_norm_sq_eq, Finset.sum_comm, mul_comm,
    Finset.mul_sum]
  exact Finset.sum_le_sum fun unit _ => Finset.sum_mul_sq_le_sq_mul_sq _ _ _

/-! The witness: two rows with entries `1` and `2`, whose mean squares are at least `1`. -/

example := rowDistance_rmsNorm_sq_le rowEps_pos (fun _ : Fin 2 => 1) fun _ => 2

example := rowDistance_rmsNorm_le rowEps_pos zero_le_one (first := fun _ : Fin 2 => 1)
  (second := fun _ => 2) (by norm_num [meanSquare]) (by norm_num [meanSquare])

end Transformer.CapriMilli.V3
