module

public import Transformer.TwoBases.TableAtRest.CrossLayer
public import Transformer.TwoBases.TableAtRest.RealWaves

/-!
# The turned table, and the units that are left of it

Source: `experiments/capri_milli_convergence/task.md`, *What is known*, 2 and 3. When both rotations
of `crossLayer` have the real waves for rows, most of the units read nothing of `c`: a wave has no
overlap with a shift of another. Those units can be taken away.

* `kept`: the units that write the wave they read of `x` or the opposite one, at most `2 |G|` of
  them (`card_kept_le`).
* `faded`: the turned table with all other units shrunk by a factor.
* `scores_faded`, `squares_faded_le`: shrinking them does not change the scores and lowers the
  squares.
* `squares_left_le`: without them the squares are at most `inner² |G|² + 2 |G| (inner² + outer²)`.
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Finset

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]

/-- The units whose answer has the name of the wave that they read of `x`, or of the opposite one. -/
noncomputable def kept (names : G ≃ AddChar G ℂ) : Finset (G × G) :=
  univ.image (fun j => (j, 0)) ∪ univ.image fun j => (j, names.symm (-names j) - j)

lemma card_kept_le (names : G ≃ AddChar G ℂ) : #(kept names) ≤ 2 * Fintype.card G := by
  refine (card_union_le _ _).trans ?_
  have first := card_image_le (s := univ) (f := fun j : G => (j, (0 : G)))
  have second := card_image_le (s := univ) (f := fun j : G => (j, names.symm (-names j) - j))
  rw [card_univ] at first second
  omega

lemma mem_kept (names : G ≃ AddChar G ℂ) (unit : G × G) : unit ∈ kept names ↔
    names (unit.1 + unit.2) = names unit.1 ∨ names (unit.1 + unit.2) = -names unit.1 := by
  rw [kept, mem_union, mem_image, mem_image]
  refine or_congr ⟨?_, fun same => ⟨unit.1, mem_univ _, ?_⟩⟩
    ⟨?_, fun same => ⟨unit.1, mem_univ _, ?_⟩⟩
  · rintro ⟨j, -, rfl⟩
    simp
  · have zero : unit.2 = 0 := by simpa using names.injective same
    exact Prod.ext rfl zero.symm
  · rintro ⟨j, -, rfl⟩
    simp
  · refine Prod.ext rfl ?_
    change names.symm (-names unit.1) - unit.1 = unit.2
    rw [← same, names.symm_apply_apply, add_sub_cancel_left]

/-- The real waves as rows, each with a sign. -/
def IsSignedWaves (names : G ≃ AddChar G ℂ) (matrix : Matrix G G ℝ) : Prop :=
  matrix.transpose * matrix = 1 ∧ ∃ sign : G → ℝ, ∀ j x, matrix j x = sign j * waveMatrix names j x

variable {names : G ≃ AddChar G ℂ} {matrix : Matrix G G ℝ}

/-- **The other units read nothing of the second number.** -/
lemma right_eq_zero (waves : IsSignedWaves names matrix) {unit : G × G} (other : unit ∉ kept names)
    (c : G) : ∑ y, matrix (unit.1 + unit.2) y * matrix unit.1 (y - c) = 0 := by
  obtain ⟨-, sign, value⟩ := waves
  rw [mem_kept, not_or] at other
  have none := sum_realWave_shift other.1 other.2 c
  have term : ∀ y, matrix (unit.1 + unit.2) y * matrix unit.1 (y - c) =
      sign (unit.1 + unit.2) * sign unit.1 / (√(Fintype.card G) * √(Fintype.card G)) *
        (realWave (names (unit.1 + unit.2)) y * realWave (names unit.1) (y - c)) := fun y => by
    rw [value, value, waveMatrix, Matrix.of_apply, Matrix.of_apply]
    ring
  rw [sum_congr rfl fun y _ => term y, ← mul_sum, none, mul_zero]

/-- The turned table with the units that are not kept multiplied by a factor. -/
noncomputable def faded (names : G ≃ AddChar G ℂ) (matrix : Matrix G G ℝ) (inner outer factor : ℝ) :
    Weights (G × G) G :=
  (fun unit x => (if unit ∈ kept names then 1 else factor) *
      (crossLayer inner outer matrix matrix).1 unit x,
    fun unit x => (if unit ∈ kept names then 1 else factor) *
      (crossLayer inner outer matrix matrix).2.1 unit x,
    fun unit x => (if unit ∈ kept names then 1 else factor) *
      (crossLayer inner outer matrix matrix).2.2 unit x)

lemma faded_one (inner outer : ℝ) :
    faded names matrix inner outer 1 = crossLayer inner outer matrix matrix := by
  refine Prod.ext ?_ (Prod.ext ?_ ?_) <;> ext unit x <;> simp [faded]

lemma scores_faded (waves : IsSignedWaves names matrix) (inner outer factor : ℝ) :
    layerScores (faded names matrix inner outer factor) =
      layerScores (crossLayer inner outer matrix matrix) := by
  ext x c q
  refine sum_congr rfl fun unit _ => ?_
  by_cases member : unit ∈ kept names
  · simp [faded, unitProduct, member]
  · have none := right_eq_zero waves member c
    simp [faded, unitProduct, crossLayer, none]

lemma squares_faded_le (inner outer : ℝ) {factor : ℝ} (low : 0 ≤ factor) (high : factor ≤ 1) :
    layerSquares (faded names matrix inner outer factor) ≤
      layerSquares (crossLayer inner outer matrix matrix) := by
  refine sum_le_sum fun unit _ => sum_le_sum fun x _ => ?_
  simp only [faded, mul_pow, ← mul_add]
  refine mul_le_of_le_one_left (by positivity) ?_
  split_ifs
  · norm_num
  · exact pow_le_one₀ low high

/-- **What is left costs little.** -/
lemma squares_left_le (waves : IsSignedWaves names matrix) (inner outer : ℝ) :
    layerSquares (faded names matrix inner outer 0) ≤
      inner ^ 2 * (Fintype.card G : ℝ) ^ 2 + 2 * Fintype.card G * (inner ^ 2 + outer ^ 2) := by
  have rights := sum_right_sq waves.1 waves.1
  rw [← sum_units fun j i => ∑ c, (∑ y, matrix i y * matrix j (y - c)) ^ 2] at rights
  have each : ∀ unit : G × G, unitSquares ((faded names matrix inner outer 0).1 unit)
      ((faded names matrix inner outer 0).2.1 unit) ((faded names matrix inner outer 0).2.2 unit) ≤
        inner ^ 2 * ∑ c, (∑ y, matrix (unit.1 + unit.2) y * matrix unit.1 (y - c)) ^ 2 +
          if unit ∈ kept names then inner ^ 2 + outer ^ 2 else 0 := fun unit => by
    by_cases member : unit ∈ kept names
    · simp only [unitSquares, faded, crossLayer, ite_eq_left member, one_mul, mul_pow,
        sum_add_distrib, ← mul_sum, sum_row_sq waves.1]
      linarith
    · simp only [unitSquares, faded, ite_eq_right member, zero_mul]
      simpa using by positivity
  refine (sum_le_sum fun unit _ => each unit).trans ?_
  rw [sum_add_distrib, ← mul_sum, rights, sum_ite_mem, univ_inter, sum_const, nsmul_eq_mul]
  have few : (#(kept names) : ℝ) ≤ 2 * Fintype.card G := by exact_mod_cast card_kept_le names
  linarith [mul_le_mul_of_nonneg_right few (by positivity : 0 ≤ inner ^ 2 + outer ^ 2)]

end Transformer.TwoBases.TableAtRest
