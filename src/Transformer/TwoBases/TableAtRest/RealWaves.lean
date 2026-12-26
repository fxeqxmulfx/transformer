module

public import Mathlib.Analysis.Fourier.FiniteAbelian.PontryaginDuality
public import Mathlib.LinearAlgebra.Matrix.NonsingularInverse

/-!
# Waves with real values, one for each character

Source: a tool for `WayToClock.lean`. The real wave of a character is its real part plus its
imaginary part, `cos + sin` on `ZMod n`. These waves are a basis of the real functions on a finite
abelian group, all at right angles, with no need to pair a character with its opposite. This is the
Hartley transform.

* `sum_realWave_mul`: they are orthogonal, and the squares of each sum to `|G|`.
* `sum_realWave_shift`: a wave has no overlap with a shift of another, except of the opposite one.
* `waveMatrix`: the waves as the rows of a matrix with orthonormal columns.
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Finset
open scoped ComplexConjugate

variable {G : Type*} [AddCommGroup G] [Fintype G]

/-- **The real wave of a character**: its real part plus its imaginary part. -/
def realWave (character : AddChar G ℂ) (x : G) : ℝ := (character x).re + (character x).im

omit [Fintype G] in
/-- A product of two real waves in complex numbers, the second at a shifted place. -/
lemma realWave_mul_shift [Finite G] (first second : AddChar G ℂ) (y c : G) :
    realWave first y * realWave second (y - c) =
      ((first - second) y * second c).re + ((first + second) y * conj (second c)).im := by
  have shifted : second (y - c) = second y * conj (second c) := by
    rw [sub_eq_add_neg, AddChar.map_add_eq_mul, AddChar.map_neg_eq_conj]
  rw [realWave, realWave, shifted, sub_eq_add_neg, AddChar.add_apply, AddChar.add_apply,
    AddChar.neg_apply, AddChar.map_neg_eq_conj]
  simp only [Complex.mul_re, Complex.mul_im, Complex.conj_re, Complex.conj_im]
  ring

/-- **A wave has no overlap with a shift of another**, unless the two characters are opposite. -/
lemma sum_realWave_shift {first second : AddChar G ℂ} (apart : first ≠ second)
    (opposite : first ≠ -second) (c : G) :
    ∑ y, realWave first y * realWave second (y - c) = 0 := by
  have one : ∑ y, (first - second) y = 0 :=
    AddChar.sum_eq_zero_iff_ne_zero.mpr (sub_ne_zero.mpr apart)
  have two : ∑ y, (first + second) y = 0 :=
    AddChar.sum_eq_zero_iff_ne_zero.mpr fun zero => opposite (eq_neg_of_add_eq_zero_left zero)
  rw [sum_congr rfl fun y _ => realWave_mul_shift first second y c, sum_add_distrib,
    ← Complex.re_sum, ← Complex.im_sum, ← sum_mul, ← sum_mul, one, two]
  simp

/-- **The real waves are orthogonal.** -/
lemma sum_realWave_mul [DecidableEq (AddChar G ℂ)] (first second : AddChar G ℂ) :
    ∑ y, realWave first y * realWave second y =
      if first = second then (Fintype.card G : ℝ) else 0 := by
  have h := sum_congr rfl fun y (_ : y ∈ univ) => realWave_mul_shift first second y 0
  simp only [sub_zero, AddChar.map_zero_eq_one, map_one, mul_one] at h
  rw [h, sum_add_distrib, ← Complex.re_sum, ← Complex.im_sum]
  have real : (∑ y, (first + second) y).im = 0 := by
    by_cases zero : first + second = 0
    · simp [zero]
    · rw [AddChar.sum_eq_zero_iff_ne_zero.mpr zero, Complex.zero_im]
  rw [real, add_zero]
  split_ifs with same
  · simp [same]
  · rw [AddChar.sum_eq_zero_iff_ne_zero.mpr (sub_ne_zero.mpr same), Complex.zero_re]

/-- The real waves as the rows of a matrix, each of length one, with the elements of the group for
names of the characters. -/
noncomputable def waveMatrix (names : G ≃ AddChar G ℂ) : Matrix G G ℝ :=
  Matrix.of fun j x => realWave (names j) x / √(Fintype.card G)

lemma exists_names (G : Type*) [AddCommGroup G] [Fintype G] : Nonempty (G ≃ AddChar G ℂ) :=
  Fintype.card_eq.mp AddChar.card_eq.symm

/-- The rows of the matrix have length one and stand at right angles, and so do the columns. -/
lemma waveMatrix_orthonormal [DecidableEq G] (names : G ≃ AddChar G ℂ) :
    (waveMatrix names).transpose * waveMatrix names = 1 := by
  classical
  rw [mul_eq_one_comm]
  ext j i
  have count : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  rw [Matrix.mul_apply, Matrix.one_apply]
  have term : ∀ x, waveMatrix names j x * (waveMatrix names).transpose x i =
      realWave (names j) x * realWave (names i) x / Fintype.card G := fun x => by
    rw [Matrix.transpose_apply, waveMatrix, Matrix.of_apply, Matrix.of_apply, div_mul_div_comm,
      Real.mul_self_sqrt count.le]
  rw [sum_congr rfl fun x _ => term x, ← sum_div, sum_realWave_mul]
  by_cases same : j = i
  · simp [same, count.ne']
  · simp [same]

end Transformer.TwoBases.TableAtRest
