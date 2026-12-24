module

public import Transformer.TwoBases.SelfFound.TrainingParts

/-!
# What a layer sees of the residual

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
training of `TrainingDefs` and the tables of `TrainingTables`.

* `seen_formData`: when the features are orthogonal and of one size, the layer sees the table
  itself, times the square of that size. In the first layer the features are the numerators, in the
  second the outputs of an exact first layer.
* `sum_read`: such features also read a function of the first input without loss.
* `sum_formTable_mul_conj`: a function of the second input reads the parts of the table, each
  weighed by the `amount` of its character in the function.
* `singleWave_iff`: a unit has a single wave when it satisfies certain equations and is not zero.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate

variable {A B D I : Type*} [Fintype A] [Fintype B] [Fintype D] [Fintype I] [DecidableEq I]

/-- Functions that are pairwise orthogonal, each with the square size `mass`. -/
structure IsOrthogonal {X J : Type*} [Fintype X] [DecidableEq J] (function : J → X → ℂ)
    (mass : ℝ) : Prop where
  /-- The square size is positive. -/
  mass_pos : 0 < mass
  /-- The inner products. -/
  inner : ∀ i j, ∑ x, conj (function i x) * function j x = if i = j then (mass : ℂ) else 0

omit [Fintype I] in
lemma IsOrthogonal.ne_zero {wave : I → B → ℂ} {mass : ℝ} (waves : IsOrthogonal wave mass) (i : I) :
    wave i ≠ 0 := fun zero => by
  have := waves.inner i i
  simp only [zero, ite_true] at this
  exact waves.mass_pos.ne' (by simpa using this.symm)

lemma isOrthogonal_diagonal {J : Type*} [Fintype J] [DecidableEq J] :
    IsOrthogonal (diagonalWave : J → J → ℂ) 1 where
  mass_pos := one_pos
  inner i j := by
    split_ifs with h <;> simp [diagonalWave, Pi.single_apply, h, eq_comm]

/-- The table of `formTable`, with the first input read through the features. -/
def formData (features : D → A → ℂ) (wave : I → B → ℂ) (part : I → Matrix A A ℂ) (datum : D)
    (second : B) (answer : A) : ℂ :=
  ∑ i, features datum i * formTable wave part i second answer

/-- How much of the character `i` a function of the second input holds. -/
def amount (wave : I → B → ℂ) (right : B → ℂ) (i : I) : ℂ := ∑ b, conj (wave i b) * right b

omit [Fintype A] [DecidableEq I] in
/-- Reading a table with a function of the second input weighs its parts by the amounts. -/
lemma sum_formTable_mul_conj (wave : I → B → ℂ) (part : I → Matrix A A ℂ) (right : B → ℂ)
    (first answer : A) :
    ∑ b, formTable wave part first b answer * conj (right b) =
      ∑ i, conj (amount wave right i) * part i first answer := by
  simp only [formTable, amount, sum_mul, map_sum, map_mul, Complex.conj_conj]
  rw [sum_comm]
  exact sum_congr rfl fun i _ => sum_congr rfl fun b _ => by ring

omit [Fintype I] in
lemma amount_smul_wave {wave : I → B → ℂ} {mass : ℝ} (waves : IsOrthogonal wave mass) (scale : ℂ)
    (i j : I) : amount wave (scale • wave i) j = if j = i then scale * mass else 0 := by
  have h := waves.inner j i
  simp only [amount, Pi.smul_apply, smul_eq_mul]
  calc ∑ b, conj (wave j b) * (scale * wave i b)
      = scale * ∑ b, conj (wave j b) * wave i b := by
        rw [mul_sum]; exact sum_congr rfl fun b _ => by ring
    _ = _ := by rw [h]; split_ifs <;> simp

omit [DecidableEq I] [Fintype B] in
/-- **A layer over orthogonal features sees the table itself.** -/
theorem seen_formData [DecidableEq A] {features : D → A → ℂ} {mass : ℝ}
    (orthogonal : IsOrthogonal (fun i d => features d i) mass) (wave : I → B → ℂ)
    (part : I → Matrix A A ℂ) :
    seen features (formData features wave part) = (mass : ℂ) • formTable wave part := by
  funext channel second answer
  simp only [seen, formData, mul_sum, Pi.smul_apply, smul_eq_mul]
  rw [sum_comm]
  have h (i : A) : ∑ d, conj (features d channel) *
      (features d i * formTable wave part i second answer) =
        (if channel = i then (mass : ℂ) else 0) * formTable wave part i second answer := by
    rw [← orthogonal.inner channel i, sum_mul]
    exact sum_congr rfl fun d _ => by ring
  simp [h]

example : seen (fun d i : Fin 2 => diagonalWave i d) (formData (fun d i => diagonalWave i d)
    diagonalWave diagonalPart) = ((1 : ℝ) : ℂ) • formTable diagonalWave diagonalPart :=
  seen_formData isOrthogonal_diagonal diagonalWave diagonalPart

omit [Fintype I] [DecidableEq I] [Fintype B] in
/-- Orthogonal features of one size read a function without loss. -/
lemma sum_read [DecidableEq A] {features : D → A → ℂ} {mass : ℝ}
    (orthogonal : IsOrthogonal (fun i d => features d i) mass) (left : A → ℂ) :
    ∑ d, conj (∑ a, left a * features d a) * ∑ a, left a * features d a =
      mass * (star left ⬝ᵥ left) := by
  calc _ = ∑ a, ∑ a', conj (left a) * left a' * ∑ d, conj (features d a) * features d a' := by
        simp only [map_sum, map_mul, sum_mul_sum]
        rw [sum_comm]
        refine sum_congr rfl fun a _ => ?_
        rw [sum_comm]
        refine sum_congr rfl fun a' _ => ?_
        rw [mul_sum]
        exact sum_congr rfl fun d _ => by ring
    _ = _ := by
        simp only [orthogonal.inner, dotProduct, mul_sum, Pi.star_apply, RCLike.star_def]
        refine sum_congr rfl fun a _ => ?_
        rw [sum_eq_single a (fun a' _ h => by rw [ite_eq_right h.symm, mul_zero]) (by simp),
          ite_eq_left rfl]
        ring

omit [Fintype B] [Fintype D] [Fintype I] [DecidableEq I] in
/-- Being a nonzero multiple of a given function, as an equation and an inequality. -/
lemma exists_smul_iff {line function : A → ℂ} (line_ne : line ≠ 0) :
    (∃ scale : ℂ, scale ≠ 0 ∧ function = scale • line) ↔
      function ≠ 0 ∧ (star line ⬝ᵥ line) • function = (star line ⬝ᵥ function) • line := by
  have size_ne := star_dotProduct_self_ne_zero line_ne
  constructor
  · rintro ⟨scale, scale_ne, rfl⟩
    exact ⟨smul_ne_zero scale_ne line_ne, by
      rw [dotProduct_smul, smul_smul, smul_eq_mul, mul_comm]⟩
  · rintro ⟨function_ne, h⟩
    have value : function = ((star line ⬝ᵥ line)⁻¹ * (star line ⬝ᵥ function)) • line := by
      rw [mul_smul, ← h, smul_smul, inv_mul_cancel₀ size_ne, one_smul]
    refine ⟨_, fun zero => function_ne ?_, value⟩
    rw [value, zero, zero_smul]

omit [Fintype I] in
/-- A single wave as equations and inequalities. -/
lemma singleWave_iff {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {mass : ℝ}
    (waves : IsOrthogonal wave mass) (i : I) (unit : ProductUnit A B A) :
    SingleWave wave part i unit ↔ part i *ᵥ unit.1 = unit.1 ∧ unit.1 ≠ 0 ∧
      (unit.2.1 ≠ 0 ∧ (star (wave i) ⬝ᵥ wave i) • unit.2.1 =
        (star (wave i) ⬝ᵥ unit.2.1) • wave i) ∧
      (unit.2.2 ≠ 0 ∧ (star (star unit.1) ⬝ᵥ star unit.1) • unit.2.2 =
        (star (star unit.1) ⬝ᵥ unit.2.2) • star unit.1) := by
  have wave_ne := waves.ne_zero i
  constructor
  · intro single
    exact ⟨single.within, single.nonzero, (exists_smul_iff wave_ne).mp single.right,
      (exists_smul_iff (star_ne_zero.mpr single.nonzero)).mp single.out⟩
  · rintro ⟨within, nonzero, right, out⟩
    exact ⟨within, nonzero, (exists_smul_iff wave_ne).mpr right,
      (exists_smul_iff (star_ne_zero.mpr nonzero)).mpr out⟩

end Transformer.TwoBases.SelfFound
