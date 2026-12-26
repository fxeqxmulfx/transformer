module

public import Transformer.TwoBases.HiddenPairs.Clock
public import Transformer.TwoBases.HiddenPairs.Lines

/-!
# The clock, turned down on one line

Source: the construction for `experiments/hidden_pair_margin/README.md`, § *What it found*: "with more
hidden, something other than a clock does better on the seen ones".

A row, a column or the pairs with one answer is a line. The units of the characters are multiplied by
`level` on it, in the one function that reads the line, and every seen pair of the line has a unit of
its own that makes up for the rest. This layer fits the seen pairs at every `level`
(`fitsSeen_dimmed`). The clock gets cheaper with one function made smaller, and the units of the pairs
cost `1 - level` each, so with few seen pairs on the line it pays to turn the clock down
(`FewSeen`).
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open scoped ComplexConjugate
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]

/-- The factor `level` at the place `line` of the direction `direction`, for the function that reads
the direction `role`, and `1` everywhere else. -/
def dimmed (direction : Fin 3) (line : G) (level : ℝ) (role : Fin 3) (x : G) : ℂ :=
  if role = direction ∧ x = line then level else 1

/-- The function that is `1` at one place. -/
def spot (at_place : G) (x : G) : ℂ := if x = at_place then 1 else 0

/-- What the units read of `x`: the clock, turned down when the line is a row, and one unit for each
pair. -/
def dimmedLeft (direction : Fin 3) (line : G) (level : ℝ) : AddChar G ℂ ⊕ G × G → G → ℂ :=
  Sum.elim (fun character x => dimmed direction line level 0 x * clockRead character x)
    fun pair => spot pair.1

/-- What the units read of `c`. -/
def dimmedRight (direction : Fin 3) (line : G) (level : ℝ) : AddChar G ℂ ⊕ G × G → G → ℂ :=
  Sum.elim (fun character y => dimmed direction line level 1 y * clockRead character y)
    fun pair => spot pair.2

/-- What the units write. The unit of a pair makes up for the clock at a seen pair of the line, and
writes nothing otherwise. -/
noncomputable def dimmedOut (seen : Finset (G × G)) (direction : Fin 3) (line : G) (level : ℝ) :
    AddChar G ℂ ⊕ G × G → G → ℂ :=
  Sum.elim (fun character z => dimmed direction line level 2 z * clockWrite character z)
    fun pair z => if pair ∈ onLine direction line ∧ pair ∈ seen
      then (1 - level : ℝ) * spot (pair.1 + pair.2) z else 0

/-- The turned down clock, made up for at the seen pairs of the line, fits the seen pairs. -/
theorem fitsSeen_dimmed (seen : Finset (G × G)) (direction : Fin 3) (line : G) (level : ℝ) :
    FitsSeen seen (dimmedLeft direction line level) (dimmedRight direction line level)
      (dimmedOut seen direction line level) := by
  intro x y mem z
  have clock := fitsLabels_clock x y z
  rw [unitScores] at clock
  have clock_part : ∑ character : AddChar G ℂ,
      dimmed direction line level 0 x * clockRead character x *
        (dimmed direction line level 1 y * clockRead character y) *
        (dimmed direction line level 2 z * clockWrite character z) =
      if z = x + y then (if place direction (x, y) = line then (level : ℂ) else 1) else 0 := by
    calc _ = dimmed direction line level 0 x * dimmed direction line level 1 y *
          dimmed direction line level 2 z *
          ∑ character : AddChar G ℂ, clockRead character x * clockRead character y *
            clockWrite character z := by
          rw [mul_sum]
          exact sum_congr rfl fun character _ => by ring
      _ = _ := by
          rw [clock]
          split_ifs with right
          · subst right
            fin_cases direction <;> simp_all [dimmed, place]
          · subst right
            fin_cases direction <;> simp_all [dimmed, place]
          · exact mul_zero _
  have pair_part : ∑ pair : G × G, spot pair.1 x * spot pair.2 y *
      (if pair ∈ onLine direction line ∧ pair ∈ seen
        then (1 - level : ℝ) * spot (pair.1 + pair.2) z else 0) =
      if z = x + y then (if place direction (x, y) = line then ((1 - level : ℝ) : ℂ) else 0)
        else 0 := by
    rw [sum_eq_single (x, y) (fun pair _ other => ?_) fun outside => absurd (mem_univ _) outside]
    · simp only [spot, ite_true, one_mul, mem_onLine, mem, and_true]
      split_ifs <;> simp
    · by_cases first : x = pair.1
      · have second : y ≠ pair.2 := fun same => other (Prod.ext first.symm same.symm)
        simp [spot, second]
      · simp [spot, first]
  rw [unitScores, Fintype.sum_sum_type]
  simp only [dimmedLeft, dimmedRight, dimmedOut, Sum.elim_inl, Sum.elim_inr]
  rw [clock_part, pair_part]
  split_ifs <;> push_cast <;> ring

/-- The sizes of the turned down functions: only the one that reads the line is smaller. -/
lemma size_dimmed_mul (direction : Fin 3) (line : G) (level : ℝ) (role : Fin 3)
    {function : G → ℂ} {amplitude : ℝ} (even : ∀ x, ‖function x‖ = amplitude) :
    size (fun x => dimmed direction line level role x * function x) ^ 2 = amplitude ^ 2 *
      if role = direction then Fintype.card G - 1 + level ^ 2 else (Fintype.card G : ℝ) := by
  rw [size_sq_eq_sum]
  simp only [norm_mul, even, mul_pow, ← sum_mul]
  rw [mul_comm]
  congr 1
  by_cases same : role = direction
  · rw [← add_sum_erase univ _ (mem_univ line), ite_eq_left same,
      sum_congr rfl fun x mem => by rw [dimmed, ite_eq_right fun both => ne_of_mem_erase mem both.2]]
    rw [sum_const, card_erase_of_mem (mem_univ _), card_univ, nsmul_eq_mul, dimmed,
      ite_eq_left ⟨same, rfl⟩, Complex.norm_real, Real.norm_eq_abs, sq_abs,
      Nat.cast_sub Fintype.card_pos]
    simp
    ring
  · simp [dimmed, same]

omit [AddCommGroup G] in
lemma size_spot (at_place : G) : size (spot at_place) = 1 := by
  simp [size, spot, apply_ite, sum_ite_eq']

end Transformer.TwoBases.HiddenPairs
