module

public import Transformer.TwoBases.HiddenPairs.Least

/-!
# The clock is a layer of least size

Source: `experiments/hidden_pair_margin/README.md`, § *What it found*: "clock neurons still reach it".
With one unit for each character of `G`, all of the same size, a layer reproduces the labels of all
pairs (`fitsLabels_clock`) at the cost `|G| ^ (3/2)` (`cost_clock`). By `le_cost_of_fitsSeen` it is
of least cost among the layers that fit the seen pairs, whenever these carry balanced and steady
weights, and `fitsLabels_of_least_cost` speaks of layers that exist (`isLeast_cost`).

The examples are the witnesses of `Least`, with every pair of `ZMod 5` seen; `FewHidden` and
`HiddenLine` have witnesses with hidden pairs.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open scoped ComplexConjugate
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G]

/-- What the unit of a character reads, of `x` and of `c` alike. -/
def clockRead (character : AddChar G ℂ) (x : G) : ℂ := character x

/-- What the unit of a character writes. -/
noncomputable def clockWrite [Fintype G] (character : AddChar G ℂ) (z : G) : ℂ :=
  (Fintype.card G : ℂ)⁻¹ * conj (character z)

variable [Fintype G]

/-- **The clock reproduces the labels of all pairs.** -/
theorem fitsLabels_clock [DecidableEq G] :
    FitsLabels (clockRead (G := G)) clockRead clockWrite := by
  intro x y z
  have labels := sum_character_labels x y z
  calc unitScores clockRead clockRead clockWrite x y z = (Fintype.card G : ℂ)⁻¹ *
        ∑ character : AddChar G ℂ, character x * character y * conj (character z) := by
        rw [mul_sum]
        exact sum_congr rfl fun character _ => by simp only [clockRead, clockWrite]; ring
    _ = _ := by
        rw [labels]
        split_ifs
        · exact inv_mul_cancel₀ card_complex_ne_zero
        · exact mul_zero _

lemma size_clockRead (character : AddChar G ℂ) :
    size (clockRead character) = √(Fintype.card G) := by
  simp [size, clockRead]

lemma size_clockWrite (character : AddChar G ℂ) :
    size (clockWrite character) = (Fintype.card G : ℝ)⁻¹ * √(Fintype.card G) := by
  have card_pos : (0 : ℝ) < Fintype.card G := Nat.cast_pos.mpr Fintype.card_pos
  rw [size]
  simp only [clockWrite, norm_mul, norm_inv, Complex.norm_natCast, RCLike.norm_conj,
    AddChar.norm_apply, mul_one, sum_const, card_univ, nsmul_eq_mul]
  rw [mul_comm, Real.sqrt_mul (by positivity), Real.sqrt_sq (by positivity)]

/-- The cost of `|G|` units of the size `√|G|` each. -/
theorem cost_clock : cost (clockRead (G := G)) clockRead clockWrite =
    (Fintype.card G : ℝ) ^ (3 / 2 : ℝ) := by
  have card_pos : (0 : ℝ) < Fintype.card G := Nat.cast_pos.mpr Fintype.card_pos
  have root := Real.mul_self_sqrt card_pos.le
  refine mul_left_cancel₀ (Real.sqrt_pos.mpr card_pos).ne' ?_
  rw [sqrt_mul_rpow, cost]
  simp only [size_clockRead, size_clockWrite, sum_const, card_univ, AddChar.card_eq, nsmul_eq_mul]
  field_simp
  calc √(Fintype.card G : ℝ) ^ 4 = (√(Fintype.card G : ℝ) * √(Fintype.card G : ℝ)) ^ 2 := by ring
    _ = _ := by rw [root]

/-- **`|G| ^ (3/2)` is the least cost of a layer that fits the seen pairs**, whenever these carry
balanced and steady weights. The width is the number of characters. -/
theorem isLeast_cost [DecidableEq G] {seen : Finset (G × G)} {weight : G → G → ℝ} {spread : ℝ}
    (balanced : Balanced seen weight) (spread_nonneg : 0 ≤ spread)
    (small : spread ^ 2 + 2 * spread ≤ 1) (steady : Steady spread weight) :
    IsLeast {total | ∃ left right out : AddChar G ℂ → G → ℂ, FitsSeen seen left right out ∧
      cost left right out = total} ((Fintype.card G : ℝ) ^ (3 / 2 : ℝ)) := by
  refine ⟨⟨clockRead, clockRead, clockWrite, fitsSeen_of_fitsLabels fitsLabels_clock seen,
    cost_clock⟩, ?_⟩
  rintro total ⟨left, right, out, fits, rfl⟩
  exact le_cost_of_fitsSeen balanced spread_nonneg small steady fits

/-! The witnesses, with every pair of `ZMod 5` seen. -/

example := isLeast_cost (G := ZMod 5) balanced_one le_rfl (by norm_num) steady_one

example := sum_weightedPairing (G := ZMod 5) balanced_one
  (fitsSeen_of_fitsLabels fitsLabels_clock univ)

example := le_cost_of_fitsSeen (G := ZMod 5) balanced_one le_rfl (by norm_num) steady_one
  (fitsSeen_of_fitsLabels fitsLabels_clock univ)

example (character : AddChar (ZMod 5) ℂ) := exists_character_of_least_cost (G := ZMod 5)
  balanced_one le_rfl (by norm_num) steady_one (fitsSeen_of_fitsLabels fitsLabels_clock univ)
  cost_clock.le character (by rw [size_clockRead, size_clockWrite]; positivity)

example := fitsLabels_of_least_cost (G := ZMod 5) balanced_one le_rfl (by norm_num) steady_one
  (fitsSeen_of_fitsLabels fitsLabels_clock univ) cost_clock.le

end Transformer.TwoBases.HiddenPairs
