module

public import Transformer.TwoBases.HiddenPairs.Dimmed

/-!
# Too many hidden pairs on one line: the clock is no longer the least

Source: `experiments/hidden_pair_margin/README.md`, § *What it found*: "with more hidden, something
other than a clock does better on the seen ones", and § *The theorem to aim at*: "a whole row is too
much". For product units and the least cost. A line is a row, a column or the pairs with one answer.

* `exists_cheaper_of_few_seen`: **if some line has fewer than `√|G|` seen pairs, some layer fits the
  seen pairs for less than the clock costs.** With `s` seen pairs on the line it saves at least
  `(√|G| - s)² / (2 √|G|)`. It is the clock turned down on that line (`Dimmed`).
* `not_fitsLabels_of_least`: so a layer of least cost does not reproduce the labels of all pairs.

Modulo 97 this is a line with at most `9` seen pairs. In the other direction `HiddenLine` shows that,
with all hidden pairs on one line, `25` seen pairs of it are enough for the clock to be the only layer
of least cost.

**What this does not say.** The least layer then has other scores than the labels on some hidden
pair. It may still give the right answer the largest score there: the clock that is turned down does.
`SilentLine` has the case in which it cannot, a line without a seen pair.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]

/-- The seen pairs of a line. -/
def seenOn (seen : Finset (G × G)) (direction : Fin 3) (line : G) : Finset (G × G) :=
  {pair ∈ onLine direction line | pair ∈ seen}

/-- The cost of the turned down clock: `|G|` units, each a little smaller, and one unit of size
`1 - level` for each seen pair of the line. -/
theorem cost_dimmed (seen : Finset (G × G)) (direction : Fin 3) (line : G) {level : ℝ}
    (level_le : level ≤ 1) :
    cost (dimmedLeft direction line level) (dimmedRight direction line level)
        (dimmedOut seen direction line level) =
      Fintype.card G * √(Fintype.card G - 1 + level ^ 2) +
        #(seenOn seen direction line) * (1 - level) := by
  have card_pos : (0 : ℝ) < Fintype.card G := Nat.cast_pos.mpr Fintype.card_pos
  have card_ge : (1 : ℝ) ≤ Fintype.card G := Nat.one_le_cast.mpr Fintype.card_pos
  have inside : 0 ≤ Fintype.card G - 1 + level ^ 2 := by nlinarith [sq_nonneg level]
  have clock_unit (character : AddChar G ℂ) :
      size (dimmedLeft direction line level (.inl character)) *
          size (dimmedRight direction line level (.inl character)) *
          size (dimmedOut seen direction line level (.inl character)) =
        √(Fintype.card G - 1 + level ^ 2) := by
    have reads := size_dimmed_mul direction line level 0 (function := clockRead character)
      (amplitude := 1) fun x => AddChar.norm_apply character x
    have adds := size_dimmed_mul direction line level 1 (function := clockRead character)
      (amplitude := 1) fun x => AddChar.norm_apply character x
    have writes := size_dimmed_mul direction line level 2 (function := clockWrite character)
      (amplitude := (Fintype.card G : ℝ)⁻¹) fun z => by simp [clockWrite]
    refine (Real.sqrt_eq_iff_mul_self_eq inside ?_).mpr ?_ |>.symm
    · exact mul_nonneg (mul_nonneg (zero_le_size _) (zero_le_size _)) (zero_le_size _)
    · simp only [dimmedLeft, dimmedRight, dimmedOut, Sum.elim_inl]
      rw [← sq, mul_pow, mul_pow, reads, adds, writes]
      fin_cases direction <;> simp <;> field_simp
  have pair_unit (pair : G × G) :
      size (dimmedLeft direction line level (.inr pair)) *
          size (dimmedRight direction line level (.inr pair)) *
          size (dimmedOut seen direction line level (.inr pair)) =
        if pair ∈ onLine direction line ∧ pair ∈ seen then 1 - level else 0 := by
    simp only [dimmedLeft, dimmedRight, dimmedOut, Sum.elim_inr, size_spot, one_mul]
    split_ifs
    · have scaled : size (fun z => ((1 - level : ℝ) : ℂ) * spot (pair.1 + pair.2) z) =
          (1 - level) * size (spot (pair.1 + pair.2)) := by
        simp only [size, norm_mul, mul_pow, ← mul_sum, Complex.norm_real, Real.norm_eq_abs, sq_abs]
        rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (by linarith)]
      rw [scaled, size_spot, mul_one]
    · simp [size]
  rw [cost, Fintype.sum_sum_type]
  simp only [clock_unit, pair_unit, sum_const, card_univ, AddChar.card_eq, nsmul_eq_mul]
  congr 1
  rw [← sum_filter, sum_const, nsmul_eq_mul]
  congr 3
  ext pair
  simp [seenOn]

/-- **Fewer than `√|G|` seen pairs on a line, and the clock is not the least**
(`experiments/hidden_pair_margin/README.md`, § *What it found*, for product units and the least cost):
some layer fits the seen pairs for `(√|G| - s)² / (2 √|G|)` less than `|G| ^ (3/2)`. -/
theorem exists_cheaper_of_few_seen {seen : Finset (G × G)} {direction : Fin 3} {line : G}
    (few : (#(seenOn seen direction line) : ℝ) < √(Fintype.card G)) :
    ∃ left right out : AddChar G ℂ ⊕ G × G → G → ℂ, FitsSeen seen left right out ∧
      cost left right out ≤ (Fintype.card G : ℝ) ^ (3 / 2 : ℝ) -
        (√(Fintype.card G) - #(seenOn seen direction line)) ^ 2 / (2 * √(Fintype.card G)) := by
  have card_pos : (0 : ℝ) < Fintype.card G := Nat.cast_pos.mpr Fintype.card_pos
  have root_pos := Real.sqrt_pos.mpr card_pos
  have root_square := Real.sq_sqrt card_pos.le
  have root_ge : 1 ≤ √(Fintype.card G : ℝ) := by
    rw [Real.one_le_sqrt]
    exact Nat.one_le_cast.mpr Fintype.card_pos
  have power : (Fintype.card G : ℝ) ^ (3 / 2 : ℝ) = √(Fintype.card G : ℝ) ^ 3 := by
    refine mul_left_cancel₀ root_pos.ne' ?_
    rw [sqrt_mul_rpow]
    linear_combination -(√(Fintype.card G : ℝ) ^ 2 + Fintype.card G) * root_square
  have count_nonneg := Nat.cast_nonneg (α := ℝ) #(seenOn seen direction line)
  have formula := fun level level_le => cost_dimmed seen direction line (level := level) level_le
  generalize (#(seenOn seen direction line) : ℝ) = count at *
  rw [power]
  generalize √(Fintype.card G : ℝ) = root at *
  have level_le : count / root ≤ 1 := (div_le_one root_pos).mpr few.le
  refine ⟨_, _, _, fitsSeen_dimmed seen direction line (count / root),
    (formula _ level_le).trans_le ?_⟩
  obtain ⟨level, rfl⟩ : ∃ level, count = level * root := ⟨count / root, by field_simp⟩
  rw [mul_div_cancel_right₀ _ root_pos.ne'] at level_le ⊢
  have shorter : √((Fintype.card G : ℝ) - 1 + level ^ 2) ≤ root - (1 - level ^ 2) / (2 * root) := by
    refine Real.sqrt_le_iff.mpr ⟨?_, ?_⟩
    · rw [sub_nonneg, div_le_iff₀ (by positivity)]
      nlinarith [sq_nonneg level]
    · have expand : (root - (1 - level ^ 2) / (2 * root)) ^ 2 =
          root ^ 2 - (1 - level ^ 2) + ((1 - level ^ 2) / (2 * root)) ^ 2 := by
        field_simp
        ring
      rw [expand, root_square]
      linarith [sq_nonneg ((1 - level ^ 2) / (2 * root))]
  calc (Fintype.card G : ℝ) * √((Fintype.card G : ℝ) - 1 + level ^ 2) + level * root * (1 - level)
      ≤ (Fintype.card G : ℝ) * (root - (1 - level ^ 2) / (2 * root)) +
          level * root * (1 - level) := by
        gcongr
    _ = root ^ 3 - (root - level * root) ^ 2 / (2 * root) := by
        rw [← root_square]
        field_simp
        ring

/-- **Then the least layer does not reproduce the labels of all pairs**: no layer, of any width, that
fits the seen pairs at a cost as low as any layer of `|G| + |G|²` units does. -/
theorem not_fitsLabels_of_least {seen : Finset (G × G)} {direction : Fin 3} {line : G}
    (few : (#(seenOn seen direction line) : ℝ) < √(Fintype.card G)) {k : Type*} [Fintype k]
    {left right out : k → G → ℂ}
    (least : ∀ left' right' out' : AddChar G ℂ ⊕ G × G → G → ℂ,
      FitsSeen seen left' right' out' → cost left right out ≤ cost left' right' out') :
    ¬ FitsLabels left right out := by
  intro fits
  obtain ⟨left', right', out', fits', cheaper⟩ := exists_cheaper_of_few_seen few
  have root_pos : 0 < √(Fintype.card G : ℝ) := by positivity
  have saved : 0 < (√(Fintype.card G : ℝ) - #(seenOn seen direction line)) ^ 2 /
      (2 * √(Fintype.card G)) := div_pos (pow_pos (sub_pos.mpr few) 2) (by positivity)
  have := (least_size fits).1
  have := least left' right' out' fits'
  rw [cost] at this
  linarith

/-! The witness: modulo 97 nine pairs of the row `0` are seen, and all pairs of the other rows. -/

/-- All pairs but those of the row `x` whose second input is not among `values`. -/
def rowWith (x : G) (values : Finset G) : Finset (G × G) := {pair | pair.1 = x → pair.2 ∈ values}

lemma card_seenOn_rowWith_le (x : G) (values : Finset G) :
    #(seenOn (rowWith x values) 0 x) ≤ #values := by
  have row {pair : G × G} (mem : pair ∈ seenOn (rowWith x values) 0 x) : pair.1 = x :=
    mem_onLine.mp (mem_filter.mp mem).1
  exact card_le_card_of_injOn Prod.snd
    (fun pair mem => (mem_filter.mp (mem_filter.mp mem).2).2 (row mem))
    fun first first_mem second second_mem same =>
      Prod.ext ((row first_mem).trans (row second_mem).symm) same

lemma few_seen_nine : (#(seenOn (rowWith (0 : ZMod 97)
    ((range 9).image fun n : ℕ => (n : ZMod 97))) 0 0) : ℝ) < √(Fintype.card (ZMod 97)) := by
  refine (Nat.cast_le.mpr ((card_seenOn_rowWith_le _ _).trans card_image_le)).trans_lt ?_
  rw [ZMod.card, Real.lt_sqrt (by norm_num)]
  norm_num

example := exists_cheaper_of_few_seen few_seen_nine

/-! For the second theorem no pair is seen, and the layer without weights is the least. -/

omit [AddCommGroup G] [DecidableEq G] in
lemma cost_nonneg {k : Type*} [Fintype k] (left right out : k → G → ℂ) :
    0 ≤ cost left right out :=
  sum_nonneg fun _ _ => mul_nonneg (mul_nonneg (zero_le_size _) (zero_le_size _)) (zero_le_size _)

example : ¬ FitsLabels (G := ZMod 5) (fun _ : Fin 1 => 0) (fun _ => 0) fun _ => 0 :=
  not_fitsLabels_of_least (seen := ∅) (direction := 0) (line := 0) (by simp [seenOn])
    fun left right out _ => le_of_eq_of_le (by simp [cost, size]) (cost_nonneg left right out)

end Transformer.TwoBases.HiddenPairs
