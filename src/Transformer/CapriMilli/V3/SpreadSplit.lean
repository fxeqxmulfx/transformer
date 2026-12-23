module

public import Transformer.CapriMilli.V3.SpreadDefs
public import Transformer.Grokking.FlatSpectrum.DivisionSum.SplitShare

/-!
# Almost every half split has a seen triple in every cell

Source: `experiments/capri_milli_v3/README.md`, the second task and *Pairs never met in training*:
the `903264` triples are cut in two halves of `451632`, and each of the `9409` pairs `(a / b, c)`
comes back in 96 triples, about 48 of them in training.

The spread condition of `SpreadCells.lean` starts from a seen triple in every cell. A cell has 96
triples (`card_cell`), so a half split drawn evenly leaves a given cell without a seen triple with a
share of at most `1 / 2 ^ 96`, and some cell with a share of at most `9409 / 2 ^ 96 < 10 ^ (-24)`
(`card_empty_cell_le`). This is a count of splits; it says nothing about the split that a given
seed produces, where the condition can be looked up, and nothing about splits that hide whole cells,
as those of the README with 500 hidden pairs do.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Grokking.FlatSpectrum.DivisionSum (Question answer card_question fact97
  two_pow_mul_card_missing_le)
open Finset

open scoped Classical in
/-- Color the elements of a finite set with `size` elements of each color. A property
of splits that holds when every color is seen fails for a share of the half splits of at most the
number of colors over `2 ^ size`. -/
theorem two_pow_mul_card_missing_color_le {Element Color : Type*} [Fintype Element]
    [Fintype Color] {half size : ℕ} (positive : 0 < half)
    (elements : Fintype.card Element = 2 * half) (color : Element → Color)
    (each : ∀ place, (univ.filter fun element => color element = place).card = size)
    {Meets : Finset Element → Prop}
    (meets : ∀ seen, (∀ place, ∃ known ∈ seen, color known = place) → Meets seen) :
    2 ^ size * ((powersetCard half (univ : Finset Element)).filter
        fun seen => ¬ Meets seen).card ≤
      Fintype.card Color * (powersetCard half (univ : Finset Element)).card := by
  have cover : ((powersetCard half (univ : Finset Element)).filter
        fun seen => ¬ Meets seen) ⊆
      (univ : Finset Color).biUnion fun place =>
        (powersetCard half (univ : Finset Element)).filter fun seen =>
          Disjoint seen (univ.filter fun element => color element = place) := by
    intro seen member
    obtain ⟨drawn, missed⟩ := mem_filter.1 member
    replace missed := mt (meets seen) missed
    simp only [not_forall, not_exists, not_and] at missed
    obtain ⟨place, missed⟩ := missed
    exact mem_biUnion.2 ⟨place, mem_univ _, mem_filter.2 ⟨drawn, disjoint_left.2
      fun element inside in_color => missed element inside (mem_filter.1 in_color).2⟩⟩
  refine (Nat.mul_le_mul_left _ ((card_le_card cover).trans card_biUnion_le)).trans ?_
  rw [mul_sum, ← smul_eq_mul (Fintype.card Color), ← card_univ (α := Color)]
  refine sum_le_card_nsmul _ _ _ fun place _ => ?_
  rw [← each place]
  exact two_pow_mul_card_missing_le positive elements _

/-- The seen triples meet every cell. -/
def MeetsEveryCell (seen : Finset Question) : Prop :=
  ∀ place, ∃ known ∈ seen, cell known = place

attribute [local instance] fact97 in
/-- The triple `(x b, b, c)` of the cell `(x, c)`, for each `b ≠ 0`. -/
def cellEquiv (place : ZMod 97 × ZMod 97) :
    (ZMod 97)ˣ ≃ {question : Question // cell question = place} where
  toFun denominator := ⟨((place.1 * denominator, denominator), place.2), by
    rw [cell_eq, mul_div_cancel_right₀ _ denominator.ne_zero]⟩
  invFun question := question.1.1.2
  left_inv _ := rfl
  right_inv := by
    rintro ⟨⟨⟨numerator, denominator⟩, summand⟩, rfl⟩
    simp only [cell_eq, div_mul_cancel₀ _ denominator.ne_zero]

attribute [local instance] fact97 in
/-- **A cell has 96 triples**, one for each `b ≠ 0`. -/
theorem card_cell (place : ZMod 97 × ZMod 97) :
    Fintype.card {question : Question // cell question = place} = 96 := by
  rw [← Fintype.card_congr (cellEquiv place), ZMod.card_units_eq_totient,
    Nat.totient_prime Fact.out]

open scoped Classical in
/-- **At most `9409 / 2 ^ 96` of the half splits leave a cell without a seen triple**, a share below
`10 ^ (-24)`. -/
theorem card_empty_cell_le :
    (((powersetCard 451632 (univ : Finset Question)).filter
        fun seen => ¬ MeetsEveryCell seen).card : ℝ) ≤
      10 ^ (-24 : ℤ) * (powersetCard 451632 (univ : Finset Question)).card := by
  have count := Nat.cast_le (α := ℝ).2 (two_pow_mul_card_missing_color_le (half := 451632)
    (by norm_num) card_question cell (size := 96) (fun place => by
      rw [← Fintype.card_subtype]
      convert card_cell place) (Meets := MeetsEveryCell)
        fun _ all => all)
  have colors : Fintype.card (ZMod 97 × ZMod 97) = 9409 := by rw [Fintype.card_prod, ZMod.card]
  have constant : (9409 : ℝ) ≤ 2 ^ 96 * 10 ^ (-24 : ℤ) := by norm_num
  rw [colors, Nat.cast_mul, Nat.cast_mul, Nat.cast_pow, Nat.cast_ofNat, Nat.cast_ofNat] at count
  refine le_of_mul_le_mul_left (count.trans ?_) (by positivity : (0 : ℝ) < 2 ^ 96)
  rw [← mul_assoc]
  exact mul_le_mul_of_nonneg_right constant (Nat.cast_nonneg _)

/-! The witness: two elements of one color. -/

example := two_pow_mul_card_missing_color_le (Element := Fin 2) (Color := Unit) (half := 1)
  (size := 2) one_pos (Fintype.card_fin 2) (fun _ => ()) (fun _ => by simp)
  (Meets := fun _ => True) fun _ _ => trivial

end Transformer.CapriMilli.V3
