module

public import Transformer.TwoBases.HiddenPairs.Margin

/-!
# A layer of largest margin leads by it on the hidden pairs too

Source: `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, for product units; see
`Margin` for its words and for what is different here.

* `lead_eq_of_largest_margin`: **a layer that reaches the largest margin on the seen pairs leads by
  exactly this margin at every pair, the hidden ones included, and over every wrong candidate.**
* `EvenClock` has the layer that reaches it, and the sets with at most a tenth of each line hidden.

**What it does not say.** Nothing here is about a margin that falls short of the largest. The README
measured, for its units, that a network a thousandth short can give a hidden pair half the margin of
the seen ones.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open scoped ComplexConjugate
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {k : Type*} [Fintype k]
  {seen : Finset (G × G)} {weight : G → G → ℝ} {spread margin : ℝ} {left right out : k → G → ℂ}

/-- At the largest margin every unit that is not zero is a single character. -/
lemma single_of_largest_margin (balanced : Balanced seen weight)
    (nonneg : ∀ x y, 0 ≤ weight x y) (spread_nonneg : 0 ≤ spread)
    (small : spread ^ 2 + 2 * spread < 1) (steady : Steady spread weight)
    (leads : ∀ x y, (x, y) ∈ seen → ∀ q, q ≠ x + y → margin ≤ lead left right out x y q)
    (largest : cost left right out ≤ margin * (√(Fintype.card G) * (Fintype.card G - 1))) (j : k)
    (nonzero : size (left j) * size (right j) * size (out j) ≠ 0) : ∃ character : AddChar G ℂ,
      (∃ scale ≠ 0, ∀ x, left j x = scale * character x) ∧
      (∃ scale ≠ 0, ∀ x, right j x = scale * character x) ∧
      ∃ scale ≠ 0, ∀ x, out j x = scale * conj (character x) := by
  have card_pos : (0 : ℝ) < Fintype.card G := Nat.cast_pos.mpr Fintype.card_pos
  have root := Real.mul_self_sqrt card_pos.le
  have unit_le (j : k) : ‖weightedPairing weight (left j) (right j) (centred (out j))‖ ≤
      √(Fintype.card G) * (size (left j) * size (right j) * size (centred (out j))) :=
    norm_weightedPairing_le balanced spread_nonneg small.le steady _ _ _
  have centred_le (j : k) :
      √(Fintype.card G) * (size (left j) * size (right j) * size (centred (out j))) ≤
        √(Fintype.card G) * (size (left j) * size (right j) * size (out j)) := by
    have := mul_nonneg (zero_le_size (left j)) (zero_le_size (right j))
    gcongr
    exact size_centred_le (out j)
  have total : ∑ j, √(Fintype.card G) * (size (left j) * size (right j) * size (out j)) ≤
      ∑ j, ‖weightedPairing weight (left j) (right j) (centred (out j))‖ := by
    have below := le_sum_weight_mul_lead balanced nonneg leads
    rw [sum_weight_mul_lead] at below
    have above := below.trans (mul_le_mul_of_nonneg_left
      ((Complex.re_le_norm _).trans (norm_sum_le _ _)) card_pos.le)
    rw [← mul_sum]
    refine le_of_mul_le_mul_left ?_ card_pos
    refine le_trans ?_ above
    calc Fintype.card G * (√(Fintype.card G) * cost left right out)
        ≤ Fintype.card G * (√(Fintype.card G) *
            (margin * (√(Fintype.card G) * (Fintype.card G - 1)))) := by gcongr
      _ = _ := by linear_combination Fintype.card G * margin * (Fintype.card G - 1) * root
  have same := (sum_eq_sum_iff_of_le fun j _ => (unit_le j).trans (centred_le j)).mp
    (le_antisymm (sum_le_sum fun j _ => (unit_le j).trans (centred_le j)) total) j (mem_univ j)
  have left_ne := left_ne_zero_of_mul (left_ne_zero_of_mul nonzero)
  have right_ne := right_ne_zero_of_mul (left_ne_zero_of_mul nonzero)
  have out_ne := right_ne_zero_of_mul nonzero
  have kept : size (out j) ≤ size (centred (out j)) := by
    have positive : 0 < √(Fintype.card G) * (size (left j) * size (right j)) :=
      mul_pos (Real.sqrt_pos.mpr card_pos) (mul_pos ((zero_le_size _).lt_of_ne left_ne.symm)
        ((zero_le_size _).lt_of_ne right_ne.symm))
    refine le_of_mul_le_mul_left ?_ positive
    linarith [unit_le j]
  rw [centred_eq_of_size_le kept] at same
  exact exists_character_of_weightedPairing_eq balanced spread_nonneg small steady
    (size_ne_zero.mp left_ne) (size_ne_zero.mp right_ne) (size_ne_zero.mp out_ne) same.ge

/-- **A layer of largest margin on the seen pairs leads by exactly this margin on every pair**, the
hidden ones included, and over every wrong candidate (`experiments/hidden_pair_margin/README.md`,
§ *The theorem to aim at*, for product units). -/
theorem lead_eq_of_largest_margin (balanced : Balanced seen weight)
    (positive : ∀ x y, (x, y) ∈ seen → 0 < weight x y) (spread_nonneg : 0 ≤ spread)
    (small : spread ^ 2 + 2 * spread < 1) (steady : Steady spread weight)
    (leads : ∀ x y, (x, y) ∈ seen → ∀ q, q ≠ x + y → margin ≤ lead left right out x y q)
    (largest : cost left right out ≤ margin * (√(Fintype.card G) * (Fintype.card G - 1)))
    (x y : G) {q : G} (wrong : q ≠ x + y) : lead left right out x y q = margin := by
  have card_pos : (0 : ℝ) < Fintype.card G := Nat.cast_pos.mpr Fintype.card_pos
  have root := Real.mul_self_sqrt card_pos.le
  have nonneg (x y : G) : 0 ≤ weight x y := by
    by_cases mem : (x, y) ∈ seen
    · exact (positive x y mem).le
    · rw [balanced.hidden x y mem]
  have single (j : k) := (em (size (left j) * size (right j) * size (out j) = 0)).imp
    (fun zero => product_eq_zero_of_size zero)
    (single_of_largest_margin balanced nonneg spread_nonneg small steady leads largest j)
  obtain ⟨y', mem⟩ := balanced.exists_seen 0
  -- The scores move with the pair, so the lead is that of a seen pair.
  have moved : lead left right out x y q =
      lead left right out 0 y' (q - (x + y) + (0 + y')) := by
    rw [lead, lead, unitScores_of_characters single x y (x + y) 0 y',
      unitScores_of_characters single x y q 0 y', sub_self, zero_add (0 + y')]
  have other : q - (x + y) + (0 + y') ≠ 0 + y' := by
    rw [Ne, add_eq_right, sub_eq_zero]
    exact wrong
  rw [moved]
  generalize q - (x + y) + (0 + y') = q' at other
  -- At the largest margin no weighted lead of a seen pair is above it.
  have slack (x y : G) : 0 ≤ weight x y * ∑ q ∈ univ.erase (x + y),
      (lead left right out x y q - margin) := by
    by_cases mem : (x, y) ∈ seen
    · exact mul_nonneg (nonneg x y) (sum_nonneg fun q outside =>
        sub_nonneg.mpr (leads x y mem q (ne_of_mem_erase outside)))
    · rw [balanced.hidden x y mem, zero_mul]
  have value (x y : G) : weight x y * ∑ q ∈ univ.erase (x + y),
      (lead left right out x y q - margin) = weight x y * ∑ q, lead left right out x y q -
        weight x y * (margin * (Fintype.card G - 1)) := by
    rw [← add_sum_erase univ (lead left right out x y) (mem_univ (x + y)),
      show lead left right out x y (x + y) = 0 by simp [lead], zero_add, sum_sub_distrib, sum_const,
      card_erase_of_mem (mem_univ _), card_univ, nsmul_eq_mul, Nat.cast_sub Fintype.card_pos,
      Nat.cast_one]
    ring
  have total : ∑ x, ∑ y, weight x y * ∑ q ∈ univ.erase (x + y),
      (lead left right out x y q - margin) ≤ 0 := by
    rw [sum_congr rfl fun x _ => sum_congr rfl fun y _ => value x y]
    simp only [sum_sub_distrib, ← sum_mul, balanced.sum]
    rw [sum_weight_mul_lead]
    have above := (re_sum_le_cost balanced spread_nonneg small.le steady left right out).trans
      (mul_le_mul_of_nonneg_left largest (Real.sqrt_nonneg _))
    have scaled := mul_le_mul_of_nonneg_left above card_pos.le
    have same : Fintype.card G * (√(Fintype.card G) *
        (margin * (√(Fintype.card G) * (Fintype.card G - 1)))) =
          (Fintype.card G : ℝ) ^ 2 * (margin * (Fintype.card G - 1)) := by
      linear_combination Fintype.card G * margin * (Fintype.card G - 1) * root
    linarith
  have none := (sum_eq_zero_iff_of_nonneg fun x _ => sum_nonneg fun y _ => slack x y).mp
    (le_antisymm total (sum_nonneg fun x _ => sum_nonneg fun y _ => slack x y)) 0 (mem_univ 0)
  have at_pair := (sum_eq_zero_iff_of_nonneg fun y _ => slack 0 y).mp none y' (mem_univ y')
  have leads_zero := (mul_eq_zero.mp at_pair).resolve_left (positive 0 y' mem).ne'
  exact sub_eq_zero.mp ((sum_eq_zero_iff_of_nonneg fun q outside =>
    sub_nonneg.mpr (leads 0 y' mem q (ne_of_mem_erase outside))).mp leads_zero q'
    (mem_erase.mpr ⟨other, mem_univ q'⟩))

end Transformer.TwoBases.HiddenPairs
