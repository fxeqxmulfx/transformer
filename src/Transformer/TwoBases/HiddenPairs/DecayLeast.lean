module

public import Transformer.TwoBases.HiddenPairs.Clock
public import Transformer.TwoBases.HiddenPairs.DecayAttained
public import Transformer.TwoBases.HiddenPairs.DecayRoots
public import Transformer.TwoBases.HiddenPairs.FewHidden

/-!
# The clock has the least weight decay among the layers that fit the seen pairs

Source: `experiments/capri_milli_mixed/README.md`, § *Weight decay and the hidden pairs*, and
`experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, for product units. `Least` counts
the product of the three sizes of a unit. Here the size is the ordinary one, the sum of the squares of
all weights. Some pairs `(x, c)` are hidden, and the condition on them is that of `Least`: the seen pairs
carry weights that are `Balanced` and `Steady` with `spread ≤ √2 - 1`.

* `le_weightDecay_of_fitsSeen`: **every layer that fits the seen pairs, of any width, has a weight decay of
  at least `3 |G| ^ (4/3)`**, as if every pair were seen (`SelfFound.least_decay`).
* `fitsLabels_of_least_weightDecay`: **a layer that fits the seen pairs with this weight decay reproduces
  the labels of all pairs**, the hidden ones included, when `spread < √2 - 1`.
* `exists_character_of_least_weightDecay`: and each of its units is zero or a single character.
* `isLeast_weightDecay`: the bound is attained when there are at least `|G|` units.

**Why.** Pairs with one answer are added up with the balanced weights. On the hidden pairs these are `0`,
so what comes out is known: `|G|` times the identity. A unit reads there at most `√|G|` times the product
of its sizes, as in `Least`, and `DecayVolume` bounds the volume of such a table by the weight decay.

**What it does not say.** That training finds such a layer. It is about exact fits of the labels and about
units that multiply three complex functions, of `a / b`, of `c` and of the candidate. With real weights the
bound holds, but no layer attains it when `|G|` is odd (`DecayReal`).
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open scoped ComplexConjugate
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] {k : Type*} [Fintype k] {seen : Finset (G × G)}
  {weight : G → G → ℝ} {spread : ℝ} {left right out : k → G → ℂ}

omit [AddCommGroup G] in
/-- A function that meets every other one with at most `bound` times its size is no larger. -/
lemma size_le_of_meets {function : G → ℂ} {bound : ℝ} (bound_nonneg : 0 ≤ bound)
    (meets : ∀ other : G → ℂ, ‖∑ z, function z * other z‖ ≤ bound * size other) :
    size function ≤ bound := by
  have itself := meets fun z => conj (function z)
  have same : size (fun z => conj (function z)) = size function := by simp [size]
  have square : ∑ z, function z * conj (function z) = ((size function ^ 2 : ℝ) : ℂ) := by
    rw [size_sq_eq_sum]
    push_cast
    exact sum_congr rfl fun z _ => Complex.mul_conj' _
  rw [square, same, Complex.norm_real, Real.norm_of_nonneg (sq_nonneg _), sq] at itself
  rcases (zero_le_size function).eq_or_lt with none | some_size
  · rwa [← none]
  · exact le_of_mul_le_mul_right itself some_size

/-- With balanced and steady weights a unit reads at most `√|G|` times its sizes. -/
lemma size_weightedMeeting_le (balanced : Balanced seen weight) (spread_nonneg : 0 ≤ spread)
    (small : spread ^ 2 + 2 * spread ≤ 1) (steady : Steady spread weight) (left right : G → ℂ) :
    size (weightedMeeting weight left right) ≤ √(Fintype.card G) * (size left * size right) :=
  size_le_of_meets (mul_nonneg (Real.sqrt_nonneg _) (mul_nonneg (zero_le_size _) (zero_le_size _)))
    fun other => weightedPairing_eq weight left right other ▸
      (norm_weightedPairing_le balanced spread_nonneg small steady left right other).trans_eq (by ring)

variable [DecidableEq G]

omit [DecidableEq G] in
/-- Weighted readings times what the units write are weighted scores. -/
lemma sum_weightedMeeting_mul (numbers : G → G → ℝ) (left right out : k → G → ℂ) (answer candidate : G) :
    ∑ j, weightedMeeting numbers (left j) (right j) answer * out j candidate =
      ∑ x, (numbers x (answer - x) : ℂ) * unitScores left right out x (answer - x) candidate := by
  simp only [weightedMeeting, unitScores, sum_mul, mul_sum]
  rw [sum_comm]
  exact sum_congr rfl fun x _ => sum_congr rfl fun j _ => by ring

/-- **What the units read and write is known from the seen pairs**: `|G|` at the right answer and `0`
at every other candidate. -/
lemma readTable_of_fits (balanced : Balanced seen weight) (fits : FitsSeen seen left right out) :
    readTable (fun j => weightedMeeting weight (left j) (right j)) out =
      ((Fintype.card G : ℝ) : ℂ) • 1 := by
  ext answer candidate
  have known (x : G) : (weight x (answer - x) : ℂ) * unitScores left right out x (answer - x) candidate =
      weight x (answer - x) * if answer = candidate then 1 else 0 := by
    by_cases mem : (x, answer - x) ∈ seen
    · rw [fits x _ mem, add_sub_cancel]
      simp only [eq_comm]
    · rw [balanced.hidden _ _ mem, Complex.ofReal_zero, zero_mul, zero_mul]
  have total : ∑ x, (weight x (answer - x) : ℂ) = (Fintype.card G : ℝ) := by
    exact_mod_cast balanced.answer answer
  rw [readTable, Matrix.of_apply, sum_weightedMeeting_mul, sum_congr rfl fun x _ => known x, ← sum_mul,
    total, Matrix.smul_apply, Matrix.one_apply, smul_eq_mul]

lemma volume_of_fitsSeen (balanced : Balanced seen weight) (fits : FitsSeen seen left right out) :
    volume (readTable (fun j => weightedMeeting weight (left j) (right j)) out) =
      ((Fintype.card G : ℝ) ^ 2) ^ Fintype.card G := by
  rw [readTable_of_fits balanced fits, volume_smul, volume_one, mul_one]

/-- **The clock has the least weight decay among the layers that fit the seen pairs**, `3 |G| ^ (4/3)`,
at any width. The seen pairs carry balanced weights that are steady with `spread ≤ √2 - 1`. -/
theorem le_weightDecay_of_fitsSeen (balanced : Balanced seen weight) (spread_nonneg : 0 ≤ spread)
    (small : spread ^ 2 + 2 * spread ≤ 1) (steady : Steady spread weight)
    (fits : FitsSeen seen left right out) :
    3 * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ) ≤ weightDecay left right out := by
  have card_pos : (0 : ℝ) < Fintype.card G := Nat.cast_pos.mpr Fintype.card_pos
  have decay_nonneg : 0 ≤ weightDecay left right out := sum_nonneg fun j _ => by positivity
  have bound := volume_readTable_le (out := out) fun j =>
    size_weightedMeeting_le balanced spread_nonneg small steady (left j) (right j)
  rw [volume_of_fitsSeen balanced fits] at bound
  have cube := le_of_pow_le_pow_left₀ Fintype.card_ne_zero (by positivity) bound
  rw [sq] at cube
  have third := le_of_mul_le_mul_left cube card_pos
  nth_rw 1 [← rpow_third_cube card_pos.le] at third
  have root := le_of_pow_le_pow_left₀ three_ne_zero (by positivity) third
  rw [le_div_iff₀ (by positivity)] at root
  rw [rpow_four_thirds card_pos]
  linarith

/-- **The layer of least weight decay for the seen pairs answers the hidden ones.** If the seen pairs
carry balanced weights that are steady with `spread < √2 - 1`, a layer that fits them with a weight decay
of at most `3 |G| ^ (4/3)`, and none has less, reproduces the labels of all pairs. -/
theorem fitsLabels_of_least_weightDecay (balanced : Balanced seen weight) (spread_nonneg : 0 ≤ spread)
    (small : spread ^ 2 + 2 * spread < 1) (steady : Steady spread weight)
    (fits : FitsSeen seen left right out)
    (least : weightDecay left right out ≤ 3 * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ)) :
    FitsLabels left right out := by
  refine fitsLabels_of_least_cost balanced spread_nonneg small steady fits ?_
  rw [card_rpow_three_halves]
  exact cost_le_of_volume
    (fun j => size_weightedMeeting_le balanced spread_nonneg small.le steady (left j) (right j))
    (le_antisymm least (le_weightDecay_of_fitsSeen balanced spread_nonneg small.le steady fits))
    (volume_of_fitsSeen balanced fits).ge

/-- **Each unit of such a layer is zero or a single character**: `left` and `right` are multiples of it
and `out` of its conjugate. -/
theorem exists_character_of_least_weightDecay (balanced : Balanced seen weight)
    (spread_nonneg : 0 ≤ spread) (small : spread ^ 2 + 2 * spread < 1) (steady : Steady spread weight)
    (fits : FitsSeen seen left right out)
    (least : weightDecay left right out ≤ 3 * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ)) (j : k) :
    (left j = 0 ∧ right j = 0 ∧ out j = 0) ∨
      left j 0 ≠ 0 ∧ right j 0 ≠ 0 ∧ out j 0 ≠ 0 ∧ ∃ character : AddChar G ℂ,
        (∀ x, left j x = left j 0 * character x) ∧ (∀ x, right j x = right j 0 * character x) ∧
        ∀ x, out j x = out j 0 * conj (character x) :=
  exists_character_of_least_decay
    (fitsLabels_of_least_weightDecay balanced spread_nonneg small steady fits least)
    (le_antisymm least (le_weightDecay_of_fitsSeen balanced spread_nonneg small.le steady fits)) j

/-- **`3 |G| ^ (4/3)` is the least weight decay of a layer that fits the seen pairs**, at every width of
at least `|G|` units. -/
theorem isLeast_weightDecay (balanced : Balanced seen weight) (spread_nonneg : 0 ≤ spread)
    (small : spread ^ 2 + 2 * spread ≤ 1) (steady : Steady spread weight)
    (width : Fintype.card G ≤ Fintype.card k) :
    IsLeast {total | ∃ left right out : k → G → ℂ, FitsSeen seen left right out ∧
      weightDecay left right out = total} (3 * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ)) := by
  obtain ⟨left, right, out, fits, attained⟩ := exists_least_decay width
  refine ⟨⟨left, right, out, fitsSeen_of_fitsLabels fits seen, attained⟩, ?_⟩
  rintro total ⟨left', right', out', fits', rfl⟩
  exact le_weightDecay_of_fitsSeen balanced spread_nonneg small steady fits'

/-! The witness: modulo 11 the pair `(0, 0)` is hidden, and the layer is the clock with units of three
equal sizes. It attains the bounds of `DecayVolume` and `DecayAttained` as well. -/

example : ∃ left right out reads : Fin 11 → ZMod 11 → ℂ,
    volume (readTable reads out) = (Fintype.card (ZMod 11) *
      (weightDecay left right out / (3 * Fintype.card (ZMod 11))) ^ 3) ^ Fintype.card (ZMod 11) ∧
    (∀ j, size (left j) ≠ 0 →
      size (left j) ^ 2 = weightDecay left right out / (3 * Fintype.card (ZMod 11))) ∧
    cost left right out ≤ √(Fintype.card (ZMod 11)) * Fintype.card (ZMod 11) ∧
    FitsLabels left right out ∧ ∀ j, left j = 0 ∨ ∃ character : AddChar (ZMod 11) ℂ,
      ∀ x, left j x = left j 0 * character x := by
  obtain ⟨left, right, out, fits, attained⟩ := exists_least_decay (G := ZMod 11) (k := Fin 11) (by simp)
  obtain ⟨weight, balanced, -, steady⟩ := exists_balanced_of_few_hidden few_hidden_eleven
  have seen_fits := fitsSeen_of_fitsLabels fits {((0 : ZMod 11), (0 : ZMod 11))}ᶜ
  have bounded (j : Fin 11) :=
    size_weightedMeeting_le balanced (by norm_num) (by norm_num) steady (left j) (right j)
  have known := volume_of_fitsSeen balanced seen_fits
  have card_pos : (0 : ℝ) < Fintype.card (ZMod 11) := Nat.cast_pos.mpr Fintype.card_pos
  have rate : Fintype.card (ZMod 11) * (weightDecay left right out / (3 * Fintype.card (ZMod 11))) ^ 3 =
      (Fintype.card (ZMod 11) : ℝ) ^ 2 := by
    rw [attained, rpow_four_thirds card_pos, ← mul_assoc, mul_div_cancel_left₀ _ (by positivity),
      rpow_third_cube card_pos.le, sq]
  refine ⟨left, right, out, _, le_antisymm (volume_readTable_le bounded) (by rw [known, rate]),
    (sizes_of_volume bounded (by rw [attained]; positivity) (by rw [known, rate])).1,
    cost_le_of_volume bounded attained known.ge,
    fitsLabels_of_least_weightDecay balanced (by norm_num) (by norm_num) steady seen_fits attained.le,
    fun j => ?_⟩
  rcases exists_character_of_least_weightDecay balanced (by norm_num) (by norm_num) steady seen_fits
    attained.le j with none | ⟨-, -, -, character, reads, -, -⟩
  exacts [.inl none.1, .inr ⟨character, reads⟩]

example : ∃ weight : ZMod 11 → ZMod 11 → ℝ, Balanced {((0 : ZMod 11), (0 : ZMod 11))}ᶜ weight ∧
    IsLeast {total | ∃ left right out : Fin 12 → ZMod 11 → ℂ,
      FitsSeen {((0 : ZMod 11), (0 : ZMod 11))}ᶜ left right out ∧ weightDecay left right out = total}
      (3 * (Fintype.card (ZMod 11) : ℝ) ^ (4 / 3 : ℝ)) :=
  let ⟨weight, balanced, _, steady⟩ := exists_balanced_of_few_hidden few_hidden_eleven
  ⟨weight, balanced, isLeast_weightDecay balanced (by norm_num) (by norm_num) steady (by simp)⟩

end Transformer.TwoBases.HiddenPairs
