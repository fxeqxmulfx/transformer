module

public import Transformer.TwoBases.SelfFound.SizeLayer
public import Transformer.TwoBases.SelfFound.SizePrune

/-!
# Weight decay on one layer: the cheapest fit has one character in each unit

Source: the question whether weight decay makes product units find their bases by themselves, for
one operation. `least_size` (T8b) counts the product of the three sizes of a unit; training with
weight decay counts the sum of their squares. The layer may have any number of units.

* `least_decay`: a layer that reproduces the labels of the sum in `G` has weight decay at least
  `3 |G| ^ (4/3)`.
* `exists_character_of_least_decay`: in a layer that attains it, each unit is zero or a single
  character of `G`: `left` and `right` are multiples of the character and `out` of its conjugate.

The table of the labels has `|G|` orthogonal columns of squared length `|G|`, so it carries a frame
of volume `1` to one of volume `|G| ^ |G|`, and a layer does this only with enough weight decay
(`volume_unitTable_le`). The inequality alone is also `productCost_le` for this table; the volume
adds what happens at equality.

What is built in: a unit multiplies one function of each input, and the weights are complex.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate

section Root

/-- `|G| ^ (4/3)` is `|G|` times its cube root. -/
lemma rpow_four_thirds {count : ℝ} (hcount : 0 < count) :
    count ^ (4 / 3 : ℝ) = count * count ^ (1 / 3 : ℝ) := by
  rw [show (4 / 3 : ℝ) = 1 + 1 / 3 by norm_num, Real.rpow_add hcount, Real.rpow_one]

lemma rpow_third_cube {count : ℝ} (hcount : 0 ≤ count) : (count ^ (1 / 3 : ℝ)) ^ 3 = count := by
  rw [← Real.rpow_natCast, ← Real.rpow_mul hcount]
  norm_num

end Root

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {k : Type*} [Fintype k]
  {left right out : k → G → ℂ}

/-- The columns of the table of the labels are orthogonal and have the squared length `|G|`. -/
lemma gram_of_fits (fits : FitsLabels left right out) :
    (unitTable left right out)ᴴ * unitTable left right out = ((Fintype.card G : ℝ) : ℂ) • 1 := by
  ext z w
  have hentry : ∀ inputs answer, unitTable left right out inputs answer =
      if answer = inputs.1 + inputs.2 then 1 else 0 := fun inputs answer =>
    fits inputs.1 inputs.2 answer
  simp only [Matrix.mul_apply, conjTranspose_apply, hentry, Fintype.sum_prod_type,
    Matrix.smul_apply, Matrix.one_apply, smul_eq_mul]
  have hinner : ∀ x : G, ∑ y, star (if z = x + y then (1 : ℂ) else 0) *
      (if w = x + y then 1 else 0) = if z = w then 1 else 0 := fun x => by
    rw [Finset.sum_eq_single (z - x)]
    · simp [eq_comm]
    · intro y _ hy
      have : z ≠ x + y := fun h => hy (by rw [h]; abel)
      simp [this]
    · simp
  simp only [hinner, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  simp

/-- A table whose columns are orthogonal and of one positive length has independent columns. -/
lemma independent_of_gram {a ι : Type*} [Fintype a] [Fintype ι] [DecidableEq ι]
    {frame : Matrix a ι ℂ} {scale : ℝ} (positive : 0 < scale)
    (gram : frameᴴ * frame = (scale : ℂ) • 1) : Function.Injective frame.mulVec := fun x y h => by
  have hxy := congrArg (frameᴴ *ᵥ ·) h
  simp only [mulVec_mulVec, gram, smul_mulVec, one_mulVec] at hxy
  exact smul_right_injective _ (by exact_mod_cast positive.ne') hxy

example : Function.Injective (1 : Matrix (Fin 2) (Fin 2) ℂ).mulVec :=
  independent_of_gram one_pos (by simp)

/-- What `volume_unitTable_le` says about a layer that reproduces the labels. -/
lemma volume_of_fits (fits : FitsLabels left right out) :
    (Fintype.card G : ℝ) ≤ (weightDecay left right out / (3 * Fintype.card G)) ^ 3 ∧
    ((weightDecay left right out / (3 * Fintype.card G)) ^ 3 = Fintype.card G →
      (∀ j, ∃ both : G → ℂ, ∀ x y, left j x * right j y = both (x + y)) ∧
      open Classical in ∃ dual : Matrix G k ℂ, Matrix.of out * dual = unitSizes left) := by
  classical
  have hcard : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  have hgram := gram_of_fits fits
  have hframe : volume (1 : Matrix G G ℂ) = 1 := by
    rw [volume_of_gram (scale := 1) (by simp), one_pow]
  have hvolume := volume_of_gram hgram
  have h := volume_unitTable_le (left := left) (right := right) (out := out)
    (frame := (1 : Matrix G G ℂ)) (by
      rw [Matrix.mul_one]; exact independent_of_gram hcard hgram)
  rw [Matrix.mul_one, hframe, one_mul, hvolume] at h
  have hdecay : 0 ≤ weightDecay left right out := Finset.sum_nonneg fun j _ => by positivity
  refine ⟨le_of_pow_le_pow_left₀ Fintype.card_ne_zero (by positivity) h.1, fun attained => ?_⟩
  obtain ⟨hproduct, hdual⟩ := h.2 (by rw [attained])
  refine ⟨fun j => ?_, hdual⟩
  obtain ⟨both, hboth⟩ := hproduct j
  refine ⟨both, fun x y => ?_⟩
  rw [hboth, mulVec, dotProduct]
  have hentry : ∀ z, unitTable left right out (x, y) z = if z = x + y then 1 else 0 :=
    fun z => fits x y z
  simp [hentry]

/-- **The labels of the sum in `G` cost a weight decay of at least `3 |G| ^ (4/3)`**, with any
number of units. -/
theorem least_decay (fits : FitsLabels left right out) :
    3 * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ) ≤ weightDecay left right out := by
  have hcard : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  have h := (volume_of_fits fits).1
  nth_rw 1 [← rpow_third_cube hcard.le] at h
  have hdecay : 0 ≤ weightDecay left right out := Finset.sum_nonneg fun j _ => by positivity
  have hroot := le_of_pow_le_pow_left₀ three_ne_zero (by positivity) h
  rw [le_div_iff₀ (by positivity)] at hroot
  rw [rpow_four_thirds hcard]
  linarith

omit [Fintype G] in
/-- The labels do not change when `right` and `out` trade places under a change of sign. -/
lemma FitsLabels.swap (fits : FitsLabels left right out) :
    FitsLabels left (fun j x => out j (-x)) fun j x => right j (-x) := fun x y z => by
  have h := fits x (-z) (-y)
  simp only [unitScores] at h ⊢
  calc _ = ∑ j, left j x * right j (-z) * out j (-y) :=
        Finset.sum_congr rfl fun j _ => by ring
    _ = _ := by
        rw [h]
        refine if_congr ⟨fun h => ?_, fun h => ?_⟩ rfl rfl
        · rw [neg_eq_iff_add_eq_zero] at h
          rw [← sub_eq_zero, ← neg_eq_zero, ← h]; abel
        · rw [h]; abel

/-- **A fit of least weight decay has one character in each unit.** At any number of units, a unit
is zero, or `left` and `right` are multiples of one character and `out` is a multiple of its
conjugate. -/
theorem exists_character_of_least_decay (fits : FitsLabels left right out)
    (attained : weightDecay left right out = 3 * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ)) (j : k) :
    (left j = 0 ∧ right j = 0 ∧ out j = 0) ∨
    left j 0 ≠ 0 ∧ right j 0 ≠ 0 ∧ out j 0 ≠ 0 ∧ ∃ character : AddChar G ℂ,
      (∀ x, left j x = left j 0 * character x) ∧ (∀ x, right j x = right j 0 * character x) ∧
      ∀ x, out j x = out j 0 * conj (character x) := by
  have hcard : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  have hcube : (weightDecay left right out / (3 * Fintype.card G)) ^ 3 = Fintype.card G := by
    rw [attained, rpow_four_thirds hcard, ← mul_assoc, mul_div_cancel_left₀ _ (by positivity),
      rpow_third_cube hcard.le]
  have hswap : weightDecay left (fun j x => out j (-x)) (fun j x => right j (-x)) =
      weightDecay left right out := by
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [size_neg, size_neg]
    ring
  have hpruned : FitsLabels (prune left right out left) (prune left right out right)
      (prune left right out out) := fun x y z =>
    (congrFun (congrFun (unitTable_prune left right out) (x, y)) z).trans (fits x y z)
  refine (alive_or_zero (attained.trans_le (least_decay hpruned)) j).symm.imp_right fun alive => ?_
  obtain ⟨both, hboth⟩ := ((volume_of_fits fits).2 hcube).1 j
  obtain ⟨apart, hapart⟩ := ((volume_of_fits fits.swap).2 (hswap ▸ hcube)).1 j
  exact exists_character_of_products hboth hapart alive.1 alive.2.1 alive.2.2

example := least_decay (G := ZMod 1) (left := fun _ : Fin 1 => 1) (right := fun _ => 1)
  (out := fun _ => 1) (fun x y z => by simp [unitScores, Subsingleton.elim z (x + y)])

/-- On the group of one element, one unit of three ones fits and its weight decay is `3`. -/
example := exists_character_of_least_decay (G := ZMod 1) (left := fun _ : Fin 1 => 1)
  (right := fun _ => 1) (out := fun _ => 1)
  (fun x y z => by simp [unitScores, Subsingleton.elim z (x + y)])
  (by norm_num [weightDecay, size]) 0

end Transformer.TwoBases.SelfFound
