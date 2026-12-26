module

public import Transformer.Grokking.FlatSpectrum.OneHotFill
public import Transformer.TwoBases.TablePrice.FreePairs

/-!
# When every pair has weights of its own, the table is always the cheaper one

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E, for the nuclear norm of the
scores as a matrix of pairs and candidates (`FreePairs.lean`).

* `nuclearNorm_freeTable_le`: a table, zero at the hidden pairs, needs `(|G| - 1) √(n / |G|)` for
  `n` seen pairs. So it is cheaper than every clock until all `|G|²` pairs are seen
  (`freeTable_lt_clock`), and the order never turns.
* `isLeast_nuclearNorm`: if every answer has the same number of seen pairs, no scores are cheaper.
* `hidden_zero_of_least`: the cheapest scores of all are zero at every hidden pair.

So hypothesis E is false in this measure. What makes the clock the cheaper one for product units is
that a unit there must build its pair out of `x` and `c` by a product.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset Matrix
open Transformer.Grokking.FlatSpectrum
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {seen : Finset (G × G)}
  {scores : Matrix (G × G) G ℂ}

/-- The table with free pairs: the label less its mean at the seen pairs, and zero at the hidden
ones. -/
noncomputable def freeTable (seen : Finset (G × G)) : Matrix (G × G) G ℂ :=
  Matrix.of fun pair answer =>
    if pair ∈ seen then centered (Pi.single (pair.1 + pair.2) 1) answer else 0

lemma matrixLeads_freeTable (seen : Finset (G × G)) : MatrixLeads (freeTable seen) seen :=
  fun pair member answer wrong => by
    simp only [freeTable, Matrix.of_apply, member, ite_true, re_centered_single, wrong, ite_false]
    linarith

omit [AddCommGroup G] in
/-- Labels less their means multiply to one of them. -/
lemma sum_centered_single_mul [Nonempty G] (first second : G) :
    ∑ i, centered (Pi.single first 1 : G → ℂ) i * star (centered (Pi.single second 1 : G → ℂ) i) =
      centered (Pi.single first 1) second := by
  have card_ne : (Fintype.card G : ℂ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have zero : ∑ i, centered (Pi.single first 1 : G → ℂ) i = 0 := by
    simp [centered_single, card_ne]
  have term : ∀ i, centered (Pi.single first 1 : G → ℂ) i *
      star (centered (Pi.single second 1 : G → ℂ) i) =
        (if i = second then centered (Pi.single first 1) i else 0) -
          centered (Pi.single first 1) i * (Fintype.card G : ℂ)⁻¹ := fun i => by
    rw [centered_single second]
    split_ifs <;> simp [mul_sub]
  rw [sum_congr rfl fun i _ => term i, sum_sub_distrib, ← sum_mul, zero, zero_mul, sub_zero,
    sum_ite_eq', ite_eq_left (mem_univ second)]

/-- **The table with free pairs costs at most `(|G| - 1) √(n / |G|)`.** -/
theorem nuclearNorm_freeTable_le (seen : Finset (G × G)) :
    nuclearNorm (freeTable seen) ≤
      (Fintype.card G - 1) * √(#seen / Fintype.card G : ℝ) := by
  have card_pos : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  have card_one : (1 : ℝ) ≤ Fintype.card G := by exact_mod_cast Fintype.card_pos
  rcases seen.eq_empty_or_nonempty with rfl | nonempty
  · have zero : freeTable (∅ : Finset (G × G)) = 0 := by ext; simp [freeTable]
    simp [zero, nuclearNorm_zero]
  have seen_pos : (0 : ℝ) < #seen := by exact_mod_cast nonempty.card_pos
  -- the pairs carry `1 / scale` and the candidates `scale`
  set scale := √(√(#seen / Fintype.card G : ℝ)) with scale_def
  have ratio_pos : (0 : ℝ) < #seen / Fintype.card G := by positivity
  have scale_pos : 0 < scale := Real.sqrt_pos.mpr (Real.sqrt_pos.mpr ratio_pos)
  have scale_sq : scale ^ 2 = √(#seen / Fintype.card G : ℝ) := Real.sq_sqrt (Real.sqrt_nonneg _)
  have scale_four : (scale ^ 2) * scale ^ 2 = #seen / Fintype.card G := by
    rw [scale_sq, Real.mul_self_sqrt ratio_pos.le]
  have unit_sq : ∀ x : G, ∑ i, ‖centered (Pi.single x 1 : G → ℂ) i‖ ^ 2 =
      1 - 1 / (Fintype.card G : ℝ) := fun x => by
    rw [← size_sq_eq_sum, Layer.size_centered_single_sq]
  set first : Matrix (G × G) G ℂ := Matrix.of fun pair i =>
    if pair ∈ seen then ((scale⁻¹ : ℝ) : ℂ) * centered (Pi.single (pair.1 + pair.2) 1) i else 0
  set second : Matrix G G ℂ := Matrix.of fun answer i =>
    ((scale : ℝ) : ℂ) * centered (Pi.single answer 1) i
  have product : freeTable seen = first * secondᴴ := by
    ext pair answer
    have scale_ne : ((scale : ℝ) : ℂ) ≠ 0 := by exact_mod_cast scale_pos.ne'
    simp only [freeTable, first, second, Matrix.mul_apply, conjTranspose_apply, Matrix.of_apply]
    split_ifs with member
    · rw [← sum_centered_single_mul]
      refine sum_congr rfl fun i _ => ?_
      rw [star_mul', Complex.star_def, Complex.conj_ofReal]
      push_cast
      field_simp
    · simp
  have first_sq : frobeniusSq first = #seen * ((scale⁻¹) ^ 2 * (1 - 1 / (Fintype.card G : ℝ))) := by
    have row : ∀ pair, ∑ i, ‖first pair i‖ ^ 2 =
        if pair ∈ seen then (scale⁻¹) ^ 2 * (1 - 1 / (Fintype.card G : ℝ)) else 0 := fun pair => by
      simp only [first, Matrix.of_apply]
      split_ifs
      · simp only [norm_mul, mul_pow, Complex.norm_real, Real.norm_eq_abs, sq_abs, ← mul_sum,
          unit_sq]
      · simp
    rw [frobeniusSq, sum_congr rfl fun pair _ => row pair, sum_ite_mem, univ_inter, sum_const,
      nsmul_eq_mul]
  have second_sq : frobeniusSq second =
      Fintype.card G * (scale ^ 2 * (1 - 1 / (Fintype.card G : ℝ))) := by
    have row : ∀ answer, ∑ i, ‖second answer i‖ ^ 2 =
        scale ^ 2 * (1 - 1 / (Fintype.card G : ℝ)) := fun answer => by
      simp only [second, Matrix.of_apply, norm_mul, mul_pow, Complex.norm_real, Real.norm_eq_abs,
        sq_abs, ← mul_sum, unit_sq]
    rw [frobeniusSq, sum_congr rfl fun answer _ => row answer, sum_const, card_univ, nsmul_eq_mul]
  refine (nuclearNorm_le_of_eq_mul first second product).trans_eq ?_
  rw [first_sq, second_sq, ← scale_sq]
  have seen_eq : (#seen : ℝ) = scale ^ 2 * scale ^ 2 * Fintype.card G := by
    rw [scale_four]
    field_simp
  rw [seen_eq]
  field_simp
  ring

/-- **The order never turns**: while some pair is hidden, the table with free pairs is cheaper than
every clock that leads by `1` at some pair. -/
theorem freeTable_lt_clock (some_hidden : seen ≠ univ) (nontrivial : 1 < Fintype.card G)
    {clock : G → ℂ} (value : ∀ pair q, scores pair q = clock (q - pair.1 - pair.2))
    {led : Finset (G × G)} (nonempty : led.Nonempty) (leads : MatrixLeads scores led) :
    nuclearNorm (freeTable seen) < nuclearNorm scores := by
  have card_gt : (1 : ℝ) < Fintype.card G := by exact_mod_cast nontrivial
  have fewer : (#seen : ℝ) < Fintype.card G * Fintype.card G := by
    have h := (card_lt_iff_ne_univ seen).mpr some_hidden
    rw [Fintype.card_prod] at h
    exact_mod_cast h
  refine (nuclearNorm_freeTable_le seen).trans_lt
    (lt_of_lt_of_le ?_ (clock_le_nuclearNorm value nonempty leads))
  refine mul_lt_mul_of_pos_left (Real.sqrt_lt_sqrt (by positivity) ?_) (by linarith)
  rwa [div_lt_iff₀ (by positivity)]

/-- **With free pairs the cheapest scores say nothing of a hidden pair**: they are zero there. -/
theorem hidden_zero_of_least (leads : MatrixLeads scores seen)
    (least : ∀ other, MatrixLeads other seen → nuclearNorm scores ≤ nuclearNorm other)
    {pair : G × G} (hidden : pair ∉ seen) (answer : G) : scores pair answer = 0 := by
  by_contra nonzero
  refine (nuclearNorm_updateRow_zero_lt scores nonzero).not_ge
    (least _ fun other member q wrong => ?_)
  have different : other ≠ pair := fun same => hidden (same ▸ member)
  rw [Matrix.updateRow_ne different]
  exact leads other member q wrong

/-- **The least nuclear norm** of scores that lead by `1` at the seen pairs, if every answer has
`count` of them. It is that of the table, and reaches the price of the clock only at `count = |G|`,
when no pair is hidden. -/
theorem isLeast_nuclearNorm {count : ℕ}
    (even : ∀ answer, #{pair ∈ seen | pair.1 + pair.2 = answer} = count) :
    IsLeast (nuclearNorm '' {scores : Matrix (G × G) G ℂ | MatrixLeads scores seen})
      ((Fintype.card G - 1) * √(count : ℝ)) := by
  have card_pos : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  have total : (#seen : ℝ) = Fintype.card G * count := by
    have h := card_eq_sum_card_fiberwise (s := seen) (t := (univ : Finset G))
      (f := fun pair => pair.1 + pair.2) fun _ _ => mem_coe.mpr (mem_univ _)
    rw [sum_congr rfl fun answer _ => even answer, sum_const, card_univ, smul_eq_mul] at h
    exact_mod_cast h
  have lower : ∀ scores : Matrix (G × G) G ℂ, MatrixLeads scores seen →
      (Fintype.card G - 1) * √(count : ℝ) ≤ nuclearNorm scores := fun scores leads => by
    refine le_of_root_mul_le (Nat.cast_nonneg _) (nuclearNorm_nonneg _) ?_
    rw [← total]
    exact card_le_nuclearNorm leads fun answer => (even answer).le
  refine ⟨⟨freeTable seen, matrixLeads_freeTable seen, le_antisymm ?_
    (lower _ (matrixLeads_freeTable seen))⟩, ?_⟩
  · refine (nuclearNorm_freeTable_le seen).trans_eq ?_
    rw [total, mul_div_cancel_left₀ _ card_pos.ne']
  · rintro _ ⟨scores, leads, rfl⟩
    exact lower scores leads

/-! The witnesses, modulo 97. In the first one pair is hidden, and the clock is the table of all
pairs. In the others the pairs with `x = 0` are hidden, so that every answer has 96 seen ones. -/

example := freeTable_lt_clock (G := ZMod 97) (seen := {(0, 0)}ᶜ) (led := univ)
  (scores := freeTable univ) (clock := centered (Pi.single 0 1))
  (fun all => by simpa using Finset.ext_iff.mp all (0, 0))
  (by rw [ZMod.card]; norm_num) (fun pair q => by
    rw [freeTable, Matrix.of_apply, ite_eq_left (mem_univ pair), centered_single, centered_single,
      if_congr sub_sub_eq_zero rfl rfl]) univ_nonempty
  (matrixLeads_freeTable univ)

lemma even_without_zero (answer : ZMod 97) :
    #{pair ∈ ({pair | pair.1 ≠ 0} : Finset (ZMod 97 × ZMod 97)) |
      pair.1 + pair.2 = answer} = 96 := by
  have image : ({pair ∈ ({pair | pair.1 ≠ 0} : Finset (ZMod 97 × ZMod 97)) |
      pair.1 + pair.2 = answer} : Finset (ZMod 97 × ZMod 97)) =
        (univ.erase (0 : ZMod 97)).image fun x => (x, answer - x) := by
    ext ⟨x, c⟩
    simp only [mem_filter, mem_univ, true_and, mem_image, mem_erase, and_true, Prod.mk.injEq]
    constructor
    · rintro ⟨nonzero, rfl⟩
      exact ⟨x, nonzero, rfl, by abel⟩
    · rintro ⟨y, nonzero, rfl, rfl⟩
      exact ⟨nonzero, by abel⟩
  rw [image, card_image_of_injective _ fun _ _ same => (Prod.mk.inj same).1,
    card_erase_of_mem (mem_univ _), card_univ, ZMod.card]

example := isLeast_nuclearNorm even_without_zero

example (answer : ZMod 97) : freeTable
    ({pair | pair.1 ≠ 0} : Finset (ZMod 97 × ZMod 97)) (0, 1) answer = 0 :=
  hidden_zero_of_least (matrixLeads_freeTable _) (fun other leads => by
    have least := isLeast_nuclearNorm even_without_zero
    refine le_trans ?_ (least.2 ⟨other, leads, rfl⟩)
    refine (nuclearNorm_freeTable_le _).trans_eq ?_
    have total : #({pair | pair.1 ≠ 0} : Finset (ZMod 97 × ZMod 97)) = 97 * 96 := by
      rw [card_eq_sum_card_fiberwise (t := (univ : Finset (ZMod 97)))
        (f := fun pair => pair.1 + pair.2) fun _ _ => mem_coe.mpr (mem_univ _),
        sum_congr rfl fun answer _ => even_without_zero answer, sum_const, card_univ, ZMod.card,
        smul_eq_mul]
    rw [total, ZMod.card]
    norm_num) (by simp) answer

end Transformer.TwoBases.TablePrice
