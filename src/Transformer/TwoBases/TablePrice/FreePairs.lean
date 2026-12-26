module

public import Transformer.Grokking.FlatSpectrum.Factorization
public import Transformer.TwoBases.TablePrice.Turn

/-!
# When every pair has weights of its own: what scores cost at least

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E, in the other measure of this
repository. If a network holds a free vector for every pair `(x, c)` and reads the scores out of it
linearly, weight decay charges the nuclear norm of the matrix of the scores, with a row for each
pair and a column for each candidate (`nuclearNorm_isLeast`).

* `card_le_nuclearNorm`: scores that lead by `1` at `n` seen pairs, of which at most `most` have the
  same answer, have `(1 - 1 / |G|) · n ≤ √most · ‖scores‖`.
* `clock_le_nuclearNorm`: a clock that leads by `1` at some pair has at least `(|G| - 1) √|G|`, as
  with product units.

`freeTable` is the table, the label less its mean at the seen pairs and zero at the hidden ones.
`FreeTable.lean` has its price.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset Matrix
open Transformer.Grokking.FlatSpectrum
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G]

/-- At every seen pair the answer leads each other candidate by at least `1`. -/
def MatrixLeads (scores : Matrix (G × G) G ℂ) (seen : Finset (G × G)) : Prop :=
  ∀ pair ∈ seen, ∀ answer, answer ≠ pair.1 + pair.2 →
    (scores pair answer).re + 1 ≤ (scores pair (pair.1 + pair.2)).re

variable [Fintype G] [DecidableEq G] {seen : Finset (G × G)} {scores : Matrix (G × G) G ℂ}

/-- An answer that leads by `1` leads the mean by `1 - 1 / |G|`. -/
lemma MatrixLeads.le_lift (leads : MatrixLeads scores seen) {pair : G × G}
    (member : pair ∈ seen) :
    1 - 1 / (Fintype.card G : ℝ) ≤ (centered (scores pair) (pair.1 + pair.2)).re := by
  -- one unit for each candidate writes the row
  have h := Layer.Leads.le_lift (seen := {pair}) (pair := pair)
    (layer := .ofUnits (k := G) (fun _ _ => 1) (fun _ _ => 1)
      fun answer => Pi.single answer (scores pair answer)) (fun other same answer wrong => by
        rw [mem_singleton] at same
        subst same
        simpa [Layer.scores_ofUnits, Pi.single_apply] using leads other member answer wrong)
    (mem_singleton_self pair)
  refine h.trans_eq (congrArg Complex.re (congrFun (congrArg centered (funext fun answer => ?_)) _))
  simp [Layer.scores_ofUnits, Pi.single_apply]

/-- **What scores with free pairs pay.** -/
theorem card_le_nuclearNorm (leads : MatrixLeads scores seen) {most : ℕ}
    (lines : ∀ answer, #{pair ∈ seen | pair.1 + pair.2 = answer} ≤ most) :
    (1 - 1 / (Fintype.card G : ℝ)) * #seen ≤ √most * nuclearNorm scores := by
  obtain ⟨width, first, second, product, cost⟩ := (nuclearNorm_isLeast scores).1
  -- the rows of `second` less their mean
  set shifted : G → Fin width → ℂ := fun answer i =>
    centered (fun q => star (second q i)) answer with shifted_def
  have entry : ∀ pair : G × G, centered (scores pair) (pair.1 + pair.2) =
      ∑ i, first pair i * shifted (pair.1 + pair.2) i := fun pair => by
    have row : ∀ q, scores pair q = ∑ i, first pair i * star (second q i) := fun q => by
      rw [product, Matrix.mul_apply]
      rfl
    simp only [shifted_def, centered, row]
    rw [Finset.sum_comm, sum_div, ← sum_sub_distrib]
    exact sum_congr rfl fun i _ => by rw [← mul_sum]; ring
  have shifted_le : ∑ answer, ∑ i, ‖shifted answer i‖ ^ 2 ≤ frobeniusSq second := by
    rw [Finset.sum_comm, frobeniusSq, Finset.sum_comm (s := (univ : Finset G))]
    refine sum_le_sum fun i _ => ?_
    have h := pow_le_pow_left₀ (zero_le_size _) (size_centered_le fun q => star (second q i)) 2
    simpa only [size_sq_eq_sum, norm_star] using h
  have row_le : ∀ pair ∈ seen, 1 - 1 / (Fintype.card G : ℝ) ≤
      √(∑ i, ‖first pair i‖ ^ 2) * √(∑ i, ‖shifted (pair.1 + pair.2) i‖ ^ 2) :=
    fun pair member => by
      refine (leads.le_lift member).trans ((Complex.re_le_norm _).trans ?_)
      rw [entry]
      have h := norm_sum_star_mul_le univ (fun i => star (first pair i))
        (shifted (pair.1 + pair.2))
      simpa only [star_star, norm_star] using h
  have repeated : ∑ pair ∈ seen, ∑ i, ‖shifted (pair.1 + pair.2) i‖ ^ 2 ≤
      most * frobeniusSq second := by
    rw [← sum_fiberwise_of_maps_to (g := fun pair : G × G => pair.1 + pair.2)
      (fun pair _ => mem_univ _)]
    refine le_trans (sum_le_sum fun answer _ => ?_)
      ((mul_sum _ _ _).symm.trans_le (mul_le_mul_of_nonneg_left shifted_le (Nat.cast_nonneg _)))
    rw [sum_congr rfl fun pair member => by rw [(mem_filter.mp member).2], sum_const, nsmul_eq_mul]
    exact mul_le_mul_of_nonneg_right (by exact_mod_cast lines answer)
      (sum_nonneg fun _ _ => sq_nonneg _)
  have first_le : ∑ pair ∈ seen, ∑ i, ‖first pair i‖ ^ 2 ≤ frobeniusSq first :=
    sum_le_univ_sum_of_nonneg fun _ => sum_nonneg fun _ _ => sq_nonneg _
  calc (1 - 1 / (Fintype.card G : ℝ)) * #seen
      = ∑ _pair ∈ seen, (1 - 1 / (Fintype.card G : ℝ)) := by
        rw [sum_const, nsmul_eq_mul, mul_comm]
    _ ≤ ∑ pair ∈ seen, √(∑ i, ‖first pair i‖ ^ 2) *
          √(∑ i, ‖shifted (pair.1 + pair.2) i‖ ^ 2) := sum_le_sum row_le
    _ ≤ √(∑ pair ∈ seen, ∑ i, ‖first pair i‖ ^ 2) *
          √(∑ pair ∈ seen, ∑ i, ‖shifted (pair.1 + pair.2) i‖ ^ 2) := by
        have square : ∀ f : G × G → ℝ, (∀ pair, 0 ≤ f pair) →
            ∑ pair ∈ seen, √(f pair) ^ 2 = ∑ pair ∈ seen, f pair := fun f nonneg =>
          sum_congr rfl fun pair _ => Real.sq_sqrt (nonneg pair)
        refine (Real.sum_mul_le_sqrt_mul_sqrt _ _ _).trans_eq ?_
        rw [square _ fun _ => sum_nonneg fun _ _ => sq_nonneg _,
          square _ fun _ => sum_nonneg fun _ _ => sq_nonneg _]
    _ ≤ √(frobeniusSq first) * √(most * frobeniusSq second) :=
        mul_le_mul (Real.sqrt_le_sqrt first_le) (Real.sqrt_le_sqrt repeated)
          (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
    _ ≤ √most * nuclearNorm scores := by
        rw [Real.sqrt_mul (Nat.cast_nonneg _), cost]
        have h := two_mul_le_add_sq (√(frobeniusSq first)) (√(frobeniusSq second))
        rw [Real.sq_sqrt (frobeniusSq_nonneg _), Real.sq_sqrt (frobeniusSq_nonneg _)] at h
        nlinarith [Real.sqrt_nonneg (most : ℝ)]

/-- **A clock pays `(|G| - 1) √|G|` in this measure too**, if it leads by `1` at some pair. -/
theorem clock_le_nuclearNorm {clock : G → ℂ}
    (value : ∀ pair q, scores pair q = clock (q - pair.1 - pair.2)) (nonempty : seen.Nonempty)
    (leads : MatrixLeads scores seen) :
    (Fintype.card G - 1) * √(Fintype.card G : ℝ) ≤ nuclearNorm scores := by
  have everywhere : MatrixLeads scores univ := fun other _ answer wrong => by
    obtain ⟨pair, member⟩ := nonempty
    have h := leads pair member (answer - (other.1 + other.2) + (pair.1 + pair.2)) fun same =>
      wrong (sub_eq_zero.mp (left_eq_add.mp (by rw [add_comm, same])))
    rw [value, value] at h ⊢
    rwa [show answer - (other.1 + other.2) + (pair.1 + pair.2) - pair.1 - pair.2 =
      answer - other.1 - other.2 by abel, show pair.1 + pair.2 - pair.1 - pair.2 =
      other.1 + other.2 - other.1 - other.2 by abel] at h
  refine le_of_root_mul_le (Nat.cast_nonneg _) (nuclearNorm_nonneg _) ?_
  have h := card_le_nuclearNorm everywhere (most := Fintype.card G) fun answer => by
    refine card_le_card_of_injOn Prod.fst (fun _ _ => mem_coe.mpr (mem_univ _))
      fun one hone two htwo same => Prod.ext same ?_
    have sums := (mem_filter.mp hone).2.trans (mem_filter.mp htwo).2.symm
    exact add_left_cancel (a := one.1) (by rw [sums, same])
  rwa [card_univ, Fintype.card_prod, Nat.cast_mul] at h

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

example := card_le_nuclearNorm (matrixLeads_freeTable (univ : Finset (ZMod 5 × ZMod 5)))
  (most := 25) fun _ => card_le_univ _

example := clock_le_nuclearNorm (scores := freeTable (univ : Finset (ZMod 5 × ZMod 5)))
  (clock := centered (Pi.single 0 1)) (fun pair q => by
    rw [freeTable, Matrix.of_apply, ite_eq_left (mem_univ pair), centered_single, centered_single,
      if_congr sub_sub_eq_zero rfl rfl]) univ_nonempty (matrixLeads_freeTable univ)

end Transformer.TwoBases.TablePrice
