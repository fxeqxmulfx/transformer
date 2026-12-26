module

public import Mathlib.Analysis.Normed.Ring.Units
public import Mathlib.Analysis.Matrix.Normed
public import Transformer.TwoBases.HiddenPairs.DecayVolume

/-!
# The volume of a table near the identity

Source: the argument for the ordinary weight decay on the layers of
`experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, for product units, carried from the
least layer to layers near it. `DecayLeast` knows the table of what the units read and write exactly. For a
layer with errors on the seen pairs the table is only near a multiple of the identity.

`exp_le_volume`: **if the squares of the entries of `change` add up to at most `1/25`, the volume of
`1 + change` is at least `exp (2 Re (trace change) - 5 ‖change‖²)`.** So the volume sees the trace to the
first order and everything else to the second.

The proof bounds the volume of the inverse from above by `SelfFound.volume_le`.

`trace_le_weightDecay` puts this against the bound of `DecayVolume`: when the units read and write `|G|` times
the identity plus `change`, the trace of `change` is paid for by weight decay above `3 |G| ^ (4/3)`, that of the
clock, up to the squares of `change`.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Matrix
open Transformer.Grokking.FlatSpectrum
open Transformer.TwoBases.SelfFound
open scoped Matrix.Norms.Frobenius

variable {G : Type*} [Fintype G]

/-- The square of the Frobenius norm of Mathlib. -/
lemma frobeniusSq_eq_norm_sq {m n : Type*} [Fintype m] [Fintype n] (table : Matrix m n ℂ) :
    frobeniusSq table = ‖table‖ ^ 2 := by
  have nonneg : 0 ≤ frobeniusSq table := frobeniusSq_nonneg table
  rw [frobenius_norm_def, ← Real.rpow_natCast, ← Real.rpow_mul (by simpa [frobeniusSq] using nonneg)]
  norm_num [frobeniusSq]

/-- The squared norm of a difference. -/
lemma frobeniusSq_sub (first second : Matrix G G ℂ) : frobeniusSq (first - second) =
    frobeniusSq first - 2 * (firstᴴ * second).trace.re + frobeniusSq second := by
  have expand := congrArg Complex.re (trace_conjTranspose_mul_self (first - second))
  have cross : (secondᴴ * first).trace.re = (firstᴴ * second).trace.re := by
    rw [← Complex.conj_re, ← Complex.star_def, ← trace_conjTranspose, conjTranspose_mul,
      conjTranspose_conjTranspose]
  rw [conjTranspose_sub, Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_sub, trace_sub, trace_sub,
    trace_sub, trace_conjTranspose_mul_self, trace_conjTranspose_mul_self, Complex.sub_re,
    Complex.sub_re, Complex.sub_re, cross, Complex.ofReal_re, Complex.ofReal_re,
    Complex.ofReal_re] at expand
  linarith

variable [DecidableEq G]

/-- A table is no larger in volume than its squared norm allows, as an exponential. -/
lemma volume_le_exp [Nonempty G] (table : Matrix G G ℂ) :
    volume table ≤ Real.exp (frobeniusSq table - Fintype.card G) := by
  have card_pos : (0 : ℝ) < Fintype.card G := Nat.cast_pos.mpr Fintype.card_pos
  have mean_nonneg : 0 ≤ frobeniusSq table / Fintype.card G :=
    div_nonneg (frobeniusSq_nonneg table) card_pos.le
  refine (volume_le table).1.trans ?_
  have mean_le : frobeniusSq table / Fintype.card G ≤
      Real.exp ((frobeniusSq table - Fintype.card G) / Fintype.card G) := by
    refine le_trans (le_of_eq ?_) (Real.add_one_le_exp _)
    field_simp
    ring
  refine (pow_le_pow_left₀ mean_nonneg mean_le _).trans_eq ?_
  rw [← Real.exp_natCast_mul, mul_div_cancel₀ _ card_pos.ne']

/-- **The volume of a table near the identity**, from below: to the first order it is given by the
trace. -/
theorem exp_le_volume [Nonempty G] {change : Matrix G G ℂ} (near : frobeniusSq change ≤ 1 / 25) :
    Real.exp (2 * change.trace.re - 5 * frobeniusSq change) ≤ volume (1 + change) := by
  have square := frobeniusSq_eq_norm_sq change
  have small : ‖change‖ ≤ 1 / 5 := by
    refine le_of_sq_le_sq ?_ (by norm_num)
    rw [← square]
    linarith
  obtain ⟨unit, unit_eq⟩ := isUnit_one_sub_of_norm_lt_one (x := -change) (by
    rw [norm_neg]
    linarith)
  rw [sub_neg_eq_add] at unit_eq
  set inverse : Matrix G G ℂ := unit.inv
  have product : (1 + change) * inverse = 1 := by rw [← unit_eq]; exact unit.val_inv
  set rest := change * inverse with rest_eq
  have inverse_eq : inverse = 1 - rest := by
    rw [Matrix.add_mul, Matrix.one_mul] at product
    exact eq_sub_of_add_eq product
  have again : rest = change - change * rest := by
    nth_rw 1 [rest_eq]
    rw [inverse_eq, Matrix.mul_sub, Matrix.mul_one]
  have rest_small : ‖rest‖ ≤ 5 / 4 * ‖change‖ := by
    have bound := norm_sub_le change (change * rest)
    rw [← again] at bound
    have inner := frobenius_norm_mul change rest
    have scaled := mul_le_mul_of_nonneg_right small (norm_nonneg rest)
    linarith
  have rest_square : frobeniusSq rest ≤ 25 / 16 * frobeniusSq change := by
    rw [frobeniusSq_eq_norm_sq, square]
    have := pow_le_pow_left₀ (norm_nonneg rest) rest_small 2
    linarith
  have trace_rest : change.trace.re - rest.trace.re = (change * rest).trace.re := by
    have := congrArg (fun table => (Matrix.trace table).re) again
    simp only [trace_sub, Complex.sub_re] at this
    linarith
  have cross : 2 * (change * rest).trace.re ≤ frobeniusSq change + frobeniusSq rest := by
    have nonneg := frobeniusSq_nonneg (changeᴴ - rest)
    rw [frobeniusSq_sub, conjTranspose_conjTranspose, frobeniusSq_conjTranspose] at nonneg
    linarith
  have inverse_square : frobeniusSq inverse = Fintype.card G - 2 * rest.trace.re + frobeniusSq rest := by
    rw [inverse_eq, frobeniusSq_sub, frobeniusSq_one, conjTranspose_one, Matrix.one_mul]
  have volumes : volume (1 + change) * volume inverse = 1 := by
    rw [volume_eq_norm_det, volume_eq_norm_det, ← mul_pow, ← norm_mul, ← det_mul, product, det_one,
      norm_one, one_pow]
  have bound := volume_le_exp inverse
  have positive := Real.exp_pos (2 * change.trace.re - 5 * frobeniusSq change)
  have together : Real.exp (2 * change.trace.re - 5 * frobeniusSq change) * volume inverse ≤ 1 := by
    refine (mul_le_mul_of_nonneg_left bound positive.le).trans ?_
    rw [← Real.exp_add, Real.exp_le_one_iff, inverse_square]
    linarith [frobeniusSq_nonneg change]
  have inverse_pos : 0 < volume inverse := by
    refine (volume_nonneg inverse).lt_of_ne fun none => ?_
    rw [← none, mul_zero] at volumes
    exact zero_ne_one volumes
  exact le_of_mul_le_mul_right (together.trans_eq volumes.symm) inverse_pos

variable {k : Type*} [Fintype k] {left right out reads : k → G → ℂ}

/-- **What the trace of the readings costs in weight decay.** -/
theorem trace_le_weightDecay [Nonempty G] (bounded : ∀ j, size (reads j) ≤
      √(Fintype.card G) * (size (left j) * size (right j))) {change : Matrix G G ℂ}
    (table : readTable reads out = ((Fintype.card G : ℝ) : ℂ) • 1 + change)
    (near : frobeniusSq change / Fintype.card G ^ 2 ≤ 1 / 25) :
    2 * (change.trace.re / Fintype.card G) - 5 * (frobeniusSq change / Fintype.card G ^ 2) ≤
      weightDecay left right out / (Fintype.card G : ℝ) ^ (1 / 3 : ℝ) - 3 * Fintype.card G := by
  have card_pos : (0 : ℝ) < Fintype.card G := Nat.cast_pos.mpr Fintype.card_pos
  have root_pos := Real.rpow_pos_of_pos card_pos (1 / 3 : ℝ)
  have cube := rpow_third_cube card_pos.le
  set root := (Fintype.card G : ℝ) ^ (1 / 3 : ℝ)
  have decay_nonneg : 0 ≤ weightDecay left right out :=
    Finset.sum_nonneg fun j _ => by positivity
  set scaled : Matrix G G ℂ := (((Fintype.card G : ℝ)⁻¹ : ℝ) : ℂ) • change with scaled_eq
  have scaled_square : frobeniusSq scaled = frobeniusSq change / Fintype.card G ^ 2 := by
    simp only [frobeniusSq, scaled_eq, Matrix.smul_apply, smul_eq_mul, norm_mul, Complex.norm_real,
      Real.norm_eq_abs, mul_pow, sq_abs, ← Finset.mul_sum]
    field_simp
  have scaled_trace : scaled.trace.re = change.trace.re / Fintype.card G := by
    rw [scaled_eq, trace_smul, smul_eq_mul, Complex.re_ofReal_mul]
    field_simp
  have factored : readTable reads out = ((Fintype.card G : ℝ) : ℂ) • (1 + scaled) := by
    rw [table, smul_add, scaled_eq, smul_smul, ← Complex.ofReal_mul, mul_inv_cancel₀ card_pos.ne',
      Complex.ofReal_one, one_smul]
  have low := exp_le_volume (change := scaled) (by rwa [scaled_square])
  have high := volume_readTable_le (out := out) bounded
  rw [factored, volume_smul] at high
  have ratio : Fintype.card G * (weightDecay left right out / (3 * Fintype.card G)) ^ 3 =
      (Fintype.card G : ℝ) ^ 2 * (weightDecay left right out / (3 * Fintype.card G * root)) ^ 3 := by
    rw [← div_div _ _ root, div_pow (_ / _) root, cube]
    field_simp
  have ratio_le : weightDecay left right out / (3 * Fintype.card G * root) ≤
      Real.exp (weightDecay left right out / (3 * Fintype.card G * root) - 1) := by
    linarith [Real.add_one_le_exp (weightDecay left right out / (3 * Fintype.card G * root) - 1)]
  rw [ratio, mul_pow] at high
  have together := low.trans ((le_of_mul_le_mul_left high (by positivity)).trans
    (pow_le_pow_left₀ (by positivity) (pow_le_pow_left₀ (by positivity) ratio_le 3) _))
  rw [← pow_mul, ← Real.exp_natCast_mul, Real.exp_le_exp, scaled_trace, scaled_square] at together
  refine together.trans_eq ?_
  push_cast
  field_simp

/-- The witness: two columns, stretched by a tenth. -/
example : Real.exp (2 * ((1 / 10 : ℂ) • (1 : Matrix (Fin 2) (Fin 2) ℂ)).trace.re -
    5 * frobeniusSq ((1 / 10 : ℂ) • (1 : Matrix (Fin 2) (Fin 2) ℂ))) ≤
      volume (1 + (1 / 10 : ℂ) • (1 : Matrix (Fin 2) (Fin 2) ℂ)) :=
  exp_le_volume (by norm_num [frobeniusSq, Matrix.one_apply, Fin.sum_univ_two])

end Transformer.TwoBases.HiddenPairs
