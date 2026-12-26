module

public import Transformer.TwoBases.SelfFound.EndsDeterminant
public import Transformer.TwoBases.SelfFound.EndsProjection
public import Transformer.TwoBases.SelfFound.SizeLayer
public import Transformer.TwoBases.SelfFound.SizeTwoDecay

/-!
# What a first layer costs that serves several waves

Source: the question below which loss a run on `a / b + c` modulo 97 must end with Dirichlet
characters (`EndsMain`).

* `waveAt`: the wave `x ↦ ψ (r x)`, for a nonzero residue `r` and the first wave `ψ`.
* `waveTable`: what a function of `a` and `b` has of a wave of `a / b`, denominator by denominator:
  the identity for the wave itself (`frobeniusSq_waveTable_le`).
* `volume_waveTable_le`: units of the first layer from which several readers take tables near
  several waves have a weight decay that the volume of the mean table bounds from below. The bound
  does not see how many units there are, nor what they hold.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

/-- The additive wave `x ↦ ψ (r x)` for the first wave `ψ`. -/
noncomputable def waveAt (ratio : (ZMod 97)ˣ) : AddChar (ZMod 97) ℂ :=
  ZMod.stdAddChar.mulShift ratio

lemma waveAt_apply (ratio : (ZMod 97)ˣ) (x : ZMod 97) :
    waveAt ratio x = ZMod.stdAddChar ((ratio : ZMod 97) * x) := AddChar.mulShift_apply

lemma waveAt_ne (ratio : (ZMod 97)ˣ) : waveAt ratio ≠ 1 :=
  ZMod.isPrimitive_stdAddChar 97 ratio.ne_zero

lemma waveAt_injective : Function.Injective waveAt := fun _ _ same =>
  Units.ext (AddChar.to_mulShift_inj_of_isPrimitive (ZMod.isPrimitive_stdAddChar 97) same)

/-- What a function of `a` and `b` has of a wave of the quotient, at each two denominators. -/
noncomputable def waveTable (ratio : (ZMod 97)ˣ) (function : Pair → ℂ) :
    Matrix (ZMod 97)ˣ (ZMod 97)ˣ ℂ :=
  Matrix.of fun b b' => (97 : ℂ)⁻¹ *
    ∑ a : ZMod 97, conj (waveAt ratio (a / (b : ZMod 97))) * function (a, b')

/-- **A function near a wave has a table near the identity.** -/
lemma frobeniusSq_waveTable_le (ratio : (ZMod 97)ˣ) (function : Pair → ℂ) :
    97 * frobeniusSq (1 - waveTable ratio function) ≤
      ∑ pair : Pair, ‖function pair - waveAt ratio (pair.1 / (pair.2 : ZMod 97))‖ ^ 2 := by
  have column (b' : (ZMod 97)ˣ) :
      97 * ∑ b, ‖(1 - waveTable ratio function) b b'‖ ^ 2 ≤
        ∑ a : ZMod 97, ‖function (a, b') - waveAt ratio (a / (b' : ZMod 97))‖ ^ 2 := by
    have h := bessel_le (family := fun (b : (ZMod 97)ˣ) (a : ZMod 97) =>
      waveAt ratio (a / (b : ZMod 97))) (square := 97) (by norm_num)
      (fun b b'' => by
        rw [sum_wave_quotients (waveAt_ne ratio)]
        split_ifs <;> norm_num)
      fun a => function (a, b') - waveAt ratio (a / (b' : ZMod 97))
    have entry (b : (ZMod 97)ˣ) : ∑ a : ZMod 97, conj (waveAt ratio (a / (b : ZMod 97))) *
        (function (a, b') - waveAt ratio (a / (b' : ZMod 97))) =
          -(97 * (1 - waveTable ratio function) b b') := by
      simp only [mul_sub, sum_sub_distrib, sum_wave_quotients (waveAt_ne ratio),
        Matrix.sub_apply, Matrix.one_apply, waveTable, Matrix.of_apply]
      split_ifs <;> ring
    simp only [entry, norm_neg, norm_mul, mul_pow, ← mul_sum, Complex.norm_ofNat] at h
    linarith
  have swap : frobeniusSq (1 - waveTable ratio function) =
      ∑ b', ∑ b, ‖(1 - waveTable ratio function) b b'‖ ^ 2 := sum_comm
  rw [swap, mul_sum, Fintype.sum_prod_type_right]
  exact sum_le_sum fun b' _ => column b'

variable {k : Type*} [Fintype k] {waves : Finset (ZMod 97)ˣ}

/-- The square of a mixture of waves of the quotient. -/
lemma sum_pair_mixture (amount : waves → ℂ) :
    ∑ pair : Pair, ‖∑ r, amount r * conj (waveAt r (pair.1 / (pair.2 : ZMod 97)))‖ ^ 2 =
      9312 * ∑ r, ‖amount r‖ ^ 2 := by
  refine Complex.ofReal_injective ?_
  push_cast
  simp only [← Complex.mul_conj', map_sum, map_mul, Complex.conj_conj, sum_mul_sum]
  rw [sum_comm, mul_sum]
  refine sum_congr rfl fun r _ => ?_
  rw [sum_comm]
  have term (other : waves) : ∑ pair : Pair, amount r *
      conj (waveAt r (pair.1 / (pair.2 : ZMod 97))) * (conj (amount other) *
        waveAt other (pair.1 / (pair.2 : ZMod 97))) =
      if r = other then 9312 * (amount r * conj (amount other)) else 0 := by
    calc _ = amount r * conj (amount other) * ∑ pair : Pair,
          conj (waveAt r (pair.1 / (pair.2 : ZMod 97))) *
            waveAt other (pair.1 / (pair.2 : ZMod 97)) := by
          rw [mul_sum]
          exact sum_congr rfl fun pair _ => by ring
      _ = _ := by
          rw [sum_pair_waves]
          simp only [waveAt_injective.eq_iff, Subtype.coe_inj]
          split_ifs <;> ring
  simp only [term, sum_ite_eq, mem_univ, ite_true]

/-- What a reader with the weights `read` takes from the first layer. -/
def readBy (numerator : k → ZMod 97 → ℂ) (denominator : k → (ZMod 97)ˣ → ℂ)
    (write : k → ZMod 97 → ℂ) (read : ZMod 97 → ℂ) (pair : Pair) : ℂ :=
  ∑ i, read i * ∑ j, numerator j pair.1 * denominator j pair.2 * write j i

/-- **What several waves cost the first layer.** For any nonnegative `weight` of the waves. -/
theorem volume_waveTable_le (numerator : k → ZMod 97 → ℂ) (denominator : k → (ZMod 97)ˣ → ℂ)
    (write : k → ZMod 97 → ℂ) (read : waves → ZMod 97 → ℂ) (height : waves → ℂ)
    (weight : waves → ℝ) :
    97 ^ (2 * 96) * volume (∑ r, ((weight r : ℝ) : ℂ) • waveTable r
        fun pair => height r * readBy numerator denominator write (read r) pair) ≤
      (97 * (∑ r, weight r ^ 2 * (‖height r‖ ^ 2 * size (read r) ^ 2)) *
        (weightDecay numerator write denominator / 288) ^ 3) ^ 96 := by
  classical
  set total := ∑ r, ((weight r : ℝ) : ℂ) • waveTable r
    fun pair => height r * readBy numerator denominator write (read r) pair with htotal
  by_cases singular : total.det = 0
  · rw [volume_square, singular, norm_zero]
    simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_zero]
    have := weightDecay_nonneg numerator write denominator
    positivity
  let frame : Matrix (ZMod 97 × ZMod 97) (ZMod 97)ˣ ℂ := Matrix.of fun inputs b =>
    ∑ r : waves, ((weight r : ℝ) : ℂ) * height r * read r inputs.2 *
      conj (waveAt r (inputs.1 / (b : ZMod 97)))
  have product : (unitTable numerator write denominator)ᵀ * frame = (97 : ℂ) • totalᵀ := by
    ext b' b
    simp only [Matrix.mul_apply, transpose_apply, frame, of_apply, unitTable, Matrix.smul_apply,
      htotal, Matrix.sum_apply, waveTable, readBy, smul_eq_mul, mul_sum, sum_mul]
    rw [sum_comm]
    refine sum_congr rfl fun r _ => ?_
    rw [Fintype.sum_prod_type]
    refine sum_congr rfl fun a _ => ?_
    refine sum_congr rfl fun i _ => ?_
    refine sum_congr rfl fun j _ => ?_
    field_simp
  have independent :
      Function.Injective ((unitTable numerator write denominator)ᵀ * frame).mulVec := by
    rw [product]
    refine Matrix.mulVec_injective_iff_isUnit.mpr ((Matrix.isUnit_iff_isUnit_det _).mpr ?_)
    rw [det_smul, det_transpose]
    exact (mul_ne_zero (pow_ne_zero _ (by norm_num)) singular).isUnit
  have bound := (volume_transpose_unitTable_le (left := numerator) (right := write)
    (out := denominator) independent).1
  have card : Fintype.card (ZMod 97)ˣ = 96 := card_nonzero
  have squares : frobeniusSq frame =
      9312 * ∑ r : waves, weight r ^ 2 * (‖height r‖ ^ 2 * size (read r) ^ 2) := by
    calc frobeniusSq frame = ∑ i, ∑ pair : Pair, ‖∑ r : waves, ((weight r : ℝ) : ℂ) * height r *
          read r i * conj (waveAt r (pair.1 / (pair.2 : ZMod 97)))‖ ^ 2 := by
          simp only [Fintype.sum_prod_type]
          exact (Fintype.sum_prod_type_right
            fun inputs : ZMod 97 × ZMod 97 => ∑ b, ‖frame inputs b‖ ^ 2)
      _ = ∑ i, 9312 * ∑ r : waves, ‖((weight r : ℝ) : ℂ) * height r * read r i‖ ^ 2 :=
          sum_congr rfl fun i _ => sum_pair_mixture _
      _ = _ := by
          rw [← mul_sum, sum_comm]
          refine congrArg _ (sum_congr rfl fun r _ => ?_)
          simp only [norm_mul, mul_pow, Complex.norm_real, Real.norm_eq_abs, sq_abs, ← mul_sum,
            size_sq_eq_sum, mul_assoc]
  have room := (volume_le frame).1
  rw [squares, card] at room
  rw [product, card, volume_square, det_smul, det_transpose, norm_mul, norm_pow, mul_pow,
    Complex.norm_ofNat, ← volume_square, card, ← pow_mul, mul_comm 96 2] at bound
  refine bound.trans ((mul_le_mul_of_nonneg_right room (by
    have := weightDecay_nonneg numerator write denominator
    positivity)).trans_eq ?_)
  rw [← mul_pow]
  push_cast
  ring

end Transformer.TwoBases.SelfFound
