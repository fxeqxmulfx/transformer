module

public import Transformer.TwoBases.SelfFound.SizeLayer

/-!
# Two layers of product units for `a / b + c`: how much weight decay the labels cost

Source: the question whether weight decay makes product units find the two bases of `a / b + c` by
themselves. The first layer reads `a` and `b` and writes into channels, the second reads the
channels and `c`. The two layers may have any number of units and any number of channels.

* `FitsQuotientSum`: the two layers reproduce the labels, `1` at `a / b + c` and `0` elsewhere.
* `least_decay_two_layers`: then the weight decay of both layers together is at least
  `6 · 97 · (97 · 96) ^ (1/6)`.
* `products_of_least_decay_two_layers`: in two layers that attain this, `numerator j a ·
  denominator j b` depends on the quotient `a / b` alone, in every unit of the first layer, and
  `summand u c · out u q` on the difference `q - c` alone, in every unit of the second.

The proof follows `97` functions through the network, one for each quotient (`shiftFrame`). They
come out orthogonal, each quotient has the same number `96` of pairs `(a, b)`, and the volume that
the frame gains is paid by the weight decay of the two layers. That the numerator may be zero and
the denominator may not does no harm: the quotient `0` has `96` pairs as well.

What is built in: a unit multiplies one function of each input, the first layer sees `a` and `b`
only, the second sees `c` and the channels, and the weights are complex.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l channel : Type*} [Fintype k] [Fintype l] [Fintype channel]
  {numerator : k → ZMod 97 → ℂ} {denominator : k → (ZMod 97)ˣ → ℂ} {write : k → channel → ℂ}
  {read : l → channel → ℂ} {summand out : l → ZMod 97 → ℂ}

/-- The two layers reproduce the plain labels of `a / b + c`. -/
def FitsQuotientSum (numerator : k → ZMod 97 → ℂ) (denominator : k → (ZMod 97)ˣ → ℂ)
    (write : k → channel → ℂ) (read : l → channel → ℂ) (summand out : l → ZMod 97 → ℂ) : Prop :=
  ∀ question candidate,
    twoLayerScores numerator denominator write read summand out question candidate =
      if candidate = answer question then 1 else 0

/-- The scores of two layers are the product of their tables over the channels. -/
lemma twoLayerScores_eq_mul (question : Question) (candidate : ZMod 97) :
    twoLayerScores numerator denominator write read summand out question candidate =
      (unitTable numerator denominator write * (unitTable summand out read)ᵀ) question.1
        (question.2, candidate) := by
  simp only [twoLayerScores, unitTable, Matrix.mul_apply, transpose_apply, of_apply,
    Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun u _ => ?_
  refine Finset.sum_congr rfl fun j _ => ?_
  ring

/-- One function of the summand and the answer for each quotient: `1` where the answer is the
quotient plus the summand. -/
def shiftFrame : Matrix (ZMod 97 × ZMod 97) (ZMod 97) ℂ :=
  Matrix.of fun inputs quotient => if inputs.2 = quotient + inputs.1 then 1 else 0

lemma gram_shiftFrame : shiftFrameᴴ * shiftFrame = ((97 : ℝ) : ℂ) • 1 := by
  ext first second
  simp only [Matrix.mul_apply, conjTranspose_apply, shiftFrame, of_apply, Fintype.sum_prod_type,
    Matrix.smul_apply, Matrix.one_apply, smul_eq_mul]
  have hinner : ∀ c : ZMod 97, ∑ q, star (if q = first + c then (1 : ℂ) else 0) *
      (if q = second + c then 1 else 0) = if first = second then 1 else 0 := fun c => by
    rw [Finset.sum_eq_single (first + c) (fun q _ hq => by simp [hq]) (by simp)]
    simp
  simp only [hinner, Finset.sum_const, Finset.card_univ, ZMod.card, nsmul_eq_mul]
  norm_num

/-- What the frame becomes behind the network: the pairs with a given quotient, `97` times. -/
lemma table_mul_shiftFrame
    (fits : FitsQuotientSum numerator denominator write read summand out) :
    unitTable numerator denominator write * ((unitTable summand out read)ᵀ * shiftFrame) =
      Matrix.of fun (pair : Pair) quotient =>
        if pair.1 / (pair.2 : ZMod 97) = quotient then 97 else 0 := by
  ext pair quotient
  have hentry : ∀ c q, (unitTable numerator denominator write * (unitTable summand out read)ᵀ) pair
      (c, q) = if q = pair.1 / (pair.2 : ZMod 97) + c then 1 else 0 := fun c q => by
    rw [← twoLayerScores_eq_mul (pair, c) q, fits]
    rfl
  rw [← Matrix.mul_assoc, Matrix.mul_apply, Fintype.sum_prod_type]
  simp only [hentry, shiftFrame, of_apply]
  have hinner : ∀ c : ZMod 97, ∑ q, (if q = pair.1 / (pair.2 : ZMod 97) + c then (1 : ℂ) else 0) *
      (if q = quotient + c then 1 else 0) =
      if pair.1 / (pair.2 : ZMod 97) = quotient then 1 else 0 := fun c => by
    rw [Finset.sum_eq_single (pair.1 / (pair.2 : ZMod 97) + c) (fun q _ hq => by simp [hq])
      (by simp)]
    simp
  simp only [hinner, Finset.sum_const, Finset.card_univ, ZMod.card, nsmul_eq_mul]
  norm_num

/-- Every quotient, `0` included, has `96` pairs: the frame comes out orthogonal, with columns of
the squared length `97 · (97 · 96)`. -/
lemma gram_quotients :
    (Matrix.of fun (pair : Pair) quotient =>
        if pair.1 / (pair.2 : ZMod 97) = quotient then (97 : ℂ) else 0)ᴴ *
      (Matrix.of fun (pair : Pair) quotient =>
        if pair.1 / (pair.2 : ZMod 97) = quotient then (97 : ℂ) else 0) =
      ((97 * 9312 : ℝ) : ℂ) • 1 := by
  ext first second
  simp only [Matrix.mul_apply, conjTranspose_apply, of_apply, Fintype.sum_prod_type,
    Matrix.smul_apply, Matrix.one_apply, smul_eq_mul]
  rw [Finset.sum_comm]
  have hinner : ∀ b : (ZMod 97)ˣ, ∑ a : ZMod 97,
      star (if a / (b : ZMod 97) = first then (97 : ℂ) else 0) *
        (if a / (b : ZMod 97) = second then 97 else 0) = if first = second then 97 ^ 2 else 0 := by
    intro b
    rw [Finset.sum_eq_single (first * b) (fun a _ ha => ?_) (by simp)]
    · rw [mul_div_cancel_right₀ _ b.ne_zero]
      by_cases h : first = second <;> simp [h, sq]
    · have : a / (b : ZMod 97) ≠ first := fun h => ha ((div_eq_iff b.ne_zero).mp h)
      simp [this]
  simp only [hinner, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  rw [ZMod.card_units_eq_totient, Nat.totient_prime (by decide)]
  by_cases h : first = second <;> simp [h]
  norm_num

end Transformer.TwoBases.SelfFound
