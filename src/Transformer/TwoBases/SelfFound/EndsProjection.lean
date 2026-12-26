module

public import Transformer.TwoBases.SelfFound.JointLiving
public import Transformer.TwoBases.SelfFound.JointPartner

/-!
# The error of the network, wave by wave

Source: the question below which loss a run on `a / b + c` modulo 97 must end with Dirichlet
characters (`EndsMain`), for the training of all units at once in `TrainingJoint`.

* `bessel_le`: orthogonal functions of one size take from a function at most its square.
* `sum_pair_waves`: the waves of `a / b` are orthogonal functions of the question.
* `layerRead`, `pull`: what a unit of the second layer reads of `a` and `b`, and how much of an
  additive wave it has in `c` and in the answer. `sum_norm_pull_le`: a unit has only one share of
  its size to give to all waves together.
* `le_jointError`: the error of the network is at least the sum of the errors at the waves.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

/-- **Bessel's inequality** for functions on a finite set that are orthogonal and of one size. -/
lemma bessel_le {I X : Type*} [Fintype I] [DecidableEq I] [Fintype X] {family : I → X → ℂ}
    {square : ℝ} (square_pos : 0 < square)
    (orthogonal : ∀ i j, ∑ x, conj (family i x) * family j x = if i = j then (square : ℂ) else 0)
    (function : X → ℂ) :
    ∑ i, ‖∑ x, conj (family i x) * function x‖ ^ 2 ≤ square * ∑ x, ‖function x‖ ^ 2 := by
  have root_ne : ((√square : ℝ) : ℂ) ≠ 0 :=
    Complex.ofReal_ne_zero.mpr (Real.sqrt_pos.mpr square_pos).ne'
  have root_sq : ((√square : ℝ) : ℂ) * ((√square : ℝ) : ℂ) = square := by
    rw [← Complex.ofReal_mul, Real.mul_self_sqrt square_pos.le]
  let vector : I → EuclideanSpace ℂ X := fun i =>
    WithLp.toLp 2 fun x => ((√square : ℝ) : ℂ)⁻¹ * family i x
  have share (i : I) (other : X → ℂ) : inner ℂ (vector i) (WithLp.toLp 2 other) =
      ((√square : ℝ) : ℂ)⁻¹ * ∑ x, conj (family i x) * other x := by
    simp only [vector, PiLp.inner_apply, RCLike.inner_apply, map_mul, map_inv₀,
      Complex.conj_ofReal, mul_sum]
    exact sum_congr rfl fun x _ => by ring
  have orthonormal : Orthonormal ℂ vector := by
    rw [orthonormal_iff_ite]
    intro i j
    refine (share i _).trans ?_
    have pull : ∑ x, conj (family i x) * (((√square : ℝ) : ℂ)⁻¹ * family j x) =
        ((√square : ℝ) : ℂ)⁻¹ * ∑ x, conj (family i x) * family j x := by
      rw [mul_sum]
      exact sum_congr rfl fun x _ => by ring
    rw [pull, orthogonal]
    split_ifs
    · rw [← root_sq]
      field_simp
    · rw [mul_zero, mul_zero]
  have h := orthonormal.sum_inner_products_le (s := univ) (WithLp.toLp 2 function)
  simp only [share, norm_mul, mul_pow, ← mul_sum, norm_inv, Complex.norm_real,
    Real.norm_of_nonneg (Real.sqrt_nonneg _), inv_pow, Real.sq_sqrt square_pos.le,
    EuclideanSpace.norm_sq_eq] at h
  rwa [inv_mul_le_iff₀ square_pos] at h

/-- **The waves of the quotient are orthogonal** as functions of `a` and `b`. -/
lemma sum_pair_waves (first second : AddChar (ZMod 97) ℂ) :
    ∑ pair : Pair, conj (first (pair.1 / (pair.2 : ZMod 97))) *
      second (pair.1 / (pair.2 : ZMod 97)) = if first = second then 9312 else 0 := by
  have line (b : (ZMod 97)ˣ) : ∑ a : ZMod 97, conj (first (a / (b : ZMod 97))) *
      second (a / (b : ZMod 97)) = if first = second then 97 else 0 := by
    refine (Equiv.sum_comp (Equiv.divRight₀ (b : ZMod 97) b.ne_zero)
      fun x => conj (first x) * second x).trans ?_
    rw [sum_conj_mul_character, ZMod.card]
    norm_num
  rw [Fintype.sum_prod_type_right]
  simp only [line, sum_const, card_univ, card_nonzero, nsmul_eq_mul]
  split_ifs <;> norm_num

variable {k l : Type*} [Fintype k]

/-- What a unit of the second layer reads of `a` and `b`. -/
def layerRead (weights : AllWeights k l) (unit : l) (pair : Pair) : ℂ :=
  ∑ i, reads weights unit i *
    ∑ j, numerators weights j pair.1 * denominators weights j pair.2 * writes weights j i

/-- How much of an additive wave a unit has, in the summand and in the answer together. -/
noncomputable def pull (wave : AddChar (ZMod 97) ℂ) (summand out : ZMod 97 → ℂ) : ℂ :=
  (97 : ℂ)⁻¹ * ((∑ c, summand c * conj (wave c)) * ∑ q, out q * wave q)

/-- **A unit has one share to give to all waves together.** -/
lemma sum_norm_pull_le (summand out : ZMod 97 → ℂ) :
    ∑ wave : AddChar (ZMod 97) ℂ, ‖pull wave summand out‖ ≤ size summand * size out := by
  have summandSquares : ∑ wave : AddChar (ZMod 97) ℂ, ‖∑ c, summand c * conj (wave c)‖ ^ 2 =
      97 * size summand ^ 2 := by
    have h := sum_norm_sq_character_sum fun c => conj (summand c)
    rw [size_sq_conj, ZMod.card] at h
    push_cast at h
    rw [← h]
    refine sum_congr rfl fun wave _ => ?_
    rw [← RCLike.norm_conj, map_sum]
    simp only [map_mul, Complex.conj_conj]
  have outSquares : ∑ wave : AddChar (ZMod 97) ℂ, ‖∑ q, out q * wave q‖ ^ 2 =
      97 * size out ^ 2 := by
    have h := sum_norm_sq_character_sum out
    rw [ZMod.card] at h
    exact_mod_cast h
  simp only [pull, norm_mul, norm_inv, Complex.norm_ofNat, ← mul_sum]
  rw [inv_mul_le_iff₀ (by norm_num)]
  refine (Real.sum_mul_le_sqrt_mul_sqrt univ _ _).trans_eq ?_
  rw [summandSquares, outSquares, ← Real.sqrt_mul (by positivity)]
  rw [show 97 * size summand ^ 2 * (97 * size out ^ 2) = (97 * (size summand * size out)) ^ 2 by
    ring, Real.sqrt_sq (mul_nonneg (by norm_num) (mul_nonneg (zero_le_size _) (zero_le_size _)))]

variable [Fintype l]

/-- **The error, wave by wave**: at each wave of the quotient the units miss what they do not have
of it, and the error is at least the sum of the squares of what is missed. -/
lemma le_jointError (weights : AllWeights k l) :
    1 / 2 * ∑ wave : AddChar (ZMod 97) ℂ, ∑ pair : Pair,
      ‖∑ unit, layerRead weights unit pair * pull wave (summands weights unit) (outs weights unit) -
        wave (pair.1 / (pair.2 : ZMod 97))‖ ^ 2 ≤ jointError weights := by
  have orthogonal (first second : AddChar (ZMod 97) ℂ) : ∑ x : ZMod 97 × ZMod 97,
      conj (first x.1 * conj (first x.2)) * (second x.1 * conj (second x.2)) =
        if first = second then ((97 ^ 2 : ℝ) : ℂ) else 0 := by
    have split (x : ZMod 97 × ZMod 97) : conj (first x.1 * conj (first x.2)) *
        (second x.1 * conj (second x.2)) =
          conj (first x.1) * second x.1 * conj (conj (first x.2) * second x.2) := by
      simp only [map_mul, Complex.conj_conj]
      ring
    simp only [split]
    rw [Fintype.sum_prod_type, ← sum_mul_sum univ univ (fun c => conj (first c) * second c)
      fun q => conj (conj (first q) * second q), ← map_sum, sum_conj_mul_character, ZMod.card]
    split_ifs
    · rw [Complex.conj_natCast]
      norm_num
    · simp
  have each (pair : Pair) : ∑ wave : AddChar (ZMod 97) ℂ,
      ‖∑ unit, layerRead weights unit pair * pull wave (summands weights unit) (outs weights unit) -
        wave (pair.1 / (pair.2 : ZMod 97))‖ ^ 2 ≤ ∑ x : ZMod 97 × ZMod 97,
      ‖jointScores weights (pair, x.1) x.2 - if x.2 = answer (pair, x.1) then 1 else 0‖ ^ 2 := by
    have h := bessel_le (family := fun wave : AddChar (ZMod 97) ℂ => fun x : ZMod 97 × ZMod 97 =>
      wave x.1 * conj (wave x.2)) (square := 97 ^ 2) (by norm_num) orthogonal
      fun x => jointScores weights (pair, x.1) x.2 - if x.2 = answer (pair, x.1) then 1 else 0
    have value (wave : AddChar (ZMod 97) ℂ) : ∑ x : ZMod 97 × ZMod 97,
        conj (wave x.1 * conj (wave x.2)) * (jointScores weights (pair, x.1) x.2 -
          if x.2 = answer (pair, x.1) then 1 else 0) =
        97 * (∑ unit, layerRead weights unit pair *
          pull wave (summands weights unit) (outs weights unit) -
            wave (pair.1 / (pair.2 : ZMod 97))) := by
      have scores : ∑ x : ZMod 97 × ZMod 97, conj (wave x.1 * conj (wave x.2)) *
          jointScores weights (pair, x.1) x.2 = 97 * ∑ unit, layerRead weights unit pair *
            pull wave (summands weights unit) (outs weights unit) := by
        have term (x : ZMod 97 × ZMod 97) : conj (wave x.1 * conj (wave x.2)) *
            jointScores weights (pair, x.1) x.2 = ∑ unit, layerRead weights unit pair *
              ((summands weights unit x.1 * conj (wave x.1)) * (outs weights unit x.2 *
                wave x.2)) := by
          rw [jointScores, twoLayerScores, mul_sum]
          refine sum_congr rfl fun unit _ => ?_
          simp only [layerRead, reads, numerators, denominators, writes, summands, outs, map_mul,
            Complex.conj_conj]
          ring
        simp only [term]
        rw [sum_comm, mul_sum]
        refine sum_congr rfl fun unit _ => ?_
        rw [← mul_sum, Fintype.sum_prod_type, ← sum_mul_sum univ univ
          (fun c => summands weights unit c * conj (wave c))
            fun q => outs weights unit q * wave q, pull]
        ring
      have labels : ∑ x : ZMod 97 × ZMod 97, conj (wave x.1 * conj (wave x.2)) *
          (if x.2 = answer (pair, x.1) then 1 else 0) =
            97 * wave (pair.1 / (pair.2 : ZMod 97)) := by
        rw [Fintype.sum_prod_type]
        have term (c : ZMod 97) : ∑ q, conj (wave c * conj (wave q)) *
            (if q = answer (pair, c) then 1 else 0) = wave (pair.1 / (pair.2 : ZMod 97)) := by
          rw [Fintype.sum_eq_single (answer (pair, c))
            fun q differs => by rw [ite_eq_right differs, mul_zero], ite_eq_left rfl]
          simp only [mul_one, map_mul, Complex.conj_conj, answer, AddChar.map_add_eq_mul]
          have unimodular : conj (wave c) * wave c = 1 := by
            rw [Complex.conj_mul', AddChar.norm_apply]; norm_num
          linear_combination wave (pair.1 / (pair.2 : ZMod 97)) * unimodular
        simp only [term, sum_const, card_univ, ZMod.card, nsmul_eq_mul]
        norm_num
      simp only [mul_sub, sum_sub_distrib, scores, labels]
    simp only [value, norm_mul, mul_pow, Complex.norm_ofNat, ← mul_sum] at h
    exact le_of_mul_le_mul_left h (by norm_num)
  rw [jointError]
  refine mul_le_mul_of_nonneg_left ?_ (by norm_num)
  rw [sum_comm, Fintype.sum_prod_type (f := fun question : Question => _)]
  refine sum_le_sum fun pair _ => (each pair).trans_eq ?_
  rw [Fintype.sum_prod_type]

/-- The network without weights misses every wave whole. -/
example := le_jointError (0 : AllWeights (Fin 97) (Fin 97))

end Transformer.TwoBases.SelfFound
