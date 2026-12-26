module

public import Transformer.TwoBases.SelfFound.JointProducts
public import Transformer.TwoBases.SelfFound.JointWell
public import Transformer.TwoBases.SelfFound.JointTableLoss

/-!
# What one unit reads from many: size and amounts of the waves

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

The function of `a` and `b` that the chosen unit of the second layer reads is a sum of products, one
for each chosen unit of the first. Here its squared size and its amounts of the additive waves of
`a / b` are written with inner products of the numerators and of the partners of the denominators
(`partner`), in the form that `sum_product_le` of `JointProducts` takes.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

local notation "⟪" x ", " y "⟫" => inner ℂ x y

variable {k l : Type*} {living : Finset (ZMod 97)ˣ} (place : living ↪ k)
  (unit : l)

/-- The numerators of a chosen unit as a vector. -/
noncomputable def numeratorVector (weights : AllWeights k l) (b : living) :
    EuclideanSpace ℂ (ZMod 97) :=
  WithLp.toLp 2 (numerators weights (place b))

/-- The best numerators for the denominators of a chosen unit. -/
noncomputable def partnerVector (wave : AddChar (ZMod 97) ℂ) (weights : AllWeights k l)
    (b : living) : EuclideanSpace ℂ (ZMod 97) :=
  partner wave (denominators weights (place b))

lemma norm_numeratorVector (weights : AllWeights k l) (b : living) :
    ‖numeratorVector place weights b‖ = size (numerators weights (place b)) := by
  rw [EuclideanSpace.norm_eq]; rfl

lemma norm_partnerVector {wave : AddChar (ZMod 97) ℂ} (wave_ne : wave ≠ 1)
    (weights : AllWeights k l) (b : living) :
    ‖partnerVector place wave weights b‖ = size (denominators weights (place b)) :=
  norm_partner wave_ne _

lemma continuous_numeratorVector (b : living) :
    Continuous fun weights : AllWeights k l => numeratorVector place weights b := by
  unfold numeratorVector numerators
  fun_prop

lemma continuous_partnerVector (wave : AddChar (ZMod 97) ℂ) (b : living) :
    Continuous fun weights : AllWeights k l => partnerVector place wave weights b := by
  unfold partnerVector partner denominators
  fun_prop

lemma continuous_bond (b : living) :
    Continuous fun weights : AllWeights k l => bond place unit weights b := by
  unfold bond reads writes
  fun_prop

/-- The squared size of what the chosen unit reads. -/
lemma sum_norm_sq_livingRead {wave : AddChar (ZMod 97) ℂ} (wave_ne : wave ≠ 1)
    (weights : AllWeights k l) :
    ∑ pair : Pair, ‖livingRead place unit weights pair‖ ^ 2 =
      (∑ i, ∑ j, conj (bond place unit weights i) * bond place unit weights j *
        (⟪numeratorVector place weights i, numeratorVector place weights j⟫ *
          conj ⟪partnerVector place wave weights i, partnerVector place wave weights j⟫)).re := by
  have complex : ((∑ pair : Pair, ‖livingRead place unit weights pair‖ ^ 2 : ℝ) : ℂ) =
      ∑ i, ∑ j, conj (bond place unit weights i) * bond place unit weights j *
        (⟪numeratorVector place weights i, numeratorVector place weights j⟫ *
          conj ⟪partnerVector place wave weights i, partnerVector place wave weights j⟫) := by
    push_cast
    simp only [← Complex.conj_mul', livingRead, map_sum, map_mul, sum_mul_sum]
    rw [sum_comm]
    refine sum_congr rfl fun i _ => ?_
    rw [sum_comm]
    refine sum_congr rfl fun j _ => ?_
    simp only [partnerVector, inner_partner wave_ne, numeratorVector, PiLp.inner_apply,
      RCLike.inner_apply, map_sum, map_mul, Complex.conj_conj, sum_mul_sum]
    rw [Fintype.sum_prod_type, mul_sum]
    refine sum_congr rfl fun a _ => ?_
    rw [mul_sum]
    exact sum_congr rfl fun b _ => by ring
  rw [← complex, Complex.ofReal_re]

/-- The amount of a wave of the quotient in what the chosen unit reads. -/
lemma sum_livingRead_conj (wave : AddChar (ZMod 97) ℂ) (weights : AllWeights k l) :
    ∑ pair : Pair, livingRead place unit weights pair *
        conj (wave (pair.1 / (pair.2 : ZMod 97))) =
      ((√97 : ℝ) : ℂ) * ∑ b, bond place unit weights b *
        ⟪partnerVector place wave weights b, numeratorVector place weights b⟫ := by
  simp only [livingRead, sum_mul]
  rw [sum_comm, mul_sum]
  refine sum_congr rfl fun j _ => ?_
  simp only [partnerVector, partner, numeratorVector, PiLp.inner_apply, RCLike.inner_apply,
    map_mul, map_inv₀, Complex.conj_ofReal, map_sum, Complex.conj_conj]
  rw [Fintype.sum_prod_type, mul_sum, mul_sum]
  refine sum_congr rfl fun a _ => ?_
  have root : ((√97 : ℝ) : ℂ) * ((√97 : ℝ) : ℂ)⁻¹ = 1 := mul_inv_cancel₀ sqrt_ninety_seven_ne
  calc _ = bond place unit weights j * (numerators weights (place j) a *
        ∑ b : (ZMod 97)ˣ, conj (wave (a / (b : ZMod 97))) * denominators weights (place j) b) := by
        rw [mul_sum, mul_sum]
        exact sum_congr rfl fun b _ => by ring
    _ = _ := by
        linear_combination -(bond place unit weights j * (numerators weights (place j) a *
          ∑ b : (ZMod 97)ˣ, conj (wave (a / (b : ZMod 97))) *
            denominators weights (place j) b)) * root

/-- The product of the six sizes of a chosen unit and of the unit that reads it. -/
noncomputable def sixSizes (wave : AddChar (ZMod 97) ℂ) (weights : AllWeights k l) (b : living) :
    ℝ :=
  size (summands weights unit) * size (outs weights unit) *
    (‖bond place unit weights b‖ * ‖numeratorVector place weights b‖ *
      ‖partnerVector place wave weights b‖)

/-- The product of six sizes is at most what the weight decay of the two units allows. -/
lemma sixSizes_le {wave : AddChar (ZMod 97) ℂ} (wave_ne : wave ≠ 1) (weights : AllWeights k l)
    (b : living) : sixSizes place unit wave weights b ≤
      (√(firstSquares weights (place b) / 3) * √(secondSquares weights unit / 3)) ^ 3 := by
  have bond_le : ‖bond place unit weights b‖ ≤
      size (reads weights unit) * size (writes weights (place b)) := by
    refine (norm_sum_le _ _).trans ?_
    simp only [norm_mul]
    exact Real.sum_mul_le_sqrt_mul_sqrt univ _ _
  have firstMean := mul_le_sqrt_mean_cube (size (numerators weights (place b)))
    (size (denominators weights (place b))) (size (writes weights (place b)))
  have secondMean := mul_le_sqrt_mean_cube (size (reads weights unit))
    (size (summands weights unit)) (size (outs weights unit))
  rw [sixSizes, norm_numeratorVector, norm_partnerVector place wave_ne, mul_pow]
  have h₁ := zero_le_size (numerators weights (place b))
  have h₂ := zero_le_size (denominators weights (place b))
  have h₃ := zero_le_size (writes weights (place b))
  have h₄ := zero_le_size (reads weights unit)
  have h₅ := zero_le_size (summands weights unit)
  have h₆ := zero_le_size (outs weights unit)
  calc _ ≤ size (summands weights unit) * size (outs weights unit) *
        (size (reads weights unit) * size (writes weights (place b)) *
          size (numerators weights (place b)) * size (denominators weights (place b))) := by
        gcongr
    _ = (size (numerators weights (place b)) * size (denominators weights (place b)) *
          size (writes weights (place b))) * (size (reads weights unit) *
            size (summands weights unit) * size (outs weights unit)) := by ring
    _ ≤ _ := mul_le_mul firstMean secondMean (by positivity) (by positivity)

end Transformer.TwoBases.SelfFound
