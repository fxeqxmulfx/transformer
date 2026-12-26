module

public import Transformer.TwoBases.SelfFound.JointLiving

/-!
# What the units that are not chosen can add to a score

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

* `first_weight_le`, `second_weight_le`: each weight of such a unit is at most the size of all of
  them together.
* `norm_jointScores_sub_le`: so the scores differ from those of the chosen units by at most a cube
  of this size. Every term of a score that such a unit enters has three of its weights.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Filter Topology
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

variable {k l : Type*} [Fintype k] [Fintype l]

variable {living : Finset (ZMod 97)ˣ} (place : living ↪ k) (unit : l)

lemma norm_apply_le_size {A : Type*} [Fintype A] (function : A → ℂ) (x : A) :
    ‖function x‖ ≤ size function :=
  Real.le_sqrt_of_sq_le (single_le_sum (f := fun x => ‖function x‖ ^ 2)
    (fun _ _ => sq_nonneg _) (mem_univ x))

lemma le_sqrt_of_size {A : Type*} [Fintype A] {function : A → ℂ} {total : ℝ}
    (h : size function ^ 2 ≤ total) (x : A) : ‖function x‖ ≤ √total :=
  (norm_apply_le_size function x).trans (Real.le_sqrt_of_sq_le h)

/-- A weight of a unit of the first layer that is not chosen is at most the size of all of them. -/
lemma first_weight_le (weights : AllWeights k l) {j : k} (outside : j ∉ Set.range place) (index) :
    ‖weights (.inl (j, index))‖ ≤ √(restSquares place unit weights) := by
  classical
  have member : j ∈ univ.filter fun j => j ∉ Set.range place :=
    mem_filter.mpr ⟨mem_univ j, outside⟩
  have own : firstSquares weights j ≤ restSquares place unit weights :=
    (single_le_sum (f := fun j => firstSquares weights j)
      (fun j _ => firstSquares_nonneg weights j) member).trans
        (le_add_of_nonneg_right (sum_nonneg fun _ _ => secondSquares_nonneg _ _))
  have h₁ := sq_nonneg (size (numerators weights j))
  have h₂ := sq_nonneg (size (denominators weights j))
  have h₃ := sq_nonneg (size (writes weights j))
  unfold firstSquares at own
  rcases index with a | b | channel
  · exact le_sqrt_of_size (function := numerators weights j) (by linarith) a
  · exact le_sqrt_of_size (function := denominators weights j) (by linarith) b
  · exact le_sqrt_of_size (function := writes weights j) (by linarith) channel

/-- The same for the units of the second layer. -/
lemma second_weight_le (weights : AllWeights k l) {u : l} (outside : u ≠ unit) (index) :
    ‖weights (.inr (u, index))‖ ≤ √(restSquares place unit weights) := by
  classical
  have member : u ∈ univ.filter fun u => u ≠ unit := mem_filter.mpr ⟨mem_univ u, outside⟩
  have own : secondSquares weights u ≤ restSquares place unit weights :=
    (single_le_sum (f := fun u => secondSquares weights u)
      (fun u _ => secondSquares_nonneg weights u) member).trans
        (le_add_of_nonneg_left (sum_nonneg fun _ _ => firstSquares_nonneg _ _))
  have h₁ := sq_nonneg (size (reads weights u))
  have h₂ := sq_nonneg (size (summands weights u))
  have h₃ := sq_nonneg (size (outs weights u))
  unfold secondSquares at own
  rcases index with channel | c | q
  · exact le_sqrt_of_size (function := reads weights u) (by linarith) channel
  · exact le_sqrt_of_size (function := summands weights u) (by linarith) c
  · exact le_sqrt_of_size (function := outs weights u) (by linarith) q

/-- **The scores without the units that are not chosen**: the difference has three weights of such a
unit in every term. -/
lemma norm_jointScores_sub_le {weights : AllWeights k l} {most : ℝ}
    (weight_le : ∀ index, ‖weights index‖ ≤ most) (question : Question) (candidate : ZMod 97) :
    ‖jointScores weights question candidate - livingRead place unit weights question.1 *
        summands weights unit question.2 * outs weights unit candidate‖ ≤
      Fintype.card l * (97 * Fintype.card k) * (most ^ 3 * √(restSquares place unit weights) ^ 3) :=
    by
  classical
  let term : l → ZMod 97 → k → ℂ := fun u i j => reads weights u i *
    (numerators weights j question.1.1 * denominators weights j question.1.2 * writes weights j i) *
      summands weights u question.2 * outs weights u candidate
  have all : jointScores weights question candidate = ∑ u, ∑ i, ∑ j, term u i j := by
    simp only [jointScores, twoLayerScores, term, sum_mul, mul_sum, reads, numerators,
      denominators, writes, summands, outs]
  have chosen : livingRead place unit weights question.1 * summands weights unit question.2 *
      outs weights unit candidate =
        ∑ u, ∑ i, ∑ j, if u = unit ∧ j ∈ Set.range place then term u i j else 0 := by
    rw [Fintype.sum_eq_single unit fun u hu => by simp [hu]]
    simp only [true_and]
    have inner (i : ZMod 97) : ∑ j, (if j ∈ Set.range place then term unit i j else 0) =
        ∑ b, term unit i (place b) := by
      rw [← sum_filter, ← sum_map univ place]
      refine sum_congr ?_ fun _ _ => rfl
      ext j
      simp
    simp only [inner]
    rw [sum_comm]
    simp only [livingRead, bond, term, sum_mul]
    refine sum_congr rfl fun b _ => sum_congr rfl fun i _ => ?_
    ring
  have most_nonneg : 0 ≤ most := (norm_nonneg _).trans (weight_le (.inr (unit, .inl 0)))
  set rest := √(restSquares place unit weights) with hrest
  have rest_nonneg : 0 ≤ rest := Real.sqrt_nonneg _
  have bound (u : l) (i : ZMod 97) (j : k) :
      ‖term u i j - if u = unit ∧ j ∈ Set.range place then term u i j else 0‖ ≤
        most ^ 3 * rest ^ 3 := by
    split_ifs with h
    · rw [sub_self, norm_zero]
      positivity
    · rw [sub_zero]
      simp only [term, norm_mul]
      have split : ‖reads weights u i‖ * (‖numerators weights j question.1.1‖ *
          ‖denominators weights j question.1.2‖ * ‖writes weights j i‖) *
            ‖summands weights u question.2‖ * ‖outs weights u candidate‖ =
          (‖reads weights u i‖ * ‖summands weights u question.2‖ * ‖outs weights u candidate‖) *
            (‖numerators weights j question.1.1‖ * ‖denominators weights j question.1.2‖ *
              ‖writes weights j i‖) := by ring
      have triple {x y z t : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) (hz : 0 ≤ z) (hxt : x ≤ t) (hyt : y ≤ t)
          (hzt : z ≤ t) : x * y * z ≤ t ^ 3 := by
        have ht := hx.trans hxt
        calc x * y * z ≤ t * t * t :=
              mul_le_mul (mul_le_mul hxt hyt hy ht) hzt hz (mul_nonneg ht ht)
          _ = t ^ 3 := by ring
      have firstAll := triple (norm_nonneg _) (norm_nonneg _) (norm_nonneg _)
        (weight_le (.inl (j, .inl question.1.1))) (weight_le (.inl (j, .inr (.inl question.1.2))))
        (weight_le (.inl (j, .inr (.inr i))))
      have secondAll := triple (norm_nonneg _) (norm_nonneg _) (norm_nonneg _)
        (weight_le (.inr (u, .inl i))) (weight_le (.inr (u, .inr (.inl question.2))))
        (weight_le (.inr (u, .inr (.inr candidate))))
      rw [split]
      rcases not_and_or.mp h with hu | hj
      · have := triple (norm_nonneg _) (norm_nonneg _) (norm_nonneg _)
          (second_weight_le place unit weights hu (.inl i))
          (second_weight_le place unit weights hu (.inr (.inl question.2)))
          (second_weight_le place unit weights hu (.inr (.inr candidate)))
        calc _ ≤ rest ^ 3 * most ^ 3 := mul_le_mul this firstAll (by positivity) (by positivity)
          _ = _ := mul_comm _ _
      · have := triple (norm_nonneg _) (norm_nonneg _) (norm_nonneg _)
          (first_weight_le place unit weights hj (.inl question.1.1))
          (first_weight_le place unit weights hj (.inr (.inl question.1.2)))
          (first_weight_le place unit weights hj (.inr (.inr i)))
        exact mul_le_mul secondAll this (by positivity) (by positivity)
  rw [all, chosen, ← sum_sub_distrib]
  simp only [← sum_sub_distrib]
  refine (norm_sum_le_of_le _ fun u _ => norm_sum_le_of_le _ fun i _ =>
    norm_sum_le_of_le _ fun j _ => bound u i j).trans_eq ?_
  simp only [sum_const, card_univ, nsmul_eq_mul, ZMod.card]
  push_cast
  ring

end Transformer.TwoBases.SelfFound
