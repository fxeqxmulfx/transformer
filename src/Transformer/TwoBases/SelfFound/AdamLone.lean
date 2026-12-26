module

public import Transformer.TwoBases.SelfFound.BatchGap

/-!
# A network that knows one answer

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

* `lone top height`: one unit of each layer, joined by the channel `0`. The unit of the first layer
  has the weight `top` for the numerator `1`. The five others that it needs to answer `1 / 1 + 0`
  are `height`. All other weights are `0`.
* `scoreSpeed_lone`: how fast its scores change along a line.
* `inner_lone`: its product with any network.

`AdamLoneSlope` has the gradient and the loss there.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix
open Transformer.Grokking.FlatSpectrum
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} [DecidableEq k] [DecidableEq l]

/-- One unit of each layer, with one weight `top` and five weights `height`, which answers
`1 / 1 + 0`. -/
noncomputable def lone (first : k) (second : l) (top height : ℝ) : AllWeights k l :=
  WithLp.toLp 2 (Sum.elim
    (fun place => if place.1 = first then
      Sum.elim (fun a => if a = 1 then (top : ℂ) else 0)
        (Sum.elim (fun b => if b = 1 then (height : ℂ) else 0)
          fun i => if i = 0 then (height : ℂ) else 0) place.2 else 0)
    fun place => if place.1 = second then
      Sum.elim (fun i => if i = 0 then (height : ℂ) else 0)
        (Sum.elim (fun c => if c = 0 then (height : ℂ) else 0)
          fun q => if q = 1 then (height : ℂ) else 0) place.2 else 0)

variable (first : k) (second : l) (top height : ℝ)

lemma lone_add (other_top other_height scale : ℝ) :
    lone first second top height + scale • lone first second other_top other_height =
      lone first second (top + scale * other_top) (height + scale * other_height) := by
  ext place
  rcases place with ⟨j, a | b | i⟩ | ⟨u, i | c | q⟩ <;>
    simp only [lone, PiLp.add_apply, PiLp.smul_apply, Complex.real_smul, Sum.elim_inl,
      Sum.elim_inr] <;> split_ifs <;> push_cast <;> ring

variable [Fintype k] [Fintype l]

lemma jointScores_lone (question : Question) (candidate : ZMod 97) :
    jointScores (lone first second top height) question candidate =
      if question = ((1, 1), 0) ∧ candidate = 1 then ((top * height ^ 5 : ℝ) : ℂ) else 0 := by
  obtain ⟨⟨a, b⟩, c⟩ := question
  simp only [jointScores, twoLayerScores, lone, Sum.elim_inl, Sum.elim_inr, ite_mul, mul_ite,
    zero_mul, mul_zero, sum_ite_eq', mem_univ, ite_true, Prod.mk.injEq]
  split_ifs <;> simp_all
  ring

lemma one_changed : (univ.filter fun changed : Finset (Fin 6) => #changed = 1) =
    {{0}, {1}, {2}, {3}, {4}, {5}} := by decide

/-- How fast the scores change at a lone network. -/
lemma scoreSpeed_lone (direction : AllWeights k l) (a : ZMod 97) (b : (ZMod 97)ˣ)
    (c candidate : ZMod 97) :
    scoreSpeed (lone first second top height) direction (a, b) (c, candidate) =
      (if b = 1 ∧ c = 0 ∧ candidate = 1 then
        direction (.inl (first, .inl a)) * (height : ℂ) ^ 5 else 0) +
      (if a = 1 ∧ c = 0 ∧ candidate = 1 then
        direction (.inl (first, .inr (.inl b))) * (top * (height : ℂ) ^ 4) else 0) +
      (if a = 1 ∧ b = 1 ∧ c = 0 ∧ candidate = 1 then (direction (.inl (first, .inr (.inr 0))) +
        direction (.inr (second, .inl 0))) * (top * (height : ℂ) ^ 4) else 0) +
      (if a = 1 ∧ b = 1 ∧ candidate = 1 then
        direction (.inr (second, .inr (.inl c))) * (top * (height : ℂ) ^ 4) else 0) +
      if a = 1 ∧ b = 1 ∧ c = 0 then
        direction (.inr (second, .inr (.inr candidate))) * (top * (height : ℂ) ^ 4) else 0 := by
  have entry (changed : Finset (Fin 6)) := mixedScores_apply
    (exchange (lone first second top height) direction changed) ((a, b), c) candidate
  simp only at entry
  rw [scoreSpeed, Matrix.sum_apply, one_changed]
  rw [sum_insert (by decide), sum_insert (by decide), sum_insert (by decide),
    sum_insert (by decide), sum_insert (by decide), sum_singleton]
  simp only [entry]
  simp only [exchange, Fin.prod_univ_six, termFactors, Matrix.cons_val_zero, Matrix.cons_val_one,
    Matrix.cons_val, mem_singleton, ite_true, numerators, denominators, writes, reads, summands,
    outs, lone, Fin.reduceEq, ite_false, Sum.elim_inl, Sum.elim_inr, Fintype.sum_prod_type,
    mul_ite, ite_mul, zero_mul, mul_zero, sum_ite_eq', sum_ite_irrel, sum_const_zero, mem_univ]
  by_cases numerator : a = 1 <;> by_cases denominator : b = 1 <;> by_cases summand : c = 0 <;>
    by_cases right : candidate = 1 <;>
      simp only [numerator, denominator, summand, right, ite_true, ite_false, and_self, and_true,
        and_false, add_zero, zero_add] <;> ring

lemma inner_ite_left (condition : Prop) [Decidable condition] (value other : ℂ) :
    inner ℝ (if condition then value else 0) other =
      if condition then inner ℝ value other else 0 := by
  split_ifs <;> simp

lemma inner_ofReal_left (value : ℝ) (other : ℂ) : inner ℝ (value : ℂ) other = value * other.re := by
  rw [Complex.inner]
  simp
  ring

/-- A lone network times any other. -/
lemma inner_lone (direction : AllWeights k l) :
    inner ℝ (lone first second top height) direction =
      top * (direction (.inl (first, .inl 1))).re +
        height * ((direction (.inl (first, .inr (.inl 1)))).re +
          (direction (.inl (first, .inr (.inr 0)))).re + (direction (.inr (second, .inl 0))).re +
            (direction (.inr (second, .inr (.inl 0)))).re +
              (direction (.inr (second, .inr (.inr 1)))).re) := by
  rw [PiLp.inner_apply, Fintype.sum_sum_type, Fintype.sum_prod_type, Fintype.sum_prod_type]
  simp only [lone, Sum.elim_inl, Sum.elim_inr, Fintype.sum_sum_type, inner_ite_left,
    inner_ofReal_left, sum_ite_irrel, sum_ite_eq', mem_univ, ite_true, sum_const_zero]
  ring

end Transformer.TwoBases.SelfFound
