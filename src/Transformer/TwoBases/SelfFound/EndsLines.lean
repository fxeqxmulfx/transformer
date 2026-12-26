module

public import Transformer.TwoBases.SelfFound.EndsCost

/-!
# Functions of the denominator that serve several waves at once

Source: the question below which loss a run on `a / b + c` modulo 97 must end with Dirichlet
characters (`EndsMain`).

* `SharedLines`: `96` orthonormal functions of the denominator, each of which is only multiplied by
  a constant when `b` is multiplied by `r`, for each wave `x ↦ ψ (r * x)`. The Dirichlet characters
  are such functions for all waves. For the waves of the squares mixtures of two characters are too
  (`EndsMixtures`).
* `SharedLines.sum_partner`: with one set of numerators, the partners of the lines, they make every
  one of these waves of `a / b`.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

lemma partner_apply (wave : AddChar (ZMod 97) ℂ) (denominator : (ZMod 97)ˣ → ℂ) (a : ZMod 97) :
    partner wave denominator a = ((√97 : ℝ) : ℂ)⁻¹ *
      ∑ b : (ZMod 97)ˣ, wave (a / (b : ZMod 97)) * conj (denominator b) := rfl

/-- **Lines that several waves share**: orthonormal functions of the denominator, each multiplied by
a constant of its own when the denominator is multiplied by the ratio of one of the waves. -/
structure SharedLines (waves : Finset (ZMod 97)ˣ) (line turn : (ZMod 97)ˣ → (ZMod 97)ˣ → ℂ) :
    Prop where
  orthonormal : ∀ i j, ∑ b, line i b * conj (line j b) = if i = j then 1 else 0
  turned : ∀ j, ∀ r ∈ waves, ∀ b, line j (r * b) = turn j r * line j b

variable {waves : Finset (ZMod 97)ˣ} {line turn : (ZMod 97)ˣ → (ZMod 97)ˣ → ℂ}

/-- The constants have modulus `1`. -/
lemma SharedLines.conj_turn_mul (lines : SharedLines waves line turn) (j : (ZMod 97)ˣ)
    {r : (ZMod 97)ˣ} (member : r ∈ waves) : conj (turn j r) * turn j r = 1 := by
  have own := lines.orthonormal j j
  rw [ite_eq_left rfl] at own
  have moved : ∑ b, line j (r * b) * conj (line j (r * b)) = 1 :=
    (Equiv.sum_comp (Equiv.mulLeft r) fun b => line j b * conj (line j b)).trans own
  simp only [lines.turned j r member, map_mul] at moved
  rw [← moved, ← mul_one (conj (turn j r) * turn j r), ← own, mul_sum]
  exact sum_congr rfl fun b _ => by ring

lemma SharedLines.norm_turn (lines : SharedLines waves line turn) (j : (ZMod 97)ˣ)
    {r : (ZMod 97)ˣ} (member : r ∈ waves) : ‖turn j r‖ = 1 := by
  have h := lines.conj_turn_mul j member
  rw [Complex.conj_mul', ← Complex.ofReal_pow] at h
  have square : ‖turn j r‖ ^ 2 = 1 := by exact_mod_cast h
  exact (pow_eq_one_iff_of_nonneg (norm_nonneg _) two_ne_zero).mp square

/-- The lines are complete: `96` orthonormal functions of `96` denominators. -/
lemma SharedLines.complete (lines : SharedLines waves line turn) (b b' : (ZMod 97)ˣ) :
    ∑ i, conj (line i b') * line i b = if b = b' then 1 else 0 := by
  let matrix : Matrix (ZMod 97)ˣ (ZMod 97)ˣ ℂ := Matrix.of line
  have rows : matrix * matrix.conjTranspose = 1 := by
    ext i j
    simpa [matrix, Matrix.mul_apply, Matrix.one_apply] using lines.orthonormal i j
  have columns : matrix.conjTranspose * matrix = 1 := 
    (Matrix.mul_eq_one_comm_of_card_eq _ _ _ rfl).mp rows
  have columns := congrFun (congrFun columns b') b
  simpa [matrix, Matrix.mul_apply, Matrix.one_apply, eq_comm (a := b)] using columns

/-- **The lines with their partners make every wave that shares them.** -/
lemma SharedLines.sum_partner (lines : SharedLines waves line turn) {r : (ZMod 97)ˣ}
    (member : r ∈ waves) (a : ZMod 97) (b : (ZMod 97)ˣ) :
    ∑ i, conj (turn i r) * partner ZMod.stdAddChar (line i) a * line i b =
      ((√97 : ℝ) : ℂ)⁻¹ * waveAt r (a / (b : ZMod 97)) := by
  have back (i : (ZMod 97)ˣ) : line i b = turn i r * line i (r⁻¹ * b) := by
    rw [← lines.turned i r member, mul_inv_cancel_left]
  have term (i : (ZMod 97)ˣ) :
      conj (turn i r) * partner ZMod.stdAddChar (line i) a * line i b =
        ∑ b' : (ZMod 97)ˣ, ((√97 : ℝ) : ℂ)⁻¹ * ZMod.stdAddChar (a / (b' : ZMod 97)) *
          (conj (line i b') * line i (r⁻¹ * b)) := by
    rw [back i, partner_apply, mul_sum, mul_sum, sum_mul]
    refine sum_congr rfl fun b' _ => ?_
    linear_combination ((√97 : ℝ) : ℂ)⁻¹ * ZMod.stdAddChar (a / (b' : ZMod 97)) *
      conj (line i b') * line i (r⁻¹ * b) * lines.conj_turn_mul i member
  simp only [term]
  rw [sum_comm]
  simp only [← mul_sum, lines.complete, mul_ite, mul_one, mul_zero, sum_ite_eq, mem_univ, ite_true]
  rw [waveAt_apply]
  congr 2
  rw [Units.val_mul, Units.val_inv_eq_inv_val]
  have := r.ne_zero
  have := b.ne_zero
  field_simp

end Transformer.TwoBases.SelfFound
