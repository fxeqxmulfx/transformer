module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors.Barrier
public import Transformer.Grokking.Protocol.AdamConvergence.RegionDefs

/-!
# Weights of two real units with one summand turned over

Source: the task `(a / b + c) mod 97` of `experiments/capri_milli_v3/README.md`; `review/flat_spectrum.md`,
item WD17, for the penalty. The model is that of `Wave` at the width `2`. The weights and the sets are
not there.

`reflected` answers all summands but `0` with the rotation by the summand, and the summand `0` with a
reflection. A reflection has the determinant `-1` and a rotation `1` (`turnOf_reflected`).

The seen sets are those between `fewPairs` and `mostPairs`. In them the summand `0` is seen with the
quotients `0`, `1` and `25` alone, and `25` with no other summand. So the code of `25` can be chosen for
the reflection, and `0` and `1` are the only quotients that the summand `0` shares with the rest. The
reflection exchanges their two answers, which are one step of the wave apart. So the summed loss is at
most `24` (`fitLoss_reflected_le`), below the `47` of `loss_ge_of_turn_eq_zero`.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors

open Matrix
open Transformer.Grokking.FlatSpectrum Transformer.Grokking.FlatSpectrum.Training

attribute [local instance] fact97

/-- Six pairs `(a / b, c)`: two for the wrong answer, and one more for each of the summands `0`, `1`. -/
def fewPairs : Set (ZMod 97 × ZMod 97) := {(0, 0), (1, 0), (25, 0), (0, 1), (1, 1), (24, 1)}

/-- All pairs `(a / b, c)` but those of the summand `0` with quotients other than `0`, `1` and `25`, and
those of the quotient `25` with summands other than `0`. -/
def mostPairs : Set (ZMod 97 × ZMod 97) :=
  {pair | (pair.2 = 0 → pair.1 = 0 ∨ pair.1 = 1 ∨ pair.1 = 25) ∧ (pair.2 ≠ 0 → pair.1 ≠ 25)}

lemma fewPairs_subset_mostPairs : fewPairs ⊆ mostPairs := by
  rintro ⟨quotient, summand⟩ member
  simp only [fewPairs, Set.mem_insert_iff, Set.mem_singleton_iff, Prod.mk.injEq] at member
  rcases member with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;>
    simp only [mostPairs, Set.mem_ofPred_eq] <;> decide

/-- `mostPairs` has `9219` of the `9409` pairs. -/
lemma ncard_mostPairs : mostPairs.ncard = 9219 := by
  have split : mostPairs = ({0, 1, 25} ×ˢ {0}) ∪ ({25}ᶜ ×ˢ {0}ᶜ) := by
    ext ⟨quotient, summand⟩
    by_cases zero : summand = 0 <;> simp [mostPairs, zero]
  have apart : Disjoint (({0, 1, 25} : Set (ZMod 97)) ×ˢ ({0} : Set (ZMod 97))) ({25}ᶜ ×ˢ {0}ᶜ) :=
    Set.disjoint_prod.2 (Or.inr disjoint_compl_right)
  have three : ({0, 1, 25} : Set (ZMod 97)).ncard = 3 := by
    rw [Set.ncard_eq_toFinset_card']
    decide
  rw [split, Set.ncard_union_eq apart, Set.ncard_prod, Set.ncard_prod, Set.ncard_compl,
    Set.ncard_compl, Set.ncard_singleton, Set.ncard_singleton, three, Nat.card_eq_fintype_card,
    ZMod.card]

/-- The residue whose wave is the code of the pairs with this quotient. -/
def codeResidue (quotient : ZMod 97) : ZMod 97 := if quotient = 25 then -24 else quotient

/-- **Two real units with the summand `0` turned over.** The two rows of another summand `c` multiply the
code with `ψ(c)`, and those of `0` give `ψ(1)` times the conjugate of the code. -/
noncomputable def reflected : RealPlace (ZMod 97) Pair (Fin 2) → ℝ :=
  Sum.elim (fun place => reIm (if place.1.1 = 0 then
      ZMod.stdAddChar (1 : ZMod 97) * ![1, -Complex.I] place.1.2
    else ZMod.stdAddChar place.1.1 * ![1, Complex.I] place.1.2) place.2)
    fun place => reIm (ZMod.stdAddChar (codeResidue (place.1.1 / (place.1.2 : ZMod 97))))
      (![false, true] place.2)

lemma realOutput_reflected_zero (pair : Pair) : realOutput reflected pair 0 =
    ZMod.stdAddChar (1 - codeResidue (pair.1 / (pair.2 : ZMod 97))) := by
  rw [sub_eq_add_neg, AddChar.map_add_eq_mul, AddChar.map_neg_eq_conj]
  apply Complex.ext <;> simp [realOutput, reflected, reIm, Fin.sum_univ_two]
  ring

lemma realOutput_reflected {summand : ZMod 97} (other : summand ≠ 0) (pair : Pair) :
    realOutput reflected pair summand =
      ZMod.stdAddChar (codeResidue (pair.1 / (pair.2 : ZMod 97)) + summand) := by
  rw [add_comm, AddChar.map_add_eq_mul]
  apply Complex.ext <;> simp [realOutput, reflected, reIm, Fin.sum_univ_two, other] <;> ring

/-- The summand `0` has the determinant `-1` and the summand `1` has `1`. -/
lemma turnOf_reflected : turnOf reflected 0 = -1 ∧ turnOf reflected 1 = 1 := by
  have unit := step_bounds.2.2
  constructor <;> simp [turnOf, reflected, reIm] <;> linarith

/-- No weight is above `1`. -/
lemma abs_reflected_le (place : RealPlace (ZMod 97) Pair (Fin 2)) : |reflected place| ≤ 1 := by
  have part (value : ℂ) (unit : ‖value‖ = 1) (chosen : Bool) : |reIm value chosen| ≤ 1 := by
    cases chosen
    · exact unit ▸ Complex.abs_re_le_norm value
    · exact unit ▸ Complex.abs_im_le_norm value
  rcases place with ⟨⟨summand, unit⟩, chosen⟩ | ⟨pair, unit⟩
  · refine part _ ?_ _
    dsimp only
    split_ifs <;> fin_cases unit <;> simp
  · exact part _ (AddChar.norm_apply _ _) _

/-- **The summed loss of the reflected weights is at most `24`** on every seen set below `mostPairs`. -/
theorem fitLoss_reflected_le {asked : Set (ZMod 97 × ZMod 97)} (most : asked ⊆ mostPairs) :
    fitLoss (askedQuestions asked) answerKernel (realOutput reflected) ≤ 24 := by
  classical
  have step : ‖(ZMod.stdAddChar (1 : ZMod 97) : ℂ) - 1‖ ^ 2 ≤ 1 / 200 := by
    obtain ⟨large, -, unit⟩ := step_bounds
    rw [Complex.sq_norm, Complex.normSq_apply]
    simp only [Complex.sub_re, Complex.sub_im, Complex.one_re, Complex.one_im]
    nlinarith
  have row (pair : Pair) : ∑ summand, ‖mask (askedQuestions asked)
      (realOutput reflected - answerKernel) pair summand‖ ^ 2 ≤ 1 / 200 := by
    rw [Finset.sum_eq_single 0 (fun summand _ other => ?_) (by simp)]
    · rw [mask, of_apply]
      split_ifs with seen
      · have cases : pair.1 / (pair.2 : ZMod 97) = 0 ∨ pair.1 / (pair.2 : ZMod 97) = 1 ∨
            pair.1 / (pair.2 : ZMod 97) = 25 := (most seen).1 rfl
        have table : answerKernel pair 0 = ZMod.stdAddChar (pair.1 / (pair.2 : ZMod 97)) := by
          simp [answerKernel, answer]
        rw [Matrix.sub_apply, realOutput_reflected_zero, table]
        rcases cases with zero | one | last
        · rw [zero, show (1 : ZMod 97) - codeResidue 0 = 1 by decide, AddChar.map_zero_eq_one]
          exact step
        · rw [one, show (1 : ZMod 97) - codeResidue 1 = 0 by decide, AddChar.map_zero_eq_one,
            norm_sub_rev]
          exact step
        · rw [last, show (1 : ZMod 97) - codeResidue 25 = 25 by decide, sub_self]
          norm_num
      · norm_num
    · rw [mask, of_apply]
      split_ifs with seen
      · have quotient : pair.1 / (pair.2 : ZMod 97) ≠ 25 := (most seen).2 other
        rw [Matrix.sub_apply, realOutput_reflected other, codeResidue, ite_eq_right quotient]
        simp [answerKernel, answer]
      · simp
  rw [fitLoss, frobeniusSq]
  have total := Finset.sum_le_sum fun pair (_ : pair ∈ Finset.univ) => row pair
  rw [Finset.sum_const, Finset.card_univ, card_pair, nsmul_eq_mul] at total
  norm_num at total
  linarith

/-- The sum of the penalties of the reflected weights. -/
lemma sum_adamPenalty_reflected_le {decay : ℝ} (decay_pos : 0 < decay) (decay_le : decay ≤ 1 / 2) :
    ∑ place, adamPenalty decay (reflected place) ≤ 38024 * decay := by
  have each (place : RealPlace (ZMod 97) Pair (Fin 2)) :
      adamPenalty decay (reflected place) ≤ 2 * decay := by
    have small := abs_reflected_le place
    have inside : decay * |reflected place| ≤ 1 / 2 := by nlinarith [abs_nonneg (reflected place)]
    refine (adamPenalty_le decay_pos (by linarith)).trans ?_
    have cube : |reflected place| ^ 3 ≤ 1 := pow_le_one₀ (abs_nonneg _) small
    have square : reflected place ^ 2 ≤ 1 := by
      rw [← sq_abs]
      exact pow_le_one₀ (abs_nonneg _) small
    have quotient : decay ^ 2 * |reflected place| ^ 3 / (1 - decay * |reflected place|) ≤ decay := by
      rw [div_le_iff₀ (by linarith)]
      nlinarith [mul_le_mul_of_nonneg_left cube (sq_nonneg decay)]
    nlinarith
  refine (Finset.sum_le_sum fun place _ => each place).trans_eq ?_
  have count : Fintype.card (RealPlace (ZMod 97) Pair (Fin 2)) = 19012 := by
    rw [Fintype.card_sum, Fintype.card_prod, Fintype.card_prod, Fintype.card_prod, card_pair, ZMod.card]
    rfl
  rw [Finset.sum_const, Finset.card_univ, count, nsmul_eq_mul]
  push_cast
  ring

example := fitLoss_reflected_le fewPairs_subset_mostPairs

example := sum_adamPenalty_reflected_le (decay := 1 / 100) (by norm_num) (by norm_num)

end Transformer.Grokking.FlatSpectrum.DivisionSum.RealFactors
