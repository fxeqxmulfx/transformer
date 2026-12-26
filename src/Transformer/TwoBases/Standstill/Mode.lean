module

public import Transformer.TwoBases.Standstill.Character

/-!
# A way out of the standstill: a character for the quotient and a wave for the sum

Source: `experiments/capri_milli_convergence/task.md`, *The standstill*, for the network of
`Network`.

`outMode character wave` sets one unit of each layer. The first reads `a` and `b` in a Dirichlet
character, the second reads `c` and writes the candidate in an additive wave, one channel joins
them, and each of the six parts has the size `1`.

* `norm_sq_outMode`, `norm_unitTable_outMode`: the weights have the mean size `1`, and so have the
  scores.
* `inner_missedTable_outMode`: it holds the signal `√97`, the most that any weights of this size
  hold (`inner_missedTable_unitTable_le`). This is so for each of the 95 · 96 choices, so none of
  them is steeper than another.
* `inner_unitTable_outMode_pairScores`: it shares nothing with the tables of two numbers.
-/

@[expose] public section

namespace Transformer.TwoBases.Standstill

open Finset InnerProductSpace
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum (fact97)
open Transformer.TwoBases.SelfFound (AllWeights)

attribute [local instance] fact97

variable {k l : Type*} [Fintype k] [Fintype l] [DecidableEq k] [DecidableEq l]

/-- **A way out of the standstill**: the unit `first` of the first layer reads the quotient in a
character, and the unit `second` of the second layer adds `c` in a wave. All else is `0`. -/
noncomputable def outMode (character : ZMod 96) (wave : ZMod 97) (first : k) (second : l) :
    AllWeights k l :=
  WithLp.toLp 2 fun
    | .inl (unit, .inl number) => if unit = first then characterPart character number else 0
    | .inl (unit, .inr (.inl number)) =>
      if unit = first then conj (characterPart character number) else 0
    | .inl (unit, .inr (.inr channel)) =>
      if unit = first then (if channel = 0 then 1 else 0) else 0
    | .inr (unit, .inl channel) =>
      if unit = second then (if channel = 0 then modePhase character wave else 0) else 0
    | .inr (unit, .inr (.inl number)) => if unit = second then conj (wavePart wave number) else 0
    | .inr (unit, .inr (.inr number)) => if unit = second then wavePart wave number else 0

variable {character : ZMod 96} {wave : ZMod 97}

/-- The scores of the mode are one way through the network, turned by the phase. -/
lemma unitTable_outMode (character : ZMod 96) (wave : ZMod 97) (first : k) (second : l) :
    unitTable (outMode character wave first second) = modePhase character wave •
      wayTable (characterPart character) (fun number => conj (characterPart character number))
        (fun number => conj (wavePart wave number)) (wavePart wave) := by
  rw [unitTable_eq_sum, Fintype.sum_eq_single second fun unit other => ?_,
    Fintype.sum_eq_single first fun unit other => ?_]
  · have joined : ∑ channel, readPart (outMode character wave first second) second channel *
        writePart (outMode character wave first second) first channel =
          modePhase character wave := by
      simp [readPart, writePart, outMode]
    rw [joined]
    congr 1
    ext place
    simp [wayTable, numeratorPart, denominatorPart, summandPart, outPart, outMode]
  · simp [writePart, outMode, other]
  · simp [readPart, outMode, other]

/-- A part that is `0` but at one unit. -/
lemma sq_partSize_ite {index : Type*} [Fintype index] (here : Prop) [Decidable here]
    (part : index → ℂ) (one : partSize part = 1) :
    partSize (fun place => if here then part place else 0) ^ 2 = if here then 1 else 0 := by
  split_ifs
  · rw [show (fun place => part place) = part from rfl, one, one_pow]
  · simp [partSize]

/-- **The weights of the mode have the mean size `1`.** -/
theorem norm_sq_outMode (character_ne : character ≠ 0) (wave_ne : wave ≠ 0) (first : k)
    (second : l) : ‖outMode character wave first second‖ ^ 2 = 6 := by
  have channel (value : ℂ) (one : ‖value‖ = 1) :
      partSize (fun place : ZMod 97 => if place = 0 then value else 0) = 1 :=
    (partSize_single 0 value).trans one
  have front (unit : k) := sq_partSize_ite (unit = first) _ (partSize_characterPart character)
  have below (unit : k) := sq_partSize_ite (unit = first) _ (partSize_denominator character)
  have writes (unit : k) := sq_partSize_ite (unit = first) _ (channel 1 norm_one)
  have reads (unit : l) := sq_partSize_ite (unit = second) _
    (channel _ (norm_modePhase character_ne wave_ne))
  have adds (unit : l) := sq_partSize_ite (unit = second) _
    ((partSize_conj (wavePart wave)).trans (partSize_wavePart wave))
  have outs (unit : l) := sq_partSize_ite (unit = second) _ (partSize_wavePart wave)
  have total := norm_sq_eq_parts (outMode character wave first second)
  refine total.trans ?_
  refine (congrArg₂ (· + ·) (sum_congr rfl fun unit _ => congrArg₂ (· + ·) (congrArg₂ (· + ·)
    (front unit) (below unit)) (writes unit)) (sum_congr rfl fun unit _ => congrArg₂ (· + ·)
      (congrArg₂ (· + ·) (reads unit) (adds unit)) (outs unit))).trans ?_
  simp only [sum_add_distrib, sum_ite_eq', mem_univ, ite_true]
  norm_num

/-- The scores of the mode have the size `1`. -/
theorem norm_unitTable_outMode (character_ne : character ≠ 0) (wave_ne : wave ≠ 0) (first : k)
    (second : l) : ‖unitTable (outMode character wave first second)‖ = 1 := by
  rw [unitTable_outMode, norm_smul, norm_modePhase character_ne wave_ne, norm_wayTable,
    partSize_characterPart, partSize_wavePart, partSize_denominator, partSize_conj,
      partSize_wavePart]
  norm_num

/-- **The mode shares nothing with the tables.** -/
theorem inner_unitTable_outMode_pairScores (character_ne : character ≠ 0) (wave_ne : wave ≠ 0)
    (first : k) (second : l) (table : PairTables) :
    ⟪unitTable (outMode character wave first second), pairScores table⟫_ℝ = 0 := by
  have turned : unitTable (outMode character wave first second) =
      wayTable (fun number => modePhase character wave * characterPart character number)
        (fun number => conj (characterPart character number))
        (fun number => conj (wavePart wave number)) (wavePart wave) := by
    rw [unitTable_outMode]
    ext place
    simp only [wayTable, WithLp.ofLp_smul, Pi.smul_apply, smul_eq_mul]
    ring
  rw [turned]
  exact inner_wayTable_pairScores (by rw [← mul_sum, sum_characterPart character_ne, mul_zero])
    (sum_denominator character_ne) (sum_wavePart wave_ne) _ table

/-- **The mode holds the signal `√97`**, the most that weights of its size can hold. -/
theorem inner_missedTable_outMode (character_ne : character ≠ 0) (wave_ne : wave ≠ 0) (first : k)
    (second : l) : ⟪missedTable, unitTable (outMode character wave first second)⟫_ℝ = √97 := by
  have held : ∑ question, ∑ candidate, (missed question candidate : ℂ) *
      unitTable (outMode character wave first second) (question, candidate) = (√97 : ℝ) := by
    rw [unitTable_outMode]
    simp only [WithLp.ofLp_smul, Pi.smul_apply, smul_eq_mul, mul_left_comm _ (modePhase _ _),
      ← mul_sum]
    rw [sum_missed_wayTable character_ne, modePhase, div_mul_eq_mul_div,
      ← Complex.normSq_eq_conj_mul_self,
      Complex.normSq_eq_norm_sq, norm_gaussSum character_ne wave_ne]
    push_cast
    rw [sq, mul_div_cancel_right₀]
    simp
  rw [inner_missedTable, held, Complex.ofReal_re]

example := norm_sq_outMode (character := 1) (wave := 1) (by decide) (by decide)
  (0 : Fin 2) (0 : Fin 3)

example := norm_unitTable_outMode (character := 1) (wave := 1) (by decide) (by decide) (0 : Fin 2)
  (0 : Fin 3)

example := inner_unitTable_outMode_pairScores (character := 1) (wave := 1) (by decide) (by decide)
  (0 : Fin 2) (0 : Fin 3) 0

example := inner_missedTable_outMode (character := 1) (wave := 1) (by decide)
  (by decide) (0 : Fin 2) (0 : Fin 3)

end Transformer.TwoBases.Standstill
