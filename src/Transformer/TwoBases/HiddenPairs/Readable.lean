module

public import Transformer.TwoBases.HiddenPairs.FewHidden
public import Transformer.TwoBases.HiddenPairs.FewTrades
public import Transformer.TwoBases.HiddenPairs.SmallDecay

/-!
# Hidden pairs that the seen ones can read, with one number for how well

Source: the argument for `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, for
product units, carried from the least layer to layers near it.

`Readable seen pair factor` puts the conditions of `SmallDecay` for a hidden pair into one number: the
seen pairs carry balanced weights, the pair has a trade, and the two are steady together with
`part = √|G| / factor`. A small `factor` is a good one.

* `norm_error_le_of_readable`: a layer that fits the seen pairs has there an error of at most
  `factor · (cost - |G| ^ (3/2))`.
* `norm_error_le_of_readable_of_decay`: a layer that is no worse than the clock for half the misfit
  plus `decay` times the cost has there an error of at most `factor · decay · |G|`.
* `readable_of_few_hidden`: with at most a tenth of each row, column and answer hidden every hidden
  pair is readable with `240`. The number does not depend on the group.

`NearFewHidden` states the conclusions.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.TwoBases.SelfFound

variable {k : Type*} [Fintype k] {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {seen : Finset (G × G)}
  {weight trade : G → G → ℝ} {spread reach : ℝ} {left right out : k → G → ℂ} {pair : G × G}

/-- A trade that is small on every line is steady together with steady weights. -/
lemma steadyTogether_of_lines (steady : Steady spread weight) (short : ∀ direction line,
      ∑ index ∈ onLine direction line, trade index.1 index.2 ^ 2 ≤ reach ^ 2 * Fintype.card G) :
    SteadyTogether spread reach weight trade := by
  rcases steady with answers | columns | rows
  · exact .inl fun z => ⟨answers z,
      (sum_onLine_two (fun index => trade index.1 index.2 ^ 2) z).symm.trans_le (short 2 z)⟩
  · exact .inr (.inl fun y => ⟨columns y,
      (sum_onLine_one (fun index => trade index.1 index.2 ^ 2) y).symm.trans_le (short 1 y)⟩)
  · exact .inr (.inr fun x => ⟨rows x,
      (sum_onLine_zero (fun index => trade index.1 index.2 ^ 2) x).symm.trans_le (short 0 x)⟩)

/-- Weights and a trade for a hidden pair, with the spread and the reach that the bound needs. -/
def Readable (seen : Finset (G × G)) (pair : G × G) (factor : ℝ) : Prop :=
  ∃ weight trade : G → G → ℝ, ∃ spread reach : ℝ, Balanced seen weight ∧ Trade seen pair trade ∧
    0 ≤ spread ∧ 0 ≤ reach ∧ SteadyTogether spread reach weight trade ∧
      (spread + √(Fintype.card G) / factor * reach) ^ 2 +
        2 * (spread + √(Fintype.card G) / factor * reach) ≤ 1

/-- A layer that fits the seen pairs, at a pair that they can read. -/
theorem norm_error_le_of_readable {factor : ℝ} (factor_pos : 0 < factor) (outside : pair ∉ seen)
    (readable : Readable seen pair factor) (fits : FitsSeen seen left right out) (candidate : G) :
    ‖error left right out pair.1 pair.2 candidate‖ ≤
      factor * (cost left right out - (Fintype.card G : ℝ) ^ (3 / 2 : ℝ)) := by
  obtain ⟨weight, trade, spread, reach, balanced, traded, spread_nonneg, reach_nonneg, steady, small⟩ :=
    readable
  have root_pos : 0 < √(Fintype.card G : ℝ) := Real.sqrt_pos.mpr (Nat.cast_pos.mpr Fintype.card_pos)
  have bound := norm_error_le_of_fitsSeen balanced traded outside spread_nonneg reach_nonneg
    (by positivity) small steady fits candidate
  rw [div_mul_eq_mul_div, div_le_iff₀ factor_pos] at bound
  exact le_of_mul_le_mul_left (bound.trans_eq (by ring)) root_pos

/-- A layer that is no worse than the clock for loss and decay, at a pair that the seen ones can
read. -/
theorem norm_error_le_of_readable_of_decay {factor decay : ℝ} (factor_pos : 0 < factor)
    (outside : pair ∉ seen) (readable : Readable seen pair factor) (decay_pos : 0 < decay)
    (objective : misfit seen left right out / 2 + decay * cost left right out ≤
      decay * (Fintype.card G : ℝ) ^ (3 / 2 : ℝ)) (candidate : G) :
    ‖error left right out pair.1 pair.2 candidate‖ ≤ factor * decay * Fintype.card G := by
  obtain ⟨weight, trade, spread, reach, balanced, traded, spread_nonneg, reach_nonneg, steady, small⟩ :=
    readable
  have card_pos : (0 : ℝ) < Fintype.card G := Nat.cast_pos.mpr Fintype.card_pos
  have root_pos : 0 < √(Fintype.card G : ℝ) := Real.sqrt_pos.mpr card_pos
  have bound := norm_error_le_of_decay balanced traded outside spread_nonneg reach_nonneg
    (by positivity) small steady decay_pos objective candidate
  rw [div_mul_eq_mul_div, div_le_iff₀ factor_pos] at bound
  refine le_of_mul_le_mul_left (bound.trans_eq ?_) root_pos
  have lowest : (Fintype.card G : ℝ) ^ (3 / 2 : ℝ) = √(Fintype.card G) * Fintype.card G := by
    refine mul_left_cancel₀ root_pos.ne' (sqrt_mul_rpow.trans ?_)
    rw [← mul_assoc, Real.mul_self_sqrt card_pos.le, sq]
  rw [lowest]
  ring

/-- With at most a tenth of each line hidden the seen pairs can read every hidden one. -/
theorem readable_of_few_hidden
    (few : ∀ direction line, 10 * #(hiddenOn seen direction line) ≤ Fintype.card G)
    (outside : pair ∉ seen) : Readable seen pair 240 := by
  have large : 10 ≤ Fintype.card G := by
    have one : 0 < #(hiddenOn seen 0 (place 0 pair)) :=
      card_pos.mpr ⟨pair, mem_filter.mpr ⟨mem_onLine.mpr rfl, outside⟩⟩
    have := few 0 (place 0 pair)
    lia
  have large_real : (10 : ℝ) ≤ Fintype.card G := by exact_mod_cast large
  obtain ⟨weight, balanced, -, steady⟩ := exists_balanced_of_few_hidden few
  obtain ⟨trade, traded, short⟩ := exists_trade (most := Fintype.card G / 10)
    (fun direction line => by have := few direction line; lia) (by lia) outside
  have tenth : (10 : ℝ) * (Fintype.card G / 10 : ℕ) ≤ Fintype.card G := by
    exact_mod_cast Nat.mul_div_le _ _
  have card_pos : (0 : ℝ) < Fintype.card G := by linarith
  have reach_eq : √(11 / Fintype.card G) ^ 2 * Fintype.card G = 11 := by
    rw [Real.sq_sqrt (by positivity), div_mul_cancel₀ _ card_pos.ne']
  refine ⟨weight, trade, 2 / 5, √(11 / Fintype.card G), balanced, traded, by norm_num,
    Real.sqrt_nonneg _, steadyTogether_of_lines steady fun direction line => ?_, ?_⟩
  · refine (short direction line).trans ?_
    rw [reach_eq]
    have fraction : 5 * (1 / (Fintype.card G - 5 * (Fintype.card G / 10 : ℕ) : ℝ)) ≤
        10 / Fintype.card G := by
      rw [mul_one_div, div_le_div_iff₀ (by linarith) card_pos]
      linarith
    have nonneg : 0 ≤ 5 * (1 / (Fintype.card G - 5 * (Fintype.card G / 10 : ℕ) : ℝ)) :=
      mul_nonneg (by norm_num) (one_div_nonneg.mpr (by linarith))
    calc _ ≤ 1 + Fintype.card G * (10 / Fintype.card G : ℝ) ^ 2 := by gcongr
      _ = 1 + 100 / Fintype.card G := by field_simp; norm_num
      _ ≤ 11 := by
          have : 100 / (Fintype.card G : ℝ) ≤ 10 := (div_le_iff₀ card_pos).mpr (by linarith)
          linarith
  · have product : √(Fintype.card G) / 240 * √(11 / Fintype.card G) = √11 / 240 := by
      rw [div_mul_eq_mul_div, ← Real.sqrt_mul card_pos.le, mul_div_cancel₀ _ card_pos.ne']
    have eleven : √11 ≤ 332 / 100 := Real.sqrt_le_iff.mpr ⟨by norm_num, by norm_num⟩
    have := Real.sqrt_nonneg 11
    rw [product]
    nlinarith

end Transformer.TwoBases.HiddenPairs
