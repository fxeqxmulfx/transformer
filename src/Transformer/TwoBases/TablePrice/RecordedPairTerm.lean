module

public import Transformer.TwoBases.TablePrice.PairTermOf
public import Transformer.TwoBases.TablePrice.SunkPrice

/-!
# The recorded splits: the table of the experiment alone is not right at all seen pairs

Source: `experiments/capri_milli_mixed/README.md`, *What the scores are made of*, and
`experiments/capri_milli_convergence/task.md`, hypothesis E. The table is the term `pairs` of the
scores (`IsPairTerm`), and the ten splits are those of the recorded seeds.

* `few_hidden`: each split has an `x` or a `c` with at most one hidden pair, which the kernel
  counts.
* `recorded_pairTerm_not_right`: so on none of them such a term is right at all the seen pairs by
  itself, whatever network writes it and whatever it costs. There is no price of a table in this
  sense that answers the seen pairs alone. `recorded_term_not_right` says it of the term as the
  program of the experiment builds it from any scores.
* `recorded_pairTerm_mean`: what can be priced is what it lifts the seen answers by on the mean. For
  its price a layer with such scores gives them at most `1 / 2.94` of what the clock with real
  weights gives them, and at most `1 / 4.17` of what the one with complex weights does.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound
open Transformer.TwoBases.TablePrice.Splits

/-- The number of the hidden pairs with one `c`, or with one `x`, as the kernel counts them. -/
def hiddenOnLine (rows : ℕ) (isSummand : Bool) (line : ℕ) : ℕ :=
  sumBelow (fun place => if isSummand then hiddenBit rows place line else hiddenBit rows line place)
    97

/-- An `x`, or a `c` where it says so, with few hidden pairs on each recorded split. -/
def fewLine : Fin 10 → Bool × ℕ :=
  ![(false, 43), (true, 58), (true, 40), (true, 66), (false, 64), (false, 29), (false, 51),
    (true, 65), (false, 20), (true, 78)]

/-- **Each recorded split has an `x` or a `c` with at most one hidden pair.** -/
theorem few_hidden : ∀ seed : Fin 10, (fewLine seed).2 < 97 ∧
    hiddenOnLine (hiddenRows seed) (fewLine seed).1 (fewLine seed).2 ≤ 1 := by
  decide +kernel

/-- The hidden ones of the pairs on a line, by what the kernel reads. -/
lemma card_hidden_eq (rows : ℕ) (pairs : ZMod 97 → ZMod 97 × ZMod 97) :
    #{place | pairs place ∉ (hiddenOf rows)ᶜ} =
      ∑ place, hiddenBit rows (pairs place).1.val (pairs place).2.val := by
  rw [card_filter]
  refine sum_congr rfl fun place _ => ?_
  have tells := hiddenBit_eq (rows := rows) (pairs place)
  have le := hiddenBit_le rows (pairs place).1.val (pairs place).2.val
  have other : pairs place ∉ (hiddenOf rows)ᶜ ↔ pairs place ∈ hiddenOf rows := by
    rw [mem_compl, not_not]
  rw [← other] at tells
  generalize hiddenBit rows (pairs place).1.val (pairs place).2.val = bit at tells le ⊢
  by_cases hidden : pairs place ∉ (hiddenOf rows)ᶜ
  · have nonzero := tells.mp hidden
    rw [ite_eq_left hidden]
    omega
  · rw [ite_eq_right hidden, by_contra fun nonzero => hidden (tells.mpr nonzero)]

/-- A table of the pairs is not right at all seen pairs if a line has at most one hidden pair. -/
lemma IsPairTerm.exists_not_right {rows line : ℕ} {isSummand : Bool} (below : line < 97)
    (few : hiddenOnLine rows isSummand line ≤ 1) {scores : ZMod 97 → ZMod 97 → ZMod 97 → ℝ}
    (table : IsPairTerm scores) : ∃ pair ∈ (hiddenOf rows)ᶜ, ¬ RightOn scores pair.1 pair.2 := by
  have : Nontrivial (ZMod 97) := ⟨0, 1, by decide⟩
  by_contra! right
  have value := ZMod.val_natCast_of_lt below
  rw [hiddenOnLine, sumBelow_eq] at few
  cases isSummand
  · have many := table.two_le_hidden_of_quotient right (line : ZMod 97)
    rw [card_hidden_eq rows fun c => (_, c)] at many
    simp only [value, Bool.false_eq_true, ite_false] at few many
    omega
  · have many := table.two_le_hidden_of_summand right (line : ZMod 97)
    rw [card_hidden_eq rows fun x => (x, _)] at many
    simp only [value, ite_true] at few many
    omega

/-- **On no recorded split is a table of the pairs, as the experiment has it, right at all the seen
pairs by itself.** The scores may be those of any network or of none, and nothing is asked of their
size or of the hidden pairs.

It fails at one seen pair at least, and may be right at most of them. Of the scores of a network as
a whole, which have a clock and other terms beside the table, it says nothing. -/
theorem recorded_pairTerm_not_right (seed : Fin 10) {scores : ZMod 97 → ZMod 97 → ZMod 97 → ℝ}
    (table : IsPairTerm scores) :
    ∃ pair ∈ recordedSeen seed, ¬ RightOn scores pair.1 pair.2 := by
  obtain ⟨below, few⟩ := few_hidden seed
  exact table.exists_not_right below few

/-- **Whatever the scores, their term `pairs` is not right at all the seen pairs of a recorded
split.** The term is built as the program of the experiment builds it (`pairTerm`), from scores
whose mean over the candidates is zero at every pair, as the program makes it first. -/
theorem recorded_term_not_right (seed : Fin 10) {scores : ZMod 97 → ZMod 97 → ZMod 97 → ℝ}
    (centered : ∀ x c, ∑ q, scores x c q = 0) :
    ∃ pair ∈ recordedSeen seed, ¬ RightOn (pairTerm scores) pair.1 pair.2 :=
  recorded_pairTerm_not_right seed (isPairTerm_pairTerm centered)

/-- **For its price a table lifts the seen answers by little.** On a recorded split, a layer whose
scores are a table of the pairs as the experiment has it lifts the 8,909 seen answers by at most
`1 / 2.94` of what the clock with real weights lifts them by for the same price, and by at most
`1 / 4.17` of what the one with complex weights does. The clock lifts each by `96 / 97`.

It is about the product of the three sizes, and about a layer that writes nothing but the table. -/
theorem recorded_pairTerm_mean (seed : Fin 10) {layer : Layer (ZMod 97)}
    (table : IsPairTerm fun x c q => (layer.scores x c q).re) :
    417 / 100 * (clockLayer (univ : Finset (ZMod 97))).price *
        ∑ pair ∈ recordedSeen seed, layer.lift pair ≤ 96 / 97 * 8909 * layer.price ∧
      294 / 100 * (realClockLayer (ZMod 97)).price *
        ∑ pair ∈ recordedSeen seed, layer.lift pair ≤ 96 / 97 * 8909 * layer.price :=
  recorded_sunk_mean seed table.sum_lift.le

/-! The witnesses: the wave of `PairTerm.lean`, and one unit that writes it. -/

example := recorded_pairTerm_not_right 4 isPairTerm_wave

example := recorded_term_not_right 4 isPairTerm_wave.candidates

/-- One unit whose scores are that wave. -/
noncomputable def waveLayer : Layer (ZMod 97) :=
  .ofUnits (k := Unit) (fun _ x => ZMod.stdAddChar (3 * x)) (fun _ c => ZMod.stdAddChar (5 * c))
    fun _ q => ZMod.stdAddChar (7 * q)

lemma isPairTerm_waveLayer : IsPairTerm fun x c q => (waveLayer.scores x c q).re := by
  convert isPairTerm_wave using 4 with x c q
  rw [waveLayer, Layer.scores_ofUnits, Fintype.sum_unique, AddChar.map_add_eq_mul,
    AddChar.map_add_eq_mul]

example := recorded_pairTerm_mean 4 isPairTerm_waveLayer

example := recorded_sunk_mean 4 isPairTerm_waveLayer.sum_lift.le

end Transformer.TwoBases.TablePrice
