module

public import Transformer.TwoBases.TablePrice.FreeTable
public import Transformer.TwoBases.TablePrice.HiddenLift
public import Transformer.TwoBases.TablePrice.SameScoresNumbers
public import Transformer.TwoBases.TablePrice.Splits

/-!
# The recorded splits: a layer that is silent at the hidden pairs is dearer than the clock

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E and *What is known*: ten runs,
the seeds 0 to 9, each with 500 of the 9,409 pairs `(x, c)` hidden whole. `recordedSeen seed` are
the other 8,909. The lift of an answer is its score less the mean score of the 97 candidates.

* `recorded_card_le`: a layer of product units that leads by `1` at the seen pairs has
  `96 / 97 · 8909 ≤ 9 · price + (the sum of the lifts of the 500 hidden answers)`.
* `recorded_silent_price`: so one that lifts the hidden answers by nothing on the mean, a silent
  one for example, costs more than `1.036` clocks. `recorded_same_scores` has such a layer for less
  than `1.53`.
* `recorded_hidden_lift`: and one that is no dearer than the clock lifts the hidden answers by more
  than `3 / 5` on the mean. The clock lifts each by `96 / 97`.
* `recorded_real_silent_price`: with real weights a layer that is silent at 500 hidden pairs costs
  more than `0.946` clocks with real weights, whichever pairs are hidden, and `recorded_same_scores`
  has one for less than `1.38`. On the recorded splits it costs more than `1.008` of them
  (`recorded_real_dearer` in `RecordedReal.lean`).
* `recorded_freeTable`: with free weights for every pair it is the other way round, and the scores
  of the table are the cheaper ones by more than 2.6 percent.

The layers are of any width and any kind of unit, and the weights are complex if real ones are not
named. The clock with real weights costs `√2` times as much, so the first three theorems do not
order it against a layer with real weights, and `RecordedReal.lean` does.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound
open Transformer.TwoBases.TablePrice.Splits

/-- The pairs that the recorded run of a seed sees. -/
def recordedSeen (seed : Fin 10) : Finset (ZMod 97 × ZMod 97) :=
  (hiddenOf (![rows0, rows1, rows2, rows3, rows4, rows5, rows6, rows7, rows8, rows9] seed))ᶜ

/-- Of each recorded split 500 pairs are hidden, and they are spread out. -/
theorem recorded_spread (seed : Fin 10) :
    #(recordedSeen seed)ᶜ = 500 ∧ IsSpread (recordedSeen seed) (80 : ℕ) := by
  rw [recordedSeen, compl_compl]
  fin_cases seed
  exacts [spread0, spread1, spread2, spread3, spread4, spread5, spread6, spread7, spread8, spread9]

lemma recorded_card (seed : Fin 10) : #(recordedSeen seed) = 8909 := by
  have h := card_add_card_compl (recordedSeen seed)
  rw [(recorded_spread seed).1, Fintype.card_prod, ZMod.card] at h
  omega

variable {seed : Fin 10} {layer : Layer (ZMod 97)}

/-- **What a layer pays on a recorded split for the hidden answers that it does not lift.** -/
theorem recorded_card_le (leads : layer.Leads (recordedSeen seed)) :
    96 / 97 * 8909 ≤ 9 * layer.price + ∑ pair ∈ (recordedSeen seed)ᶜ, layer.lift pair := by
  have h := leads.card_le_of_spread (Nat.cast_nonneg 80) (recorded_spread seed).2
  have root : √(1 + ((80 : ℕ) : ℝ)) = 9 := by
    rw [show (1 + ((80 : ℕ) : ℝ)) = 9 ^ 2 by norm_num]
    exact Real.sqrt_sq (by norm_num)
  rw [root, recorded_card, cast_card_97] at h
  norm_num at h ⊢
  linarith

/-- **On every recorded split a layer that does not lift the hidden answers is dearer than the
clock**, by more than 3.6 percent. It leads by `1` at the seen pairs, and the lifts of the 500
hidden answers sum to nothing or less, as those of a layer that is silent at the hidden pairs do,
whatever its units. Of a layer that lifts the hidden answers and has them lose to a wrong candidate
it says nothing (`WrongWinnerPrice.lean`).

It is about the product of the three sizes, with complex weights, and it says nothing of where
training ends. With real weights the clock costs `√2` times as much, and there
`recorded_real_dearer` in `RecordedReal.lean` has the order. -/
theorem recorded_silent_price (leads : layer.Leads (recordedSeen seed))
    (silent : ∑ pair ∈ (recordedSeen seed)ᶜ, layer.lift pair ≤ 0) :
    1036 / 1000 * (clockLayer (univ : Finset (ZMod 97))).price < layer.price := by
  obtain ⟨-, -, -, root_lt, -⟩ := table_numbers
  have h := recorded_card_le leads
  rw [price_clockLayer, card_univ, cast_card_97]
  linarith

/-- **On every recorded split a layer that is no dearer than the clock lifts the hidden answers**,
by more than `3 / 5` on the mean of the 500 pairs, if it leads by `1` at the seen pairs. Nothing is
asked of its units or of its scores at the hidden pairs. The clock lifts each by `96 / 97`.

It does not say that each hidden answer beats every other candidate, only that the answers together
stand above the mean candidates. It is about least sizes, with complex weights. -/
theorem recorded_hidden_lift (leads : layer.Leads (recordedSeen seed))
    (cheap : layer.price ≤ (clockLayer (univ : Finset (ZMod 97))).price) :
    3 / 5 * 500 < ∑ pair ∈ (recordedSeen seed)ᶜ, layer.lift pair := by
  obtain ⟨-, -, -, root_lt, -⟩ := table_numbers
  have h := recorded_card_le leads
  rw [price_clockLayer, card_univ, cast_card_97] at cheap
  linarith

/-- **The price of the scores of a table on a recorded split, from both sides**: between `1.036` and
`1.53` clocks. The scores are those of `tableLayer`, zero at the 500 hidden pairs. -/
theorem recorded_table_scores (seed : Fin 10) :
    (∀ layer : Layer (ZMod 97),
      (∀ x c q, layer.scores x c q = (tableLayer (recordedSeen seed)).scores x c q) →
        1036 / 1000 * (clockLayer (univ : Finset (ZMod 97))).price < layer.price) ∧
    ∃ layer : Layer (ZMod 97),
      (∀ x c q, layer.scores x c q = (tableLayer (recordedSeen seed)).scores x c q) ∧
        layer.price < 153 / 100 * (clockLayer (univ : Finset (ZMod 97))).price := by
  refine ⟨fun layer same => recorded_silent_price ((leads_tableLayer _).of_scores_eq same)
    (sum_hidden_lift_eq_zero same).le, (recorded_same_scores (recorded_card seed)).1⟩

/-- **With real weights a layer that is silent at the hidden pairs costs more than `0.946` clocks**
with real weights. It leads by `1` at 8,909 seen pairs, whichever they are, and the lifts of the
hidden answers sum to nothing or more. `recorded_same_scores` has such a layer for less than `1.38`
clocks. `RecordedReal.lean` has the better bound `1.008`, which needs the hidden pairs of a recorded
split. -/
theorem recorded_real_silent_price {seen : Finset (ZMod 97 × ZMod 97)} (count : #seen = 8909)
    (leads : layer.Leads seen) (real : layer.IsReal)
    (silent : 0 ≤ ∑ pair ∈ seenᶜ, layer.lift pair) :
    946 / 1000 * (realClockLayer (ZMod 97)).price < layer.price := by
  have all := real.sum_lift_le odd_card
  rw [← sum_add_sum_compl seen] at all
  have lifted : #seen • (1 - 1 / (Fintype.card (ZMod 97) : ℝ)) ≤ ∑ pair ∈ seen, layer.lift pair :=
    card_nsmul_le_sum _ _ _ fun pair member => leads.le_lift member
  rw [count, nsmul_eq_mul, cast_card_97] at lifted
  rw [cast_card_97] at all
  have half : √(97 / 2 : ℝ) < 69643 / 10000 := (Real.sqrt_lt' (by norm_num)).mpr (by norm_num)
  have double : √(2 * 97 : ℝ) < 139284 / 10000 := (Real.sqrt_lt' (by norm_num)).mpr (by norm_num)
  have paid : √(97 / 2 : ℝ) * layer.price ≤ 69643 / 10000 * layer.price :=
    mul_le_mul_of_nonneg_right half.le layer.price_nonneg
  rw [price_realClockLayer odd_card, cast_card_97]
  norm_num at lifted ⊢
  linarith

/-- **With free weights for every pair the recorded split has it the other way round**: the scores
of the table have a nuclear norm more than 2.6 percent below that of every clock that leads by `1`
at some pair. The seen pairs may be any 8,909. -/
theorem recorded_freeTable {seen led : Finset (ZMod 97 × ZMod 97)} (count : #seen = 8909)
    {scores : Matrix (ZMod 97 × ZMod 97) (ZMod 97) ℂ} {clock : ZMod 97 → ℂ}
    (value : ∀ pair q, scores pair q = clock (q - pair.1 - pair.2)) (nonempty : led.Nonempty)
    (leads : MatrixLeads scores led) :
    Transformer.Grokking.FlatSpectrum.nuclearNorm (freeTable seen) <
      974 / 1000 * Transformer.Grokking.FlatSpectrum.nuclearNorm scores := by
  obtain ⟨-, -, root_gt, -, -⟩ := table_numbers
  have table := nuclearNorm_freeTable_le seen
  have least := clock_le_nuclearNorm value nonempty leads
  have root : √(8909 / 97 : ℝ) < 9584 / 1000 := (Real.sqrt_lt' (by norm_num)).mpr (by norm_num)
  rw [count, cast_card_97] at table
  rw [cast_card_97] at least
  push_cast at table
  linarith

/-! The witnesses: the table of the seen pairs, and the clock, which is the table of all pairs. -/

example := recorded_silent_price (leads_tableLayer (recordedSeen 4))
  (sum_hidden_lift_eq_zero fun _ _ _ => rfl).le

example := recorded_hidden_lift (seed := 4) (fun pair _ => leads_clockLayer univ pair (by simp))
  le_rfl

example := recorded_real_silent_price (recorded_card 4) (leads_tableLayer _) (isReal_tableLayer _)
  (sum_hidden_lift_eq_zero fun _ _ _ => rfl).ge

example := recorded_freeTable (recorded_card 4) (scores := freeTable univ)
  (clock := centered (Pi.single 0 1)) (fun pair q => by
    rw [freeTable, Matrix.of_apply, ite_eq_left (mem_univ pair), centered_single, centered_single,
      if_congr sub_sub_eq_zero rfl rfl]) univ_nonempty (matrixLeads_freeTable univ)

end Transformer.TwoBases.TablePrice
