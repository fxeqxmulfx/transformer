module

public import Transformer.TwoBases.TablePrice.NearWeights
public import Transformer.TwoBases.TablePrice.RealBound
public import Transformer.TwoBases.TablePrice.RealRoom
public import Transformer.TwoBases.TablePrice.Recorded
public import Transformer.TwoBases.TablePrice.SplitFaint
public import Transformer.TwoBases.TablePrice.Splits.Weights

/-!
# With real weights too a layer that is silent at the hidden pairs is dearer than the clock

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E: "The clock wins because it is
cheaper: at the same size of the weights it gives every pair a larger margin than a table of 9,409
entries can." The networks of the experiment have real weights. `Recorded.lean` orders the clock and
the layers that do not lift the hidden answers for complex weights, with the weight `1` at a seen
pair and `-1` at a hidden one. Its bound for a unit is the one for complex weights, while the clock
costs `√2` times as much with real ones, so it does not order them there. Here a hidden pair has the
weight `-9 / 20`. The seen pairs have weights between `0.8` and `1.4` such that all lines sum to
the same (`SplitWeights.lean`). A real unit gets at most `6.539` times its sizes out of them
(`RealBound.lean`, `RealRoom.lean`), and anything below `6.594` puts a silent layer above the clock.
That `6.539` is the best factor is not said, so `1.008` need not be the best bound.

* `recorded_real_card_le`: a layer with real weights that leads by `1` at the seen pairs has
  `96 / 97 · 8909 ≤ 6.54 · price + 9 / 20 · (the sum of the lifts of the 500 hidden answers)`.
* `recorded_real_dearer`: so if it lifts the hidden answers by nothing on the mean, it costs more
  than `1.008` clocks with real weights.
* `recorded_real_hidden_lift`: and if it is no dearer than that clock, it lifts the hidden answers
  by more than `0.32` on the mean. The clock lifts each by `96 / 97`.
* `recorded_real_least`: whatever it does at the hidden pairs, it costs more than `0.988` clocks.

This is the order by the product of the three sizes and against layers that do not lift the hidden
answers on the mean. By the plain weight decay the order is open, and so it is against layers with a
wrong winner at each hidden pair (`WrongWinnerPrice.lean`).
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound
open Transformer.TwoBases.TablePrice.Splits

/-- Each recorded split has weights that the kernel has checked. -/
lemma exists_weights (seed : Fin 10) : ∃ (rows share : ℕ) (lists : Lists),
    recordedSeen seed = (hiddenOf rows)ᶜ ∧ share ≤ 2560 ∧ Certified rows lists share := by
  fin_cases seed
  exacts [⟨rows0, _, _, rfl, by norm_num, certified0⟩, ⟨rows1, _, _, rfl, by norm_num, certified1⟩,
    ⟨rows2, _, _, rfl, by norm_num, certified2⟩, ⟨rows3, _, _, rfl, by norm_num, certified3⟩,
    ⟨rows4, _, _, rfl, by norm_num, certified4⟩, ⟨rows5, _, _, rfl, by norm_num, certified5⟩,
    ⟨rows6, _, _, rfl, by norm_num, certified6⟩, ⟨rows7, _, _, rfl, by norm_num, certified7⟩,
    ⟨rows8, _, _, rfl, by norm_num, certified8⟩, ⟨rows9, _, _, rfl, by norm_num, certified9⟩]

variable {seed : Fin 10} {layer : Layer (ZMod 97)}

/-- The bound for the weights of any split that the kernel has checked. -/
lemma Certified.card_le {rows share : ℕ} {lists : Lists} (certified : Certified rows lists share)
    (few : share ≤ 2560) {seen : Finset (ZMod 97 × ZMod 97)} (split : seen = (hiddenOf rows)ᶜ)
    (count : #seenᶜ = 500) (leads : layer.Leads seen) (real : layer.IsReal) :
    96 / 97 * 8909 ≤ 654 / 100 * layer.price + 9 / 20 * ∑ pair ∈ seenᶜ, layer.lift pair := by
  have : Nontrivial (ZMod 97) := ⟨0, 1, by decide⟩
  have balanced := isBalanced_extraWeight certified
  obtain ⟨-, -, root_gt, root_lt, -⟩ := table_numbers
  have total : ∑ pair, (8684 / 9409 - extraWeight rows lists pair) = 8684 := by
    have none : ∑ pair, extraWeight rows lists pair = 0 := by
      rw [Fintype.sum_prod_type]
      exact sum_eq_zero fun x _ => balanced.2.1 x
    rw [sum_sub_distrib, none, sum_const, card_univ, Fintype.card_prod, ZMod.card, nsmul_eq_mul]
    norm_num
  have units : ∑ pair, (8684 / 9409 - extraWeight rows lists pair) * layer.lift pair ≤
      6.539 * layer.price := by
    rw [← sum_re_weighedPairing, Layer.price, mul_sum]
    exact sum_le_sum fun j _ => re_pairing_real_le odd_card balanced
      (isFaint_extraWeight certified few) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
      (by rw [cast_card_97]; norm_num) (by norm_num) (by rw [cast_card_97]; exact hasRoom_recorded)
      (fun x => (real j x).1) (fun c => (real j c).2.1) (layer.out j)
  have near := leads.weight_le_price_add (sunk := 9 / 20) (error := 1 / 50000) (by norm_num)
    (fun pair member => weight_seen certified split member)
    (fun pair outside => weight_hidden certified split outside) units
  have hidden := sum_lift_mem_le layer seenᶜ
  rw [cast_card_97] at near hidden
  rw [total, count] at near
  have price_nonneg := layer.price_nonneg
  have first := mul_le_mul_of_nonneg_right root_lt.le price_nonneg
  norm_num at near
  linarith

/-- **What a layer with real weights pays on a recorded split for the hidden answers that it does
not lift.** The layer leads every wrong candidate by `1` at the seen pairs. Of its units only real
weights are asked, and of its scores at the hidden pairs nothing. -/
theorem recorded_real_card_le (leads : layer.Leads (recordedSeen seed)) (real : layer.IsReal) :
    96 / 97 * 8909 ≤
      654 / 100 * layer.price + 9 / 20 * ∑ pair ∈ (recordedSeen seed)ᶜ, layer.lift pair := by
  obtain ⟨rows, share, lists, split, few, certified⟩ := exists_weights seed
  exact certified.card_le few split (recorded_spread seed).1 leads real

/-- The price of the clock with real weights, in numbers. -/
lemma price_realClock_lt : (realClockLayer (ZMod 97)).price < 133713 / 100 := by
  have double : √(2 * 97 : ℝ) < 139284 / 10000 := (Real.sqrt_lt' (by norm_num)).mpr (by norm_num)
  rw [price_realClockLayer odd_card, cast_card_97]
  linarith

/-- **On every recorded split a layer with real weights that does not lift the hidden answers is
dearer than the clock with real weights**, by more than 0.8 percent. It leads by `1` at the seen
pairs, and the lifts of the 500 hidden answers sum to nothing or less, as those of a layer that is
silent at the hidden pairs do.

It is about the product of the three sizes (`Layer.price`), not about the plain weight decay, and it
says nothing of where training ends. A layer may have a wrong winner at each hidden pair and still
lift its answers, and of such a layer it says nothing (`WrongWinnerPrice.lean`). -/
theorem recorded_real_dearer (leads : layer.Leads (recordedSeen seed)) (real : layer.IsReal)
    (sunk : ∑ pair ∈ (recordedSeen seed)ᶜ, layer.lift pair ≤ 0) :
    1008 / 1000 * (realClockLayer (ZMod 97)).price < layer.price := by
  linarith [recorded_real_card_le leads real, price_realClock_lt]

/-- **On every recorded split a layer with real weights that is no dearer than the clock lifts the
hidden answers**, by more than `0.32` on the mean of the 500 pairs, if it leads by `1` at the seen
ones. The clock lifts each by `96 / 97`. It does not say that each hidden answer beats every other
candidate, only that the answers together stand above the mean candidates. -/
theorem recorded_real_hidden_lift (leads : layer.Leads (recordedSeen seed)) (real : layer.IsReal)
    (cheap : layer.price ≤ (realClockLayer (ZMod 97)).price) :
    32 / 100 * 500 < ∑ pair ∈ (recordedSeen seed)ᶜ, layer.lift pair := by
  linarith [recorded_real_card_le leads real, price_realClock_lt]

/-- The lifts of the seen answers, and of all, for any 8,909 seen pairs. -/
lemma sum_hidden_lift_real_le {seen : Finset (ZMod 97 × ZMod 97)} (count : #seen = 8909)
    (leads : layer.Leads seen) (real : layer.IsReal) :
    96 / 97 * 8909 + ∑ pair ∈ seenᶜ, layer.lift pair ≤ 69643 / 10000 * layer.price := by
  have all := real.sum_lift_le odd_card
  rw [← sum_add_sum_compl seen] at all
  have lifted : #seen • (1 - 1 / (Fintype.card (ZMod 97) : ℝ)) ≤ ∑ pair ∈ seen, layer.lift pair :=
    card_nsmul_le_sum _ _ _ fun pair member => leads.le_lift member
  rw [count, nsmul_eq_mul, cast_card_97] at lifted
  rw [cast_card_97] at all
  have half : √(97 / 2 : ℝ) < 69643 / 10000 := (Real.sqrt_lt' (by norm_num)).mpr (by norm_num)
  have paid : √(97 / 2 : ℝ) * layer.price ≤ 69643 / 10000 * layer.price :=
    mul_le_mul_of_nonneg_right half.le layer.price_nonneg
  norm_num at lifted
  linarith

/-- **Leading at the seen pairs alone costs almost a clock**: more than `0.988` clocks with real
weights, whatever the layer does at the hidden pairs. Whether some layer does it for less than one
clock is not said. -/
theorem recorded_real_least (leads : layer.Leads (recordedSeen seed)) (real : layer.IsReal) :
    988 / 1000 * (realClockLayer (ZMod 97)).price < layer.price := by
  linarith [recorded_real_card_le leads real, price_realClock_lt,
    sum_hidden_lift_real_le (recorded_card seed) leads real]

/-- **The price of the scores of a table on a recorded split with real weights, from both sides**:
between `1.008` and `1.38` clocks. The scores are those of `tableLayer`, zero at the 500 hidden
pairs. -/
theorem recorded_real_table_scores (seed : Fin 10) :
    (∀ layer : Layer (ZMod 97), layer.IsReal →
      (∀ x c q, layer.scores x c q = (tableLayer (recordedSeen seed)).scores x c q) →
        1008 / 1000 * (realClockLayer (ZMod 97)).price < layer.price) ∧
    ∃ layer : Layer (ZMod 97), layer.IsReal ∧
      (∀ x c q, layer.scores x c q = (tableLayer (recordedSeen seed)).scores x c q) ∧
        layer.price < 138 / 100 * (realClockLayer (ZMod 97)).price :=
  ⟨fun _ real same => recorded_real_dearer ((leads_tableLayer _).of_scores_eq same) real
    (sum_hidden_lift_eq_zero same).le, (recorded_same_scores (recorded_card seed)).2⟩

/-! The witnesses: the table of the seen pairs, and the clock with real weights. -/

example := recorded_real_dearer (leads_tableLayer (recordedSeen 4)) (isReal_tableLayer _)
  (sum_hidden_lift_eq_zero fun _ _ _ => rfl).le

example := recorded_real_hidden_lift (leads_realClockLayer (recordedSeen 4)) isReal_realClockLayer
  le_rfl

example := recorded_real_least (leads_realClockLayer (recordedSeen 4)) isReal_realClockLayer

end Transformer.TwoBases.TablePrice
