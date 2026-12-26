module

public import Transformer.TwoBases.TablePrice.SunkAnswers

/-!
# The recorded splits: the price of a table whose lifts sum to nothing

Source: `experiments/capri_milli_mixed/README.md`, *What the scores are made of*: "Every term that
is no clock lifts the answers by 0 on the mean over all pairs, so what it gives the seen pairs it
takes from the hidden ones." A layer all of whose scores are such a table, right at the seen pairs
and wrong at the hidden ones, is priced here from both sides, on each of the ten recorded splits.

* `recorded_sunk_price`: it costs more than `4.17` clocks, and more than `2.94` clocks with real
  weights. The layer may have any units, and its weights may be complex.
* `exists_sunk`: some layer with real weights does it for less than `8.01` clocks with real weights,
  the clock and one unit for each hidden pair.

The trained network has a clock besides its table, and the lifts of its scores as a whole need not
sum to nothing. So this prices the table alone and not the network.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound

/-- What a layer that leads by `1` at the seen pairs lifts their answers by in all. -/
lemma Layer.Leads.card_mul_le_sum_lift {G : Type*} [AddCommGroup G] [Fintype G]
    {seen : Finset (G × G)} {layer : Layer G} (leads : layer.Leads seen) :
    #seen * (1 - 1 / (Fintype.card G : ℝ)) ≤ ∑ pair ∈ seen, layer.lift pair := by
  rw [← nsmul_eq_mul]
  exact card_nsmul_le_sum _ _ _ fun pair member => leads.le_lift member

/-- The roots in the prices, in numbers. -/
lemma sunk_numbers : √(5 : ℝ) < 223607 / 100000 ∧ 139283 / 10000 < √(2 * 97 : ℝ) ∧
    √(2 * 97 : ℝ) < 139284 / 10000 ∧ √(1 - 1 / (97 : ℝ)) < 99484 / 100000 :=
  ⟨(Real.sqrt_lt' (by norm_num)).mpr (by norm_num), Real.lt_sqrt_of_sq_lt (by norm_num),
    (Real.sqrt_lt' (by norm_num)).mpr (by norm_num),
    (Real.sqrt_lt' (by norm_num)).mpr (by norm_num)⟩

/-- **On every recorded split a table that takes from the hidden answers what it gives the seen ones
is dearer than four clocks**, and dearer than `2.94` clocks with real weights. The layer leads by
`1` at the seen pairs, and its lifts sum to nothing or less over all 9,409 pairs.

It is about the product of the three sizes, and about a layer whose scores are the table alone. -/
theorem recorded_sunk_price {seed : Fin 10} {layer : Layer (ZMod 97)}
    (leads : layer.Leads (recordedSeen seed)) (sunk : ∑ pair, layer.lift pair ≤ 0) :
    417 / 100 * (clockLayer (univ : Finset (ZMod 97))).price < layer.price ∧
      294 / 100 * (realClockLayer (ZMod 97)).price < layer.price := by
  have few := (abs_le.mp (recorded_sunk_le seed layer)).1
  have all := sum_add_sum_compl (recordedSeen seed) layer.lift
  have lifted := leads.card_mul_le_sum_lift
  rw [recorded_card, cast_card_97] at lifted
  obtain ⟨root, -, double, -⟩ := sunk_numbers
  have paid : √5 * layer.price ≤ 223607 / 100000 * layer.price :=
    mul_le_mul_of_nonneg_right root.le layer.price_nonneg
  obtain ⟨-, -, -, root_lt, -⟩ := table_numbers
  rw [price_clockLayer, card_univ, price_realClockLayer odd_card, cast_card_97]
  norm_num at lifted
  constructor <;> linarith

variable {G : Type*}

/-- A layer with what it writes multiplied by a number. -/
noncomputable def Layer.times (layer : Layer G) (value : ℝ) : Layer G where
  width := layer.width
  left := layer.left
  right := layer.right
  out j q := value * layer.out j q

lemma Layer.scores_times (layer : Layer G) (value : ℝ) (x c q : G) :
    (layer.times value).scores x c q = value * layer.scores x c q := by
  simp only [scores, unitScores, times, mul_sum]
  exact sum_congr rfl fun j _ => by ring

lemma Layer.IsReal.times {layer : Layer G} (real : layer.IsReal) (value : ℝ) :
    (layer.times value).IsReal := fun j x =>
  ⟨(real j x).1, (real j x).2.1, by simp [Layer.times, (real j x).2.2]⟩

variable [AddCommGroup G] [Fintype G]

omit [AddCommGroup G] in
lemma Layer.price_times (layer : Layer G) {value : ℝ} (nonneg : 0 ≤ value) :
    (layer.times value).price = value * layer.price := by
  have unit : ∀ j, size (fun q => (value : ℂ) * layer.out j q) = value * size (layer.out j) :=
    fun j => by
      simp only [size, norm_mul, Complex.norm_real, Real.norm_of_nonneg nonneg, mul_pow, ← mul_sum]
      rw [Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq nonneg]
  rw [price, price, mul_sum]
  refine sum_congr rfl fun j _ => ?_
  exact (congrArg (size (layer.left j) * size (layer.right j) * ·) (unit j)).trans (by ring)

variable [DecidableEq G]

/-- The lift of an answer whose label, less its mean, the scores are a multiple of. -/
lemma Layer.lift_of_scores {layer : Layer G} {pair : G × G} {gain : ℝ}
    (value : ∀ q, layer.scores pair.1 pair.2 q =
      gain * centered (Pi.single (pair.1 + pair.2) 1) q) :
    layer.lift pair = gain * (1 - 1 / (Fintype.card G : ℝ)) := by
  have same : centered (layer.scores pair.1 pair.2) (pair.1 + pair.2) =
      gain * centered (Pi.single (pair.1 + pair.2) 1) (pair.1 + pair.2) := by
    rw [centered, sum_congr rfl fun q _ => value q, ← mul_sum, sum_centered, value]
    simp
  rw [Layer.lift, same, Complex.re_ofReal_mul, re_centered_single, ite_eq_left rfl]

/-- The clock, less `gain` times the table of the hidden pairs. -/
lemma exists_less_table (odd : Odd (Fintype.card G)) (seen : Finset (G × G)) {gain : ℝ}
    (nonneg : 0 ≤ gain) : ∃ layer : Layer G, layer.IsReal ∧ layer.Leads seen ∧
      ∑ pair, layer.lift pair =
        (#seen + (1 - gain) * #seenᶜ) * (1 - 1 / (Fintype.card G : ℝ)) ∧
      layer.price = (Fintype.card G - 1) * √(2 * Fintype.card G : ℝ) +
        gain * (√(1 - 1 / (Fintype.card G : ℝ)) * #seenᶜ) := by
  set layer := (realClockLayer G).less ((tableLayer seenᶜ).times gain)
  have value : ∀ pair : G × G, ∀ q, layer.scores pair.1 pair.2 q =
      ((if pair ∈ seen then 1 else 1 - gain : ℝ) : ℂ) *
        centered (Pi.single (pair.1 + pair.2) 1) q := fun pair q => by
    rw [Layer.scores_less, Layer.scores_times, scores_realClockLayer, scores_tableLayer]
    by_cases member : pair ∈ seen
    · rw [ite_eq_right (by simpa using member), ite_eq_left member]
      push_cast
      ring
    · rw [ite_eq_left (by simpa using member), ite_eq_right member]
      push_cast
      ring
  refine ⟨layer, isReal_realClockLayer.less ((isReal_tableLayer _).times _), ?_, ?_, ?_⟩
  · intro pair member answer wrong
    simp only [value, ite_eq_left member, Complex.re_ofReal_mul, re_centered_single, ite_true,
      ite_eq_right wrong]
    linarith
  · rw [sum_congr rfl fun pair _ => Layer.lift_of_scores (value pair), ← sum_mul,
      ← sum_add_sum_compl seen, sum_congr rfl fun pair member => ite_eq_left member,
      sum_congr rfl fun pair member => ite_eq_right (mem_compl.mp member), sum_const, sum_const,
      nsmul_eq_mul, nsmul_eq_mul]
    ring
  · rw [Layer.price_less, Layer.price_times _ nonneg, price_tableLayer, price_realClockLayer odd]

/-- **A table whose lifts sum to nothing, for less than `8.01` clocks** with real weights: the
clock, and one unit for each of the 500 hidden pairs. The seen pairs may be any 8,909. That no layer
does it for less is not said. -/
theorem exists_sunk {seen : Finset (ZMod 97 × ZMod 97)} (count : #seen = 8909) :
    ∃ layer : Layer (ZMod 97), layer.IsReal ∧ layer.Leads seen ∧ ∑ pair, layer.lift pair = 0 ∧
      layer.price < 801 / 100 * (realClockLayer (ZMod 97)).price := by
  obtain ⟨layer, real, leads, sum, price⟩ :=
    exists_less_table odd_card seen (gain := 9409 / 500) (by norm_num)
  obtain ⟨-, double, -, unit⟩ := sunk_numbers
  rw [card_hidden, count, cast_card_97] at sum price
  refine ⟨layer, real, leads, sum.trans (by norm_num), ?_⟩
  rw [price, price_realClockLayer odd_card, cast_card_97]
  push_cast
  linarith

/-! The witness: that table on the split of seed 4. -/

example : ∃ layer : Layer (ZMod 97), layer.IsReal ∧ layer.Leads (recordedSeen 4) ∧
    294 / 100 * (realClockLayer (ZMod 97)).price < layer.price ∧
      layer.price < 801 / 100 * (realClockLayer (ZMod 97)).price := by
  obtain ⟨layer, real, leads, sum, less⟩ := exists_sunk (recorded_card 4)
  exact ⟨layer, real, leads, (recorded_sunk_price leads sum.le).2, less⟩

end Transformer.TwoBases.TablePrice
