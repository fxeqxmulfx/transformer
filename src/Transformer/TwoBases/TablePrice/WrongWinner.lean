module

public import Transformer.TwoBases.TablePrice.SunkPrice

/-!
# A wrong winner at every hidden pair, for little

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E. An answer may lose to one wrong
candidate and still stand far above the mean candidate, so its lift does not say who wins. If one
wrong candidate wins at all hidden pairs, one unit for each `x` raises it at all of them with this
`x`. That is cheaper than the units of `SameScores.lean`, which silence the hidden pairs one by one.

* `raiseLayer hidden first second`: raises the candidate `first` at the hidden pairs, and `second`
  at those where `first` is the answer.
* `exists_wrong_winner`: some layer with real weights leads by `1` at the seen pairs, and at each
  hidden pair a wrong candidate leads by `lead`, while the answer is lifted all the same.
* `wrong_winner_price`: with 500 pairs hidden and a tie at each, for less than `1.17` clocks.

So `RecordedReal.lean`, which is about lifts, does not say that being wrong is dearer than the clock
when it means that another candidate wins. Whether it is, is open.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]

/-- The candidate that is raised at a pair with this answer: `first`, or `second` if `first` is
right. -/
def raised (first second answer : G) : G := if answer = first then second else first

/-- One at the hidden pairs whose answer is `first`, or is not, as `right` says, and zero at all
others. -/
def isRaised (hidden : Finset (G × G)) (first : G) (right : Bool) (x c : G) : ℝ :=
  if (x, c) ∈ hidden ∧ decide (x + c = first) = right then 1 else 0

/-- Two units for each `x`, which raise a wrong candidate at the hidden pairs with this `x`. They
write its label turned round, for `Layer.less` takes them away. -/
noncomputable def raiseLayer (hidden : Finset (G × G)) (first second : G) : Layer G :=
  .ofUnits (k := G × Bool) (fun unit => Pi.single unit.1 1)
    (fun unit c => (isRaised hidden first unit.2 unit.1 c : ℂ))
    fun unit q => -(Pi.single (if unit.2 = true then second else first) 1 : G → ℂ) q

lemma scores_raiseLayer (hidden : Finset (G × G)) (first second x c q : G) :
    (raiseLayer hidden first second).scores x c q =
      if (x, c) ∈ hidden then -(if q = raised first second (x + c) then 1 else 0) else 0 := by
  rw [raiseLayer, Layer.scores_ofUnits, Fintype.sum_prod_type,
    Fintype.sum_eq_single x fun other different => by simp [Ne.symm different]]
  by_cases member : (x, c) ∈ hidden <;> by_cases right : x + c = first <;>
    simp [isRaised, raised, member, right, Pi.single_apply]

lemma isReal_raiseLayer (hidden : Finset (G × G)) (first second : G) :
    (raiseLayer hidden first second).IsReal := fun j y => by
  have single : ∀ x y : G, ((Pi.single x 1 : G → ℂ) y).im = 0 := fun x y => by
    rw [Pi.single_apply]
    split_ifs <;> simp
  exact ⟨single _ y, Complex.ofReal_im _, by
    simp only [raiseLayer, Layer.ofUnits, Complex.neg_im, single, neg_zero]⟩

/-- **What the units cost**: a root for each `x`, and little for the few pairs whose answer is
`first`. -/
lemma price_raiseLayer_le (hidden : Finset (G × G)) (first second : G) :
    (raiseLayer hidden first second).price ≤ √(Fintype.card G * #hidden : ℝ) +
      #{pair ∈ hidden | pair.1 + pair.2 = first} := by
  have square : ∀ right x c, ‖(isRaised hidden first right x c : ℂ)‖ ^ 2 =
      isRaised hidden first right x c := fun right x c => by
    rw [Complex.norm_real, Real.norm_eq_abs, sq_abs, isRaised]
    split_ifs <;> norm_num
  have count : ∀ right, ∑ x, ∑ c, isRaised hidden first right x c =
      #{pair ∈ hidden | decide (pair.1 + pair.2 = first) = right} := fun right => by
    rw [← Fintype.sum_prod_type' (isRaised hidden first right)]
    simp only [isRaised, sum_boole]
    congr 2
    ext pair
    simp
  have row : ∀ right x, ∑ c, isRaised hidden first right x c =
      (#{c | (x, c) ∈ hidden ∧ decide (x + c = first) = right} : ℝ) := fun right x => by
    simp only [isRaised, sum_boole]
  have written : ∀ q : G, size (fun y => -(Pi.single q 1 : G → ℂ) y) = 1 := fun q => by
    rw [← size_single q]
    simp only [size, norm_neg]
  have price : (raiseLayer hidden first second).price =
      ∑ x, √(∑ c, isRaised hidden first false x c) +
        ∑ x, √(∑ c, isRaised hidden first true x c) := by
    rw [raiseLayer, Layer.price_ofUnits, Fintype.sum_prod_type, ← sum_add_distrib]
    refine sum_congr rfl fun x _ => ?_
    simp only [Fintype.sum_bool, size_single, written, one_mul, mul_one]
    simp only [size, square]
    ring
  rw [price]
  refine add_le_add ?_ ?_
  · have h := Real.sum_sqrt_mul_sqrt_le (univ : Finset G) (f := fun _ => (1 : ℝ))
      (g := fun x => ∑ c, isRaised hidden first false x c) (fun _ => zero_le_one)
        fun x => by rw [row]; exact Nat.cast_nonneg _
    simp only [Real.sqrt_one, one_mul, count, sum_const, card_univ, nsmul_eq_mul, mul_one] at h
    rw [← Real.sqrt_mul (Nat.cast_nonneg _)] at h
    refine h.trans (Real.sqrt_le_sqrt (mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _)))
    exact_mod_cast card_filter_le _ _
  · have whole := count true
    simp only [decide_eq_true_eq] at whole
    rw [← whole]
    refine sum_le_sum fun x _ => ?_
    rw [row, Real.sqrt_le_self_iff]
    exact_mod_cast Nat.eq_zero_or_pos _

/-- Some candidate is the answer of few hidden pairs. -/
lemma exists_few_hidden (hidden : Finset (G × G)) {most : ℕ}
    (small : #hidden < Fintype.card G * (most + 1)) :
    ∃ first : G, #{pair ∈ hidden | pair.1 + pair.2 = first} ≤ most := by
  by_contra! many
  have h := card_nsmul_le_sum (univ : Finset G)
    (fun first => #{pair ∈ hidden | pair.1 + pair.2 = first}) (most + 1) fun first _ => many first
  rw [← card_eq_sum_card_fiberwise fun _ _ => mem_coe.mpr (mem_univ _), card_univ,
    smul_eq_mul] at h
  omega

/-- **A wrong winner at each hidden pair**, for a root of the hidden pairs more than the clock. The
layer leads by `1` at the seen pairs, and at each hidden pair a wrong candidate leads the answer by
`lead`. The answer stands above the mean candidate by `1 - (2 + lead) / |G|` all the same. -/
theorem exists_wrong_winner [Nontrivial G] (seen : Finset (G × G))
    {most : ℕ} (small : #seenᶜ < Fintype.card G * (most + 1)) {lead : ℝ} (nonneg : 0 ≤ lead) :
    ∃ layer : Layer G, layer.IsReal ∧ layer.Leads seen ∧
      (∀ pair ∉ seen, ∃ wrong ≠ pair.1 + pair.2,
        (layer.scores pair.1 pair.2 (pair.1 + pair.2)).re + lead =
          (layer.scores pair.1 pair.2 wrong).re) ∧
      (∀ pair ∉ seen, layer.lift pair = 1 - (2 + lead) / Fintype.card G) ∧
      layer.price ≤ (realClockLayer G).price +
        (1 + lead) * (√(Fintype.card G * #seenᶜ : ℝ) + most) := by
  obtain ⟨first, few⟩ := exists_few_hidden seenᶜ small
  obtain ⟨second, other⟩ := exists_ne first
  have wrong : ∀ answer, raised first second answer ≠ answer := fun answer => by
    rw [raised]
    split_ifs with same
    · rw [same]
      exact other
    · exact Ne.symm same
  set layer := (realClockLayer G).less ((raiseLayer seenᶜ first second).times (1 + lead))
  have value : ∀ (pair : G × G) q, layer.scores pair.1 pair.2 q =
      centered (Pi.single (pair.1 + pair.2) 1) q + if pair ∈ seen then 0 else
        ((1 + lead : ℝ) : ℂ) * if q = raised first second (pair.1 + pair.2) then 1 else 0 :=
    fun pair q => by
      rw [Layer.scores_less, Layer.scores_times, scores_realClockLayer, scores_raiseLayer]
      by_cases member : pair ∈ seen <;> simp [member]
  refine ⟨layer, isReal_realClockLayer.less ((isReal_raiseLayer _ _ _).times _), ?_, ?_, ?_, ?_⟩
  · intro pair member answer wrong
    simp only [value, ite_eq_left member, add_zero, re_centered_single, ite_true,
      ite_eq_right wrong]
    linarith
  · refine fun pair outside => ⟨raised first second (pair.1 + pair.2), wrong _, ?_⟩
    simp only [value, ite_eq_right outside, Complex.add_re, re_centered_single, ite_true,
      ite_eq_right (wrong _), ite_eq_right (wrong _).symm, mul_zero, mul_one, Complex.zero_re,
      Complex.ofReal_re]
    ring
  · intro pair outside
    have total : ∑ q, layer.scores pair.1 pair.2 q = ((1 + lead : ℝ) : ℂ) := by
      simp only [value, ite_eq_right outside, sum_add_distrib, sum_centered, ← mul_sum,
        sum_ite_eq', mem_univ, ite_true, zero_add, mul_one]
    rw [Layer.lift, centered, total, value, ite_eq_right outside,
      ite_eq_right (wrong _).symm, mul_zero, add_zero, Complex.sub_re, re_centered_single,
      ite_eq_left rfl, ← Complex.ofReal_natCast, ← Complex.ofReal_div, Complex.ofReal_re]
    ring
  · rw [Layer.price_less, Layer.price_times _ (by linarith)]
    exact add_le_add le_rfl (mul_le_mul_of_nonneg_left ((price_raiseLayer_le _ _ _).trans
      (add_le_add le_rfl (by exact_mod_cast few))) (by linarith))

/-- What the wrong winners cost, against the clock with real weights. -/
lemma raise_numbers : √(97 * 500 : ℝ) + 5 < 17 / 100 * (realClockLayer (ZMod 97)).price := by
  obtain ⟨-, double, -, -⟩ := sunk_numbers
  have root : √(97 * 500 : ℝ) < 22023 / 100 := (Real.sqrt_lt' (by norm_num)).mpr (by norm_num)
  rw [price_realClockLayer odd_card, cast_card_97]
  linarith

/-- **Being wrong is cheap when it means that a wrong candidate wins.** Any 500 of the 9,409 pairs
are hidden. A layer with real weights leads by `1` at the seen pairs and has a wrong candidate
`lead` above the answer at each hidden pair. With a tie, `lead = 0`, it costs less than `1.17`
clocks with real weights, and with `lead = 1` less than `1.34`. That it costs more than one clock is
not said. -/
theorem wrong_winner_price {seen : Finset (ZMod 97 × ZMod 97)} (count : #seen = 8909) {lead : ℝ}
    (nonneg : 0 ≤ lead) : ∃ layer : Layer (ZMod 97), layer.IsReal ∧ layer.Leads seen ∧
      (∀ pair ∉ seen, ∃ wrong ≠ pair.1 + pair.2,
        (layer.scores pair.1 pair.2 (pair.1 + pair.2)).re + lead =
          (layer.scores pair.1 pair.2 wrong).re) ∧
      layer.price < (1 + 17 / 100 * (1 + lead)) * (realClockLayer (ZMod 97)).price := by
  have : Nontrivial (ZMod 97) := ⟨0, 1, by decide⟩
  have hidden : #seenᶜ = 500 := by
    rw [card_compl, count, Fintype.card_prod, ZMod.card]
  obtain ⟨layer, real, leads, wrong, -, price⟩ := exists_wrong_winner seen (most := 5)
    (by rw [hidden, ZMod.card]; norm_num) nonneg
  have scaled := mul_lt_mul_of_pos_left raise_numbers (show 0 < 1 + lead by linarith)
  rw [hidden, cast_card_97] at price
  exact ⟨layer, real, leads, wrong, price.trans_lt ((add_lt_add_right scaled _).trans_eq (by ring))⟩

/-! The witness: the split of seed 4, with a wrong candidate that leads by `1`. -/

example := wrong_winner_price (recorded_card 4) zero_le_one

end Transformer.TwoBases.TablePrice
