module

public import Transformer.TwoBases.TablePrice.LayerMix
public import Transformer.TwoBases.TablePrice.NearWeights
public import Transformer.TwoBases.TablePrice.PairWeightsLimit

/-!
# Weights on the pairs alone do not settle the price of a wrong winner

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E. Does a layer with real weights
that leads by `1` at the seen pairs and has a wrong winner at every hidden one cost more than the
clock? `WrongWinnerPrice.lean` leaves it open. The lower bounds of this folder for real weights give
each pair a weight, so they know of a layer only its lifts, and lifts do not say who wins.

* `exists_wrong_winner_lift`: some layer with real weights leads by `1` at the seen pairs, has a
  wrong winner at every hidden pair and lifts the answers as the clock does, or the hidden ones by
  less. One unit for each hidden pair raises a wrong candidate and lowers another one as much.
* `pair_weights_miss_wrong_winners`: so whatever the weights are, what they prove for some layer
  with a wrong winner at every hidden pair is less than one clock.

Weights on the leads over single wrong candidates are not covered.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]

/-- One unit for each pair of a set, which writes a given function there. -/
noncomputable def pairLayer (some : Finset (G × G)) (written : G × G → G → ℂ) : Layer G :=
  .ofUnits (k := G × G) (fun pair => Pi.single pair.1 1) (fun pair => Pi.single pair.2 1)
    fun pair q => if pair ∈ some then written pair q else 0

omit [AddCommGroup G] in
lemma scores_pairLayer (some : Finset (G × G)) (written : G × G → G → ℂ) (x c q : G) :
    (pairLayer some written).scores x c q = if (x, c) ∈ some then written (x, c) q else 0 := by
  rw [pairLayer, Layer.scores_ofUnits, Fintype.sum_prod_type,
    Fintype.sum_eq_single x fun other different => by simp [Ne.symm different],
    Fintype.sum_eq_single c fun other different => by simp [Ne.symm different]]
  simp

omit [AddCommGroup G] in
lemma isReal_pairLayer (some : Finset (G × G)) {written : G × G → G → ℂ}
    (real : ∀ pair q, (written pair q).im = 0) : (pairLayer some written).IsReal := fun j y => by
  have single : ∀ x y : G, ((Pi.single x 1 : G → ℂ) y).im = 0 := fun x y => by
    rw [Pi.single_apply]
    split_ifs <;> simp
  refine ⟨single _ y, single _ y, ?_⟩
  simp only [pairLayer, Layer.ofUnits]
  split_ifs
  exacts [real _ y, rfl]

omit [DecidableEq G] in
/-- On a group of odd order no element but zero is its own opposite. -/
lemma add_ne_sub_of_odd (odd : Odd (Fintype.card G)) {step : G} (step_ne : step ≠ 0) (answer : G) :
    answer + step ≠ answer - step := fun same => step_ne <| by
  obtain ⟨half, half_eq⟩ := odd
  have double : (2 : ℕ) • step = 0 := by
    rw [two_nsmul, ← add_eq_zero_iff_eq_neg.mpr (add_left_cancel (same.trans (sub_eq_add_neg _ _)))]
  have all : (2 * half + 1) • step = 0 := by rw [← half_eq, card_nsmul_eq_zero]
  rwa [add_nsmul, mul_comm, mul_nsmul, one_nsmul, ← mul_nsmul, mul_comm, mul_nsmul, double,
    nsmul_zero, zero_add] at all

/-- **A wrong winner at each hidden pair, and lifts as those of the clock.** The layer has real
weights and leads by `1` at the seen pairs. It lifts each seen answer by `1 - 1 / |G|`, as the
clock that leads by `1` does, and each hidden one by the part `1 - less` of it. At each hidden pair
a wrong candidate wins all the same, by `1 + less`. The price is not computed. -/
theorem exists_wrong_winner_lift [Nontrivial G] (odd : Odd (Fintype.card G))
    (seen : Finset (G × G)) (less : ℝ) : ∃ layer : Layer G, layer.IsReal ∧ layer.Leads seen ∧
      (∀ pair ∉ seen, ∃ wrong ≠ pair.1 + pair.2,
        (layer.scores pair.1 pair.2 (pair.1 + pair.2)).re + (1 + less) =
          (layer.scores pair.1 pair.2 wrong).re) ∧
      ∀ pair, layer.lift pair =
        (if pair ∈ seen then 1 else 1 - less) * (1 - 1 / (Fintype.card G : ℝ)) := by
  obtain ⟨step, step_ne⟩ := exists_ne (0 : G)
  set raise : G → G → ℝ := fun answer q =>
    2 * ((if q = answer + step then 1 else 0) - if q = answer - step then 1 else 0) with raise_def
  have none : ∀ answer, ∑ q, raise answer q = 0 := fun answer => by
    simp [raise, ← mul_sum, sum_sub_distrib]
  have at_answer : ∀ answer, raise answer answer = 0 := fun answer => by
    simp [raise, step_ne, eq_comm (a := answer)]
  have at_wrong : ∀ answer, raise answer (answer + step) = 2 := fun answer => by
    simp [raise, add_ne_sub_of_odd odd step_ne answer]
  set layer := (realClockLayer G).less (pairLayer seenᶜ fun pair q =>
    ((less * (centered (Pi.single (pair.1 + pair.2) 1) q).re - raise (pair.1 + pair.2) q : ℝ) : ℂ))
  have label : ∀ answer q : G, (centered (Pi.single answer 1) q : ℂ) =
      ((centered (Pi.single answer 1) q).re : ℂ) := fun answer q => by
    rw [centered_single]
    split_ifs <;> apply Complex.ext <;> simp
  have value : ∀ (pair : G × G) q, layer.scores pair.1 pair.2 q =
      (((if pair ∈ seen then 1 else 1 - less) * (centered (Pi.single (pair.1 + pair.2) 1) q).re +
        if pair ∈ seen then 0 else raise (pair.1 + pair.2) q : ℝ) : ℂ) := fun pair q => by
    rw [Layer.scores_less, scores_realClockLayer, scores_pairLayer, label]
    by_cases member : pair ∈ seen
    · simp [member]
    · simp [member]
      ring
  refine ⟨layer, isReal_realClockLayer.less (isReal_pairLayer _ fun _ _ => Complex.ofReal_im _),
    fun pair member answer wrong => ?_, fun pair outside => ⟨pair.1 + pair.2 + step, by simpa, ?_⟩,
      fun pair => ?_⟩
  · simp only [value, member, ite_true, Complex.ofReal_re, re_centered_single, ite_eq_right wrong]
    linarith
  · simp only [value, outside, ite_false, Complex.ofReal_re, re_centered_single, ite_true,
      add_eq_left, step_ne, at_answer, at_wrong]
    ring
  · have mean : ∑ q, (layer.scores pair.1 pair.2 q).re = 0 := by
      have centre : ∑ q, (centered (Pi.single (pair.1 + pair.2) 1 : G → ℂ) q).re = 0 := by
        rw [← Complex.re_sum, sum_centered, Complex.zero_re]
      simp only [value, Complex.ofReal_re, sum_add_distrib, ← mul_sum, centre, mul_zero, zero_add]
      split_ifs
      exacts [sum_const_zero, none _]
    rw [Layer.lift, centered, Complex.sub_re, Complex.div_natCast_re, Complex.re_sum, mean, value,
      Complex.ofReal_re, re_centered_single, ite_eq_left rfl, at_answer]
    split_ifs <;> ring

/-- **No weights on the pairs prove one clock for a wrong winner at every hidden pair**, with real
units, on a group of odd order and when some pair is hidden. Let no real unit get more than `bound`
times its sizes out of the weighed pairs, whatever the weights are. For a layer they prove the price
`(the weighed sum of its lifts) / bound`. For some layer with real weights that leads by `1` at the
seen pairs and has a wrong winner at every hidden pair this is less than one clock.

It is a limit of the method: no layer is said to cost less than the clock. -/
theorem pair_weights_miss_wrong_winners [Nontrivial G] (odd : Odd (Fintype.card G))
    {seen : Finset (G × G)} {hidden : G × G} (outside : hidden ∉ seen) {weight : G × G → ℝ}
    {bound : ℝ} (positive : 0 < bound)
    (units : ∀ left right out : G → ℂ, (∀ x, (left x).im = 0) → (∀ x, (right x).im = 0) →
      (∀ x, (out x).im = 0) → (weighedPairing weight left right (centered out)).re ≤
        bound * (size left * size right * size out)) :
    ∃ layer : Layer G, layer.IsReal ∧ layer.Leads seen ∧
      (∀ pair ∉ seen, ∃ wrong, (layer.scores pair.1 pair.2 (pair.1 + pair.2)).re <
        (layer.scores pair.1 pair.2 wrong).re) ∧
      ∑ pair, weight pair * layer.lift pair < bound * (realClockLayer G).price := by
  have card_gt : (1 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.one_lt_card
  have least : 0 < 1 - 1 / (Fintype.card G : ℝ) := by
    rw [sub_pos, div_lt_one (by linarith)]
    exact card_gt
  by_cases uneven : ∃ first second, weight first ≠ weight second
  · obtain ⟨first, second, different⟩ := uneven
    obtain ⟨layer, real, leads, wrong, lift⟩ := exists_wrong_winner_lift odd seen 0
    refine ⟨layer, real, leads, fun pair away => ?_, ?_⟩
    · obtain ⟨candidate, -, value⟩ := wrong pair away
      exact ⟨candidate, by linarith⟩
    · have h := pair_weights_below_clock odd units different
      rw [mul_sum] at h
      refine (sum_congr rfl fun pair _ => ?_).trans_lt h
      rw [lift]
      split_ifs <;> ring
  · push Not at uneven
    obtain ⟨layer, real, leads, wrong, lift⟩ := exists_wrong_winner_lift odd seen 1
    refine ⟨layer, real, leads, fun pair away => ?_, ?_⟩
    · obtain ⟨candidate, -, value⟩ := wrong pair away
      exact ⟨candidate, by linarith⟩
    · have whole : weight hidden * ((Fintype.card G : ℝ) ^ 2 * (1 * (1 - 1 / Fintype.card G))) ≤
          bound * (realClockLayer G).price := by
        rw [← Layer.sum_lift_of_scores (layer := realClockLayer G) fun x c q => by
          rw [scores_realClockLayer, Complex.ofReal_one, one_mul], mul_sum,
          sum_congr rfl fun pair _ => by rw [uneven hidden pair], ← sum_re_weighedPairing,
          Layer.price, mul_sum]
        exact sum_le_sum fun j _ => units _ _ _ (fun x => (isReal_realClockLayer j x).1)
          (fun x => (isReal_realClockLayer j x).2.1) fun x => (isReal_realClockLayer j x).2.2
      have fewer : (#seen : ℝ) < (Fintype.card G : ℝ) ^ 2 := by
        have h := card_lt_univ_of_notMem outside
        rw [Fintype.card_prod] at h
        rw [sq]
        exact_mod_cast h
      have clock_pos : 0 < bound * (realClockLayer G).price := by
        rw [price_realClockLayer odd]
        exact mul_pos positive (mul_pos (sub_pos.mpr card_gt) (Real.sqrt_pos.mpr (by linarith)))
      have total : ∑ pair, weight pair * layer.lift pair =
          weight hidden * (#seen * (1 - 1 / (Fintype.card G : ℝ))) := by
        simp only [lift, fun pair => uneven pair hidden, sub_self, ite_mul, one_mul, zero_mul,
          ← mul_sum, sum_ite_mem, univ_inter, sum_const, nsmul_eq_mul]
      rw [total]
      rcases le_or_gt (weight hidden) 0 with none | some
      · exact (mul_nonpos_of_nonpos_of_nonneg none (by positivity)).trans_lt clock_pos
      · refine lt_of_lt_of_le (mul_lt_mul_of_pos_left ?_ some) whole
        rw [one_mul]
        exact mul_lt_mul_of_pos_right fewer least

/-- The witness: modulo 5 with one hidden pair, which has the weight `0` and all others `1`. -/
example : ∃ layer : Layer (ZMod 5), layer.IsReal ∧ layer.Leads {(0, 0)}ᶜ ∧
    (∃ wrong, (layer.scores 0 0 (0 + 0)).re < (layer.scores 0 0 wrong).re) ∧
      ∑ pair, (if pair = (0, 0) then 0 else 1) * layer.lift pair <
        √(Fintype.card (ZMod 5)) * (realClockLayer (ZMod 5)).price := by
  have : Nontrivial (ZMod 5) := ⟨0, 1, by decide⟩
  obtain ⟨layer, real, leads, wrong, less⟩ := pair_weights_miss_wrong_winners (G := ZMod 5)
    (by rw [ZMod.card]; decide) (seen := {(0, 0)}ᶜ) (hidden := (0, 0)) (by simp)
    (weight := fun pair => if pair = (0, 0) then 0 else 1) (bound := √(Fintype.card (ZMod 5)))
    (Real.sqrt_pos.mpr (by rw [ZMod.card]; norm_num)) fun left right out _ _ _ =>
      Layer.re_centered_le (Real.sqrt_nonneg _) (norm_weighedPairing_le fun answer => by
        refine (sum_le_univ_sum_of_nonneg fun _ => sq_nonneg _).trans ((sum_le_card_nsmul _ _ 1
          fun x _ => by split_ifs <;> simp).trans_eq (by simp)))
  exact ⟨layer, real, leads, wrong (0, 0) (by simp), less⟩

end Transformer.TwoBases.TablePrice
