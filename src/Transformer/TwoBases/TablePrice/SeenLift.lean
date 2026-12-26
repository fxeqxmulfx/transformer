module

public import Transformer.TwoBases.TablePrice.LayerMix
public import Transformer.TwoBases.TablePrice.RecordedLeast
public import Transformer.TwoBases.TablePrice.RecordedReal

/-!
# The recorded splits: what a layer pays for the lifts of the seen answers, right or wrong

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E: "The clock wins because it is
cheaper", and the ten recorded networks of `tracks/price-by-height.md`. The other bounds of this
folder ask for a lead of `1` at every seen pair. While a recorded network has most hidden pairs
wrong, it has some seen pair wrong too, so none of them can be put beside it. But the lead enters
the proofs only through the lifts of the seen answers, each with a weight that belongs to the split.
Here it is taken out: the layer may be wrong anywhere, and it is compared with the clock that lifts
the seen answers by the same weighed mean.

* `recorded_mean_lift_price`: with complex weights no layer is cheaper than this clock, whatever it
  does at the hidden pairs.
* `recorded_real_mean_lift_price`: with real weights a layer that lifts the hidden answers by at
  most `0.32` of that mean is dearer than this clock. `recorded_real_hidden_lift` is the like of it
  for a lead of `1`.

**What it does not say.** The mean is weighed, and the plain mean may be another. The layers are
layers of product units, and a trained network is none. Who wins at a single pair is
not said, for these are sums over all pairs.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound
open Transformer.TwoBases.HiddenPairs (EvenlyHidden cost lead evenlyHidden_of_recorded
  exists_balanced_of_evenlyHidden re_sum_le_cost sum_weight_mul_lead)

/-- The leads of an answer over all candidates sum to `|G|` times its lift. -/
lemma sum_lead_eq {G : Type*} [AddCommGroup G] [Fintype G] (layer : Layer G) (x c : G) :
    ∑ q, lead layer.left layer.right layer.out x c q = Fintype.card G * layer.lift (x, c) := by
  simp only [lead_eq_sub]
  exact (card_mul_re_centered (layer.scores x c) (x + c)).symm

/-- When 500 pairs are evenly hidden, the lifts of the others, with weights that are positive there,
sum to at most `√97` times the price of any layer. -/
lemma exists_weight_of_evenlyHidden {seen : Finset (ZMod 97 × ZMod 97)}
    (even : EvenlyHidden seen) : ∃ weight : ZMod 97 × ZMod 97 → ℝ,
      (∀ pair ∈ seen, 0 < weight pair) ∧ ∑ pair ∈ seen, weight pair = 9409 ∧
        ∀ layer : Layer (ZMod 97),
          ∑ pair ∈ seen, weight pair * layer.lift pair ≤ √97 * layer.price := by
  obtain ⟨weight, balanced, positive, steady⟩ := exists_balanced_of_evenlyHidden even
  have on_seen : ∀ value : ZMod 97 × ZMod 97 → ℝ,
      ∑ pair ∈ seen, weight pair.1 pair.2 * value pair =
        ∑ x, ∑ c, weight x c * value (x, c) := fun value => by
    rw [← Fintype.sum_prod_type' fun x c => weight x c * value (x, c)]
    refine sum_subset (subset_univ _) fun pair _ outside => ?_
    rw [balanced.hidden _ _ outside, zero_mul]
  refine ⟨fun pair => weight pair.1 pair.2, fun pair member => positive _ _ member, ?_,
    fun layer => ?_⟩
  · have h := on_seen fun _ => 1
    simp only [mul_one] at h
    rw [h, sum_congr rfl fun x _ => balanced.row x, sum_const, card_univ, ZMod.card, nsmul_eq_mul]
    norm_num
  · have units := re_sum_le_cost balanced (by norm_num) (by norm_num) steady layer.left layer.right
      layer.out
    have sums := sum_weight_mul_lead weight layer.left layer.right layer.out
    simp only [sum_lead_eq, mul_left_comm (weight _ _), ← mul_sum] at sums
    rw [on_seen, mul_left_cancel₀ (by simp : (Fintype.card (ZMod 97) : ℝ) ≠ 0) sums]
    rwa [cast_card_97] at units

variable {seed : Fin 10}

/-- **No layer with complex weights lifts the seen answers of a recorded split for less than the
clock does.** The seen pairs have positive weights that sum to `9409` and belong to the split. Take
any layer, wherever it leads, and the clock that lifts each answer by the mean of the lifts that the
layer gives the seen ones, so weighed. The layer costs at least as much.

Nothing is asked at the hidden pairs, and nothing is said of the plain mean of the lifts or of the
clock with real weights. -/
theorem recorded_mean_lift_price (seed : Fin 10) : ∃ weight : ZMod 97 × ZMod 97 → ℝ,
    (∀ pair ∈ recordedSeen seed, 0 < weight pair) ∧
      ∑ pair ∈ recordedSeen seed, weight pair = 9409 ∧
      ∀ (layer : Layer (ZMod 97)) (mean : ℝ),
        ∑ pair ∈ recordedSeen seed, weight pair * layer.lift pair = 9409 * mean →
          97 / 96 * mean * (clockLayer (univ : Finset (ZMod 97))).price ≤ layer.price := by
  have even := evenlyHidden_of_recorded seed.isLt
  rw [← recordedSeen_eq] at even
  obtain ⟨weight, positive, total, bound⟩ := exists_weight_of_evenlyHidden even
  refine ⟨weight, positive, total, fun layer mean value => ?_⟩
  have root := Real.mul_self_sqrt (show (0 : ℝ) ≤ 97 by norm_num)
  have root_pos : (0 : ℝ) < √97 := Real.sqrt_pos.mpr (by norm_num)
  refine le_of_mul_le_mul_left ((le_of_eq ?_).trans (bound layer)) root_pos
  rw [value, price_clock_eq]
  linear_combination 97 * mean * root

/-- **A layer with real weights that lifts the hidden answers of a recorded split by little is
dearer than the clock with the same lifts at the seen pairs.** The seen pairs have weights between
`0` and `2.3` that belong to the split. Let the mean of the lifts of the seen answers, so weighed,
be positive, and let the lifts of the 500 hidden answers be at most `0.32` of it on the mean. Then
the layer costs more than the clock with real weights that lifts every answer by this mean.

The layer need not lead at any pair. By how much it is dearer is not said, and above `0.32` nothing
is. -/
theorem recorded_real_mean_lift_price (seed : Fin 10) : ∃ weight : ZMod 97 × ZMod 97 → ℝ,
    (∀ pair ∈ recordedSeen seed, 0 ≤ weight pair ∧ weight pair ≤ 23 / 10) ∧
      |∑ pair ∈ recordedSeen seed, weight pair - 8909| ≤ 1 / 100 ∧
      ∀ (layer : Layer (ZMod 97)) (mean : ℝ), layer.IsReal → 0 < mean →
        ∑ pair ∈ recordedSeen seed, weight pair * layer.lift pair =
          (∑ pair ∈ recordedSeen seed, weight pair) * mean →
        ∑ pair ∈ (recordedSeen seed)ᶜ, layer.lift pair ≤ 500 * (32 / 100 * mean) →
          97 / 96 * mean * (realClockLayer (ZMod 97)).price < layer.price := by
  obtain ⟨weight, range, total, bound⟩ := recorded_real_seen_le seed
  refine ⟨weight, range, total, fun layer mean real positive value little => ?_⟩
  have h := bound layer real
  rw [value] at h
  have lifted := mul_le_mul_of_nonneg_right (abs_le.mp total).1 positive.le
  have double : √(2 * 97 : ℝ) < 139284 / 10000 := (Real.sqrt_lt' (by norm_num)).mpr (by norm_num)
  have paid := mul_lt_mul_of_pos_right double positive
  rw [price_realClockLayer odd_card, cast_card_97]
  linarith

/-- The table of the seen pairs lifts each of their answers alike. -/
lemma sum_weight_mul_lift_tableLayer {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]
    (seen : Finset (G × G)) (weight : G × G → ℝ) :
    ∑ pair ∈ seen, weight pair * (tableLayer seen).lift pair =
      (∑ pair ∈ seen, weight pair) * (1 - 1 / (Fintype.card G : ℝ)) := by
  rw [sum_mul]
  refine sum_congr rfl fun pair member => ?_
  rw [Layer.lift_of_scores (gain := 1) fun q => by simp [scores_tableLayer, member], one_mul]

/-! The witnesses on the split of seed 4: a table of two pairs, which leads at no other, and the
table of the seen pairs, with real weights. -/

example : ∃ mean : ℝ, 97 / 96 * mean * (clockLayer (univ : Finset (ZMod 97))).price ≤
    (tableLayer ({(0, 0), (0, 1)} : Finset (ZMod 97 × ZMod 97))).price := by
  obtain ⟨weight, -, -, bound⟩ := recorded_mean_lift_price 4
  exact ⟨_, bound (tableLayer {(0, 0), (0, 1)}) ((∑ pair ∈ recordedSeen 4, weight pair *
    (tableLayer {(0, 0), (0, 1)}).lift pair) / 9409) (mul_div_cancel₀ _ (by norm_num)).symm⟩

example : 97 / 96 * (96 / 97) * (realClockLayer (ZMod 97)).price <
    (tableLayer (recordedSeen 4)).price := by
  obtain ⟨weight, -, -, bound⟩ := recorded_real_mean_lift_price 4
  refine bound (tableLayer (recordedSeen 4)) (96 / 97) (isReal_tableLayer _) (by norm_num) ?_ ?_
  · rw [sum_weight_mul_lift_tableLayer, cast_card_97]
    norm_num
  · rw [sum_hidden_lift_eq_zero fun _ _ _ => rfl]
    norm_num

end Transformer.TwoBases.TablePrice
