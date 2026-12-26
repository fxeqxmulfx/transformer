module

public import Transformer.TwoBases.TablePrice.NearWeights
public import Transformer.TwoBases.TablePrice.SunkPrice

/-!
# The least price at a height that is at least the clock's

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E, and
`experiments/capri_milli_mixed/README.md`, *What the scores are made of*. The *height* of a layer is
the mean lift of all its answers. The clock that leads by `1` has the height `1 - 1 / |G|`.
`ClockHeight.lean` bounds the price of a layer that leads by `1` at the seen pairs of a recorded
split and has less height. Here the height is that of the clock or more, and the least price is
known.

* `isLeast_price_of_height`: it is `|G| √|G|` times the height, the price of the clock with all it
  writes multiplied by one number. So a layer of this height needs nothing beside a clock.
* `isLeast_real_price_of_height`: with real weights, on a group of odd order, it is `√2` times that.

Which pairs are seen makes no difference here. That a layer with a table costs more is not said:
others may cost as little.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G]

/-- A layer that leads by `1` leads by `1` when its scores are multiplied by `1` or more. -/
lemma Layer.Leads.times {layer : Layer G} {seen : Finset (G × G)} (leads : layer.Leads seen)
    {value : ℝ} (one_le : 1 ≤ value) : (layer.times value).Leads seen :=
  fun pair member answer wrong => by
    have h := leads pair member answer wrong
    simp only [Layer.scores_times, Complex.re_ofReal_mul]
    nlinarith

variable [Fintype G] [DecidableEq G]

/-- The lifts of a layer that writes `value` times the label of each answer, less its mean. -/
lemma sum_lift_times {clock : Layer G}
    (label : ∀ x c q, clock.scores x c q = centered (Pi.single (x + c) 1) q) (value : ℝ) :
    ∑ pair, (clock.times value).lift pair =
      (Fintype.card G : ℝ) ^ 2 * (value * (1 - 1 / (Fintype.card G : ℝ))) := by
  rw [sum_congr rfl fun pair _ => Layer.lift_of_scores (gain := value) fun q => by
    rw [Layer.scores_times, label], sum_const, card_univ, Fintype.card_prod, nsmul_eq_mul]
  push_cast
  ring

/-- The factor that brings the clock to a height. -/
lemma one_le_factor {G : Type*} [Fintype G] [Nontrivial G] {height : ℝ}
    (high : 1 - 1 / (Fintype.card G : ℝ) ≤ height) :
    0 < 1 - 1 / (Fintype.card G : ℝ) ∧ 1 ≤ height / (1 - 1 / (Fintype.card G : ℝ)) := by
  have card : (1 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.one_lt_card
  have positive : 0 < 1 - 1 / (Fintype.card G : ℝ) := by
    rw [sub_pos, div_lt_one (by linarith)]
    exact card
  exact ⟨positive, (one_le_div positive).mpr high⟩

/-- **The least price at a height that is at least the clock's**: `|G| √|G|` times the height, for
layers of product units with complex weights that lead by `1` at the seen pairs. The seen pairs may
be any. It is the price of the clock times a number. Whether other layers cost as little is not
said. -/
theorem isLeast_price_of_height [Nontrivial G] (seen : Finset (G × G)) {height : ℝ}
    (high : 1 - 1 / (Fintype.card G : ℝ) ≤ height) :
    IsLeast (Layer.price '' {layer : Layer G | layer.Leads seen ∧
      ∑ pair, layer.lift pair = (Fintype.card G : ℝ) ^ 2 * height})
      (Fintype.card G * √(Fintype.card G : ℝ) * height) := by
  have card_pos : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  obtain ⟨positive, one_le⟩ := one_le_factor high
  have factor : height / (1 - 1 / (Fintype.card G : ℝ)) * (Fintype.card G - 1) =
      Fintype.card G * height := by
    rw [show (Fintype.card G : ℝ) - 1 = Fintype.card G * (1 - 1 / (Fintype.card G : ℝ)) by
      field_simp]
    rw [mul_left_comm, div_mul_cancel₀ _ positive.ne']
  refine ⟨⟨(clockLayer univ).times _, ⟨Layer.Leads.times (fun pair _ =>
    leads_clockLayer univ pair (by simp)) one_le, ?_⟩, ?_⟩, ?_⟩
  · rw [sum_lift_times scores_clockLayer_univ, div_mul_cancel₀ _ positive.ne']
  · rw [Layer.price_times _ (by linarith), price_clockLayer, card_univ, ← mul_assoc, factor]
    ring
  · rintro _ ⟨layer, ⟨-, sum⟩, rfl⟩
    have h := sum_mul_lift_le layer (weight := fun _ => 1) zero_le_one fun _ => by simp
    simp only [one_mul, mul_one, sum] at h
    refine le_of_mul_le_mul_left (le_trans (le_of_eq ?_) h) (Real.sqrt_pos.mpr card_pos)
    linear_combination Fintype.card G * height * Real.mul_self_sqrt card_pos.le

/-- **The same with real weights**, on a group of odd order: `|G| √(2 |G|)` times the height, the
price of the clock with real weights times a number. -/
theorem isLeast_real_price_of_height [Nontrivial G] (odd : Odd (Fintype.card G))
    (seen : Finset (G × G)) {height : ℝ} (high : 1 - 1 / (Fintype.card G : ℝ) ≤ height) :
    IsLeast (Layer.price '' {layer : Layer G | layer.IsReal ∧ layer.Leads seen ∧
      ∑ pair, layer.lift pair = (Fintype.card G : ℝ) ^ 2 * height})
      (Fintype.card G * √(2 * Fintype.card G : ℝ) * height) := by
  have card_pos : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  obtain ⟨positive, one_le⟩ := one_le_factor high
  have factor : height / (1 - 1 / (Fintype.card G : ℝ)) * (Fintype.card G - 1) =
      Fintype.card G * height := by
    rw [show (Fintype.card G : ℝ) - 1 = Fintype.card G * (1 - 1 / (Fintype.card G : ℝ)) by
      field_simp]
    rw [mul_left_comm, div_mul_cancel₀ _ positive.ne']
  refine ⟨⟨(realClockLayer G).times _, ⟨isReal_realClockLayer.times _,
    (leads_realClockLayer seen).times one_le, ?_⟩, ?_⟩, ?_⟩
  · rw [sum_lift_times scores_realClockLayer, div_mul_cancel₀ _ positive.ne']
  · rw [Layer.price_times _ (by linarith), price_realClockLayer odd, ← mul_assoc, factor]
    ring
  · rintro _ ⟨layer, ⟨real, -, sum⟩, rfl⟩
    have h := real.sum_lift_le odd
    rw [sum] at h
    have double : √(2 * Fintype.card G : ℝ) = 2 * √(Fintype.card G / 2 : ℝ) := by
      rw [show (2 * Fintype.card G : ℝ) = 2 ^ 2 * (Fintype.card G / 2) by ring,
        Real.sqrt_mul (by norm_num), Real.sqrt_sq (by norm_num)]
    refine le_of_mul_le_mul_left (le_trans (le_of_eq ?_) h)
      (Real.sqrt_pos.mpr (by positivity : (0 : ℝ) < Fintype.card G / 2))
    rw [double]
    linear_combination 2 * Fintype.card G * height *
      Real.mul_self_sqrt (by positivity : (0 : ℝ) ≤ Fintype.card G / 2)

/-! The witnesses: with one pair modulo 5 hidden, twice the clock's height, and the clock's own. -/

example := have : Nontrivial (ZMod 5) := ⟨0, 1, by decide⟩
  isLeast_price_of_height (G := ZMod 5) (height := 8 / 5) {(0, 0)}ᶜ (by rw [ZMod.card]; norm_num)

example := have : Nontrivial (ZMod 5) := ⟨0, 1, by decide⟩
  isLeast_real_price_of_height (G := ZMod 5) (height := 4 / 5) (by rw [ZMod.card]; decide)
    {(0, 0)}ᶜ (by rw [ZMod.card]; norm_num)

end Transformer.TwoBases.TablePrice
