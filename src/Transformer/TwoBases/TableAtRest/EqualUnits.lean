module

public import Transformer.TwoBases.TableAtRest.ShareNumbers

/-!
# The least share beside a table whose lifts sum to nothing

Source: `experiments/capri_milli_convergence/task.md`, *What is known*, and the table of the
experiment, the term of the scores that depends on the pair `(x, c)` and the candidate and holds no
clock. Its lifts sum to nothing over all pairs. By the product of the three sizes a layer with such
lifts that leads by `1` at the seen pairs of a recorded split costs more than `2.94` clocks with real
weights (`recorded_sunk_price`). What it costs in the plain weight decay depends on how many units
share the price, and no bound is known that holds for every number of units.

* `price_sq_le`: units of one product of the three sizes, `width` of them, have
  `27 · width · price²` at most the cube of the weight decay.
* `recorded_sunk_share`: with at least 384 such units, as many as the clock of all waves has, the
  share to pass is below `10.4` percent beside that clock and below `1.3` percent beside the clock of
  eight waves.

That the units are alike is an assumption on the table. With a few loud units and many faint ones the
weight decay may be less and the share to pass larger.
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Finset
open Transformer.TwoBases.SelfFound
open Transformer.TwoBases.TablePrice

/-- **Equal units pay by their number.** -/
lemma price_sq_le {G : Type*} [Fintype G] {layer : Layer G}
    (even : ∀ first second, layer.unitPrice first = layer.unitPrice second) :
    27 * (layer.width * layer.price ^ 2) ≤ layer.decay ^ 3 := by
  rcases Nat.eq_zero_or_pos layer.width with none | some
  · have nonneg : 0 ≤ layer.decay :=
      le_trans (mul_nonneg three_pos.le (sum_nonneg fun j _ =>
        Real.rpow_nonneg (layer.unitPrice_nonneg j) _)) layer.rootSum_le_decay
    rw [none, Nat.cast_zero, zero_mul, mul_zero]
    positivity
  · set own := layer.unitPrice ⟨0, some⟩ with own_def
    have price : layer.price = layer.width * own := by
      change ∑ j, layer.unitPrice j = _
      rw [sum_congr rfl fun j _ => even j ⟨0, some⟩, sum_const, card_univ, Fintype.card_fin,
        nsmul_eq_mul]
    have roots : layer.rootSum = layer.width * own ^ (2 / 3 : ℝ) := by
      rw [Layer.rootSum, sum_congr rfl fun j _ => by rw [even j ⟨0, some⟩], sum_const, card_univ,
        Fintype.card_fin, nsmul_eq_mul]
    have own_nonneg : 0 ≤ own := layer.unitPrice_nonneg _
    have least := pow_le_pow_left₀ (by rw [roots]; positivity) layer.rootSum_le_decay 3
    refine le_trans (le_of_eq ?_) least
    rw [roots, price, mul_pow (3 : ℝ), mul_pow _ (own ^ (2 / 3 : ℝ)), rpow_two_thirds_cube own_nonneg]
    ring

/-- **What share a clock has to pass beside a table whose lifts sum to nothing**, on every recorded
split. The table leads by `1` at the 8,909 seen pairs, takes from the hidden answers at least what it
gives the seen ones, and is made of at least 384 units, all of one product of the three sizes. Then
the turn is below `10.4` percent of the lead beside a clock of all waves, which has 384 such units
itself, and below `1.3` percent beside a clock of eight waves.

These are bounds from above. They do not say that a clock below them is lost, and the table of the
recorded networks is not known to have equal units. -/
theorem recorded_sunk_share {seed : Fin 10} {table : Layer (ZMod 97)}
    (leads : table.Leads (recordedSeen seed)) (sunk : ∑ pair, table.lift pair ≤ 0)
    (many : 384 ≤ table.width)
    (even : ∀ first second, table.unitPrice first = table.unitPrice second) :
    (∃ clock : Layer (ZMod 97), clock.IsReal ∧ clock.IsClock ∧ clock.Leads univ ∧
      turnShare clock.decay table.decay < 104 / 1000) ∧
    ∃ clock : Layer (ZMod 97), clock.IsReal ∧ clock.IsClock ∧ clock.Leads univ ∧
      turnShare clock.decay table.decay < 13 / 1000 := by
  have dear := (recorded_sunk_price leads sunk).2
  rw [price_realClockLayer odd_card, cast_card_97] at dear
  have square : (294 / 100 * ((97 - 1) * √(2 * 97 : ℝ))) ^ 2 ≤ table.price ^ 2 :=
    pow_le_pow_left₀ (by positivity) dear.le 2
  rw [mul_pow, mul_pow, Real.sq_sqrt (by norm_num)] at square
  have wide : (384 : ℝ) ≤ table.width := by exact_mod_cast many
  have cube : 27 * (384 * ((294 / 100) ^ 2 * ((97 - 1) ^ 2 * (2 * 97)))) ≤ table.decay ^ 3 := by
    refine le_trans ?_ (price_sq_le even)
    gcongr
  have table_pos : 0 < table.decay :=
    (Odd.pow_pos_iff (by decide : Odd 3)).mp (lt_of_lt_of_le (by norm_num) cube)
  refine ⟨?_, ?_⟩
  · obtain ⟨clock, clock_leads, is_clock, real, decay⟩ :=
      exists_real_clock_decay_eq (G := ZMod 97) odd_card
    rw [cast_card_97] at decay
    have clock_cube : clock.decay ^ 3 = 216 * ((97 - 1) ^ 3 * 97) := by
      rw [decay, mul_pow, mul_pow, rpow_third_cube (by norm_num)]
      norm_num
    refine ⟨clock, real, is_clock, clock_leads, (div_lt_iff₀ (by positivity)).mpr ?_⟩
    rw [clock_cube]
    norm_num at cube ⊢
    linarith
  · obtain ⟨clock, clock_leads, is_clock, real, clock_pos, clock_cube⟩ := exists_eight_clock
    refine ⟨clock, real, is_clock, clock_leads, (div_lt_iff₀ (by positivity)).mpr ?_⟩
    rw [clock_cube]
    norm_num at cube ⊢
    linarith

end Transformer.TwoBases.TableAtRest
