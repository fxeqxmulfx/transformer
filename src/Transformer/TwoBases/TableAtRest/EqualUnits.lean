module

public import Transformer.TwoBases.TableAtRest.ShareNumbers

/-!
# The least share beside a table whose lifts sum to nothing

Source: `experiments/capri_milli_convergence/task.md`, *What is known*. The table of the experiment is
the term of the scores that depends on the pair `(x, c)` and the candidate and holds no clock. Its
lifts sum to nothing over all pairs. A layer with such lifts that leads by `1` at the seen pairs of a
recorded split costs, by the product of the three sizes, more than `2.94` clocks with real weights
(`recorded_sunk_price`). What it costs in the plain weight decay depends on how many units share the
price, and no bound is known that holds for every number of units.

**It is not the table of the experiment that is priced here.** No term of that kind leads at all the
seen pairs of a recorded split (`recorded_pairTerm_not_right`, `recorded_term_not_right`), so the
hypothesis `leads` fails for it. The layers of the theorem have the sum of the lifts in common with
it and nothing more.

* `price_sq_le`: units of one product of the three sizes, `width` of them, have
  `27 · width · price²` at most the cube of the weight decay.
* `recorded_sunk_share`: with at least 384 such units, as many as the clock of all waves has, the
  share to pass is below `10.4` percent beside that clock and below `1.3` percent beside the clock of
  eight waves.

That the units are alike is an assumption too. With a few loud units and many faint ones the weight
decay may be less and the share to pass larger. The witness at the end has one unit for each seen
pair, and eighteen for each hidden pair that each take from its answer what a unit gives a seen one:
the hidden answers lose `18 · 500 = 9,000` where the seen ones gain `8,909`.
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

/-- **What share a clock has to pass beside a layer whose lifts sum to nothing**, on every recorded
split. The layer leads by `1` or more at the 8,909 seen pairs, takes from the hidden answers at least
what it gives the seen ones, and is made of at least 384 units, all of one product of the three sizes.
Beside a clock of all waves, of the weight decay `2,646`, the turn is below `10.4` percent of the
scores. Beside a clock of eight waves, of the weight decay `1,252`, it is below `1.3` percent.

These are bounds from above, and they do not say that a clock below them is lost. The table of the
recorded networks is no such layer: its lifts sum to nothing, but it does not lead at all the seen
pairs (`recorded_term_not_right`). -/
theorem recorded_sunk_share {seed : Fin 10} {table : Layer (ZMod 97)}
    (leads : table.Leads (recordedSeen seed)) (sunk : ∑ pair, table.lift pair ≤ 0)
    (many : 384 ≤ table.width)
    (even : ∀ first second, table.unitPrice first = table.unitPrice second) :
    (∃ clock : Layer (ZMod 97), clock.IsReal ∧ clock.IsClock ∧ clock.Leads univ ∧
      (2646 < clock.decay ∧ clock.decay < 2647) ∧
      turnShare clock.decay table.decay < 104 / 1000) ∧
    ∃ clock : Layer (ZMod 97), clock.IsReal ∧ clock.IsClock ∧ clock.Leads univ ∧
      (1252 < clock.decay ∧ clock.decay < 1253) ∧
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
    have clock_pos : 0 < clock.decay := by
      rw [decay]
      positivity
    refine ⟨clock, real, is_clock, clock_leads, ⟨lt_of_pow_lt_pow_left₀ 3 clock_pos.le (by
      rw [clock_cube]; norm_num), lt_of_pow_lt_pow_left₀ 3 (by norm_num) (by
      rw [clock_cube]; norm_num)⟩, (div_lt_iff₀ (by positivity)).mpr ?_⟩
    rw [clock_cube]
    norm_num at cube ⊢
    linarith
  · obtain ⟨clock, clock_leads, is_clock, real, clock_pos, clock_cube⟩ := exists_eight_clock
    refine ⟨clock, real, is_clock, clock_leads, eight_clock_between clock_pos clock_cube,
      (div_lt_iff₀ (by positivity)).mpr ?_⟩
    rw [clock_cube]
    norm_num at cube ⊢
    linarith

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]

/-- Eighteen like units for each of some pairs. -/
noncomputable def manyUnits (pairs : Finset (G × G)) : Layer G :=
  .ofUnits (k := Fin 18 × pairs) (fun unit => Pi.single unit.2.1.1 1)
    (fun unit => Pi.single unit.2.1.2 1)
    fun unit => centered (Pi.single (unit.2.1.1 + unit.2.1.2) 1)

lemma scores_manyUnits (pairs : Finset (G × G)) (x c q : G) :
    (manyUnits pairs).scores x c q = 18 * (tableLayer pairs).scores x c q := by
  rw [manyUnits, tableLayer, Layer.scores_ofUnits, Layer.scores_ofUnits, Fintype.sum_prod_type]
  simp

/-- The table of the witness. -/
noncomputable def sunkTable (seen : Finset (G × G)) : Layer G :=
  (tableLayer seen).less (manyUnits seenᶜ)

lemma unitPrice_sunkTable (seen : Finset (G × G)) (j : Fin (sunkTable seen).width) :
    (sunkTable seen).unitPrice j = √(1 - 1 / (Fintype.card G : ℝ)) := by
  have unit : ∀ x : G, size (centered (Pi.single x 1)) = √(1 - 1 / (Fintype.card G : ℝ)) :=
    fun x => by rw [← Layer.size_centered_single_sq x, Real.sqrt_sq (zero_le_size _)]
  have turned : ∀ function : G → ℂ, size (fun q => -function q) = size function :=
    fun function => by simp [size]
  simp only [Layer.unitPrice, sunkTable, Layer.less, Layer.ofUnits]
  generalize (Fintype.equivFin
    (Fin (tableLayer seen).width ⊕ Fin (manyUnits seenᶜ).width)).symm j = place
  rcases place with place | place
  · change size (Pi.single _ 1) * size (Pi.single _ 1) * size (centered (Pi.single _ 1)) = _
    rw [size_single, size_single, unit, one_mul, one_mul]
  · change size (Pi.single _ 1) * size (Pi.single _ 1) *
      size (fun q => -centered (Pi.single _ 1) q) = _
    rw [size_single, size_single, turned, unit, one_mul, one_mul]

lemma card_le_width_sunkTable (seen : Finset (G × G)) : #seen ≤ (sunkTable seen).width := by
  change _ ≤ Fintype.card (Fin (tableLayer seen).width ⊕ Fin (manyUnits seenᶜ).width)
  rw [Fintype.card_sum, Fintype.card_fin, Fintype.card_fin]
  change _ ≤ Fintype.card seen + _
  rw [Fintype.card_coe]
  exact Nat.le_add_right _ _

lemma scores_sunkTable (seen : Finset (G × G)) (pair : G × G) (q : G) :
    (sunkTable seen).scores pair.1 pair.2 q =
      ((if pair ∈ seen then 1 else -18 : ℝ) : ℂ) * centered (Pi.single (pair.1 + pair.2) 1) q := by
  rw [sunkTable, Layer.scores_less, scores_manyUnits, scores_tableLayer, scores_tableLayer]
  by_cases member : pair ∈ seen <;> simp [member]

lemma leads_sunkTable (seen : Finset (G × G)) : (sunkTable seen).Leads seen :=
  fun pair member answer wrong => by
    simp only [scores_sunkTable, ite_eq_left member, Complex.re_ofReal_mul, re_centered_single,
      ite_true, ite_eq_right wrong]
    linarith

lemma sum_lift_sunkTable (seen : Finset (G × G)) : ∑ pair, (sunkTable seen).lift pair =
    (#seen - 18 * #seenᶜ) * (1 - 1 / (Fintype.card G : ℝ)) := by
  rw [sum_congr rfl fun pair _ => Layer.lift_of_scores (scores_sunkTable seen pair), ← sum_mul,
    ← sum_add_sum_compl seen, sum_congr rfl fun pair member => ite_eq_left member,
    sum_congr rfl fun pair member => ite_eq_right (mem_compl.mp member), sum_const, sum_const,
    nsmul_eq_mul, nsmul_eq_mul]
  ring

/-- On the split of seed 4 the table of the witness satisfies all hypotheses. -/
example := recorded_sunk_share (seed := 4) (leads_sunkTable _)
  (by rw [sum_lift_sunkTable, card_hidden, recorded_card, cast_card_97]; norm_num)
  (le_trans (by rw [recorded_card]; norm_num) (card_le_width_sunkTable _))
  fun first second => by rw [unitPrice_sunkTable, unitPrice_sunkTable]

end Transformer.TwoBases.TableAtRest
