module

public import Transformer.TwoBases.TablePrice.Decay
public import Transformer.TwoBases.TablePrice.RealClock

/-!
# One unit a pair against the clock, in the plain weight decay

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E, for the sum of the squares of
all weights of a layer of product units.

* `isLeast_decay_readsOnePair`: a layer whose units read one pair each and that leads by `1` at `n`
  seen pairs needs `3 (1 - 1 / |G|) ^ (1/3) · n` at least, and one with real weights attains it
  (`exists_onePair_decay_eq`).
* `exists_clock_decay_eq`: some clock that leads by `1` at every pair has the weight decay
  `3 (|G| - 1) |G| ^ (1/3)`, and `exists_real_clock_decay_eq`: some clock with real weights has
  twice that. These are bounds from above only: fewer and louder waves need less
  (`FewWaves.lean`).
* `le_decay_of_isClock`: every clock that leads by `1` at some pair needs at least
  `3 ((|G| - 1) √|G|) ^ (2/3)`, and with real weights `3 ((|G| - 1) √(2 |G|)) ^ (2/3)`
  (`le_decay_of_isClock_of_isReal`).
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G]


/-- A root to the power `2/3` is a cube root. -/
lemma sqrt_rpow_two_thirds {value : ℝ} (nonneg : 0 ≤ value) :
    √value ^ (2 / 3 : ℝ) = value ^ (1 / 3 : ℝ) := by
  rw [Real.sqrt_eq_rpow, ← Real.rpow_mul nonneg]
  norm_num

lemma one_sub_nonneg : 0 ≤ 1 - 1 / (Fintype.card G : ℝ) := by
  rw [sub_nonneg, div_le_one (by exact_mod_cast Fintype.card_pos)]
  exact_mod_cast Fintype.card_pos

variable [DecidableEq G] {seen : Finset (G × G)}

lemma rootSum_tableLayer (seen : Finset (G × G)) :
    (tableLayer seen).rootSum = (1 - 1 / (Fintype.card G : ℝ)) ^ (1 / 3 : ℝ) * #seen := by
  have unit : ∀ x : G, size (centered (Pi.single x 1)) = √(1 - 1 / (Fintype.card G : ℝ)) :=
    fun x => by rw [← Layer.size_centered_single_sq x, Real.sqrt_sq (zero_le_size _)]
  rw [tableLayer, Layer.rootSum_ofUnits]
  simp only [size_single, unit, one_mul, sum_const, card_univ, Fintype.card_coe, nsmul_eq_mul]
  rw [sqrt_rpow_two_thirds one_sub_nonneg, mul_comm]

/-- **Units of one pair each pay `(1 - 1 / |G|) ^ (1/3)` for each seen pair** in the sum of the
roots. -/
theorem Layer.Leads.onePair_rootSum_ge {layer : Layer G} (leads : layer.Leads seen)
    (table : layer.ReadsOnePair) :
    (1 - 1 / (Fintype.card G : ℝ)) ^ (1 / 3 : ℝ) * #seen ≤ layer.rootSum := by
  choose pairs reads using table
  calc _ = ∑ _pair ∈ seen, (1 - 1 / (Fintype.card G : ℝ)) ^ (1 / 3 : ℝ) := by
        rw [sum_const, nsmul_eq_mul, mul_comm]
    _ ≤ ∑ pair ∈ seen, ∑ j with pairs j = pair, layer.unitPrice j ^ (2 / 3 : ℝ) := by
        refine sum_le_sum fun pair member => ?_
        rw [← sqrt_rpow_two_thirds one_sub_nonneg]
        exact (Real.rpow_le_rpow (Real.sqrt_nonneg _) (leads.onePair_ge reads member)
          (by norm_num)).trans (Real.rpow_sum_le_sum_rpow _ (fun j _ => layer.unitPrice_nonneg j)
            (by norm_num) (by norm_num))
    _ ≤ _ := Layer.sum_pairs_le pairs (fun j => Real.rpow_nonneg (layer.unitPrice_nonneg j) _) seen

/-- Real units that read one pair each and have three equal sizes. -/
theorem exists_onePair_decay_eq (seen : Finset (G × G)) :
    ∃ layer : Layer G, layer.Leads seen ∧ layer.ReadsOnePair ∧ layer.IsReal ∧
      layer.decay = 3 * ((1 - 1 / (Fintype.card G : ℝ)) ^ (1 / 3 : ℝ) * #seen) := by
  obtain ⟨other, same, table, real, decay⟩ := (tableLayer seen).exists_balanced
  refine ⟨other, fun pair member answer wrong => ?_, table (readsOnePair_tableLayer seen),
    real (isReal_tableLayer seen), by rw [decay, rootSum_tableLayer]⟩
  rw [same, same]
  exact leads_tableLayer seen pair member answer wrong

/-- **The least weight decay of a layer whose units each read one pair**, if it leads by `1` at the
seen pairs. Other units may have the same scores for less (`exists_same_scores_decay`). -/
theorem isLeast_decay_readsOnePair (seen : Finset (G × G)) :
    IsLeast (Layer.decay '' {layer : Layer G | layer.Leads seen ∧ layer.ReadsOnePair})
      (3 * ((1 - 1 / (Fintype.card G : ℝ)) ^ (1 / 3 : ℝ) * #seen)) := by
  constructor
  · obtain ⟨layer, leads, table, -, decay⟩ := exists_onePair_decay_eq seen
    exact ⟨layer, ⟨leads, table⟩, decay⟩
  · rintro _ ⟨layer, ⟨leads, table⟩, rfl⟩
    exact le_trans (by linarith [leads.onePair_rootSum_ge table]) layer.rootSum_le_decay

omit [DecidableEq G] in
/-- A clock that leads everywhere, with equal sizes in each unit. -/
lemma exists_balanced_clock {layer : Layer G} (leads : layer.Leads univ) (clock : layer.IsClock) :
    ∃ other : Layer G, other.Leads univ ∧ other.IsClock ∧ (layer.IsReal → other.IsReal) ∧
      other.decay = 3 * layer.rootSum := by
  obtain ⟨other, same, -, real, decay⟩ := layer.exists_balanced
  obtain ⟨function, value⟩ := clock
  refine ⟨other, fun pair member answer wrong => ?_,
    ⟨function, fun x c q => (same x c q).trans (value x c q)⟩, real, decay⟩
  rw [same, same]
  exact leads pair member answer wrong

omit [DecidableEq G] in
/-- The sum of the roots of units of one price for each character but the trivial one. -/
lemma sum_nontrivial_rpow (value : ℝ) : open Classical in
    ∑ character : AddChar G ℂ, (if character = 0 then 0 else value) ^ (2 / 3 : ℝ) =
      (Fintype.card G - 1) * value ^ (2 / 3 : ℝ) := by
  classical
  rw [← sum_nontrivial_const]
  refine sum_congr rfl fun character _ => ?_
  split_ifs
  · exact Real.zero_rpow (by norm_num)
  · rfl

/-- **A clock of all waves** leads by `1` at every pair with the weight decay
`3 (|G| - 1) |G| ^ (1/3)`. -/
theorem exists_clock_decay_eq (G : Type*) [AddCommGroup G] [Fintype G] [DecidableEq G] :
    ∃ layer : Layer G, layer.Leads univ ∧ layer.IsClock ∧
      layer.decay = 3 * ((Fintype.card G - 1) * (Fintype.card G : ℝ) ^ (1 / 3 : ℝ)) := by
  classical
  obtain ⟨other, leads, clock, -, decay⟩ := exists_balanced_clock
    (layer := clockLayer (univ : Finset G)) (fun pair _ => leads_clockLayer univ pair (by simp))
    isClock_clockLayer
  refine ⟨other, leads, clock, ?_⟩
  rw [decay, clockLayer, Layer.rootSum_ofUnits, sum_congr rfl fun character _ =>
    congrArg (· ^ (2 / 3 : ℝ)) (clock_unit_price univ character), sum_nontrivial_rpow, card_univ,
    sqrt_rpow_two_thirds (Nat.cast_nonneg _)]

omit [DecidableEq G] in
/-- The sum of the roots of the clock with real weights. -/
lemma rootSum_realClockLayer (odd : Odd (Fintype.card G)) :
    (realClockLayer G).rootSum =
      2 * ((Fintype.card G - 1) * (Fintype.card G : ℝ) ^ (1 / 3 : ℝ)) := by
  classical
  have quarter : (√(2 * Fintype.card G : ℝ) / 4) ^ (2 / 3 : ℝ) =
      (Fintype.card G : ℝ) ^ (1 / 3 : ℝ) / 2 := by
    have root : √(2 * Fintype.card G : ℝ) / 4 = √(Fintype.card G / 8 : ℝ) := by
      rw [show (Fintype.card G / 8 : ℝ) = 2 * Fintype.card G / 4 ^ 2 by ring,
        Real.sqrt_div (by positivity), Real.sqrt_sq (by norm_num)]
    rw [root, sqrt_rpow_two_thirds (by positivity), Real.div_rpow (by positivity) (by norm_num),
      show (8 : ℝ) = 2 ^ (3 : ℝ) by norm_num, ← Real.rpow_mul (by norm_num)]
    norm_num
  rw [realClockLayer, Layer.rootSum_ofUnits, Fintype.sum_prod_type]
  simp only [real_clock_unit_price odd, sum_const, card_univ, Fintype.card_prod, Fintype.card_bool]
  rw [← smul_sum, sum_nontrivial_rpow, quarter, nsmul_eq_mul]
  push_cast
  ring

/-- **A clock of all waves with real weights** needs twice as much, on a group of odd order. -/
theorem exists_real_clock_decay_eq (odd : Odd (Fintype.card G)) :
    ∃ layer : Layer G, layer.Leads univ ∧ layer.IsClock ∧ layer.IsReal ∧
      layer.decay = 6 * ((Fintype.card G - 1) * (Fintype.card G : ℝ) ^ (1 / 3 : ℝ)) := by
  obtain ⟨other, leads, clock, real, decay⟩ := exists_balanced_clock
    (layer := realClockLayer G) (leads_realClockLayer univ) isClock_realClockLayer
  refine ⟨other, leads, clock, real isReal_realClockLayer, ?_⟩
  rw [decay, rootSum_realClockLayer odd]
  ring

omit [AddCommGroup G] [DecidableEq G] in
/-- What a price costs at least in the plain weight decay: all of it in one unit. -/
lemma three_mul_rpow_le_decay {layer : Layer G} {bound : ℝ} (nonneg : 0 ≤ bound)
    (le : bound ≤ layer.price) : 3 * bound ^ (2 / 3 : ℝ) ≤ layer.decay := by
  have power := Real.rpow_le_rpow nonneg le (show (0 : ℝ) ≤ 2 / 3 by norm_num)
  linarith [layer.price_rpow_le_rootSum, layer.rootSum_le_decay]

/-- The clock pays for `|G| - 1` answers. -/
lemma card_sub_one_nonneg (G : Type*) [AddCommGroup G] [Fintype G] :
    (0 : ℝ) ≤ Fintype.card G - 1 :=
  sub_nonneg.mpr (by exact_mod_cast Fintype.card_pos)

/-- **What every clock pays in the plain weight decay**, if it leads by `1` at some pair. -/
theorem le_decay_of_isClock (nonempty : seen.Nonempty) {layer : Layer G} (leads : layer.Leads seen)
    (clock : layer.IsClock) :
    3 * ((Fintype.card G - 1) * √(Fintype.card G : ℝ)) ^ (2 / 3 : ℝ) ≤ layer.decay :=
  three_mul_rpow_le_decay (mul_nonneg (card_sub_one_nonneg G) (Real.sqrt_nonneg _))
    ((isLeast_clock nonempty).2 ⟨layer, ⟨leads, clock⟩, rfl⟩)

/-- **What every clock with real weights pays in the plain weight decay.** -/
theorem le_decay_of_isClock_of_isReal (odd : Odd (Fintype.card G)) (nonempty : seen.Nonempty)
    {layer : Layer G} (leads : layer.Leads seen) (clock : layer.IsClock) (real : layer.IsReal) :
    3 * ((Fintype.card G - 1) * √(2 * Fintype.card G : ℝ)) ^ (2 / 3 : ℝ) ≤ layer.decay :=
  three_mul_rpow_le_decay (mul_nonneg (card_sub_one_nonneg G) (Real.sqrt_nonneg _))
    ((isLeast_real_clock odd nonempty).2 ⟨layer, ⟨leads, clock, real⟩, rfl⟩)

example := isLeast_decay_readsOnePair (univ : Finset (ZMod 5 × ZMod 5))

example := exists_real_clock_decay_eq (G := ZMod 5) (by rw [ZMod.card]; decide)

example := le_decay_of_isClock (G := ZMod 5) univ_nonempty (leads_realClockLayer univ)
  isClock_realClockLayer

example := le_decay_of_isClock_of_isReal (G := ZMod 5) (by rw [ZMod.card]; decide) univ_nonempty
  (leads_realClockLayer univ) isClock_realClockLayer isReal_realClockLayer

example := (leads_tableLayer (univ : Finset (ZMod 5 × ZMod 5))).onePair_rootSum_ge
  (readsOnePair_tableLayer univ)

end Transformer.TwoBases.TablePrice
