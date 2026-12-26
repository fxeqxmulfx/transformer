module

public import Transformer.TwoBases.TablePrice.RecordedDraws
public import Transformer.TwoBases.TablePrice.WrongWinner

/-!
# The recorded splits with complex weights: the clock is the cheapest layer

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E. `Recorded.lean` has the order
of the clock and of the layers that do not lift the hidden answers. A layer with a wrong winner at a
hidden pair may lift its answer all the same, and nothing is said of it there. With complex weights
`HiddenPairs/RecordedRuns.lean` answers this, and this file says it for the layers and the prices of
this folder.

* `recorded_isLeast`: on each recorded split the clock is the cheapest of all layers that lead by
  `1` at the seen pairs. `recorded_pairs` has `8909 / 9409` of its price.
* `recorded_lead_eq`: a layer no dearer than the clock leads by exactly `1` at every pair.
* `recorded_wrong_winner_dearer`: so a layer with a wrong winner, or a tie, at some hidden pair is
  dearer than the clock. One such pair is enough.
* `recorded_wrong_everywhere`: every layer with a wrong winner at every hidden pair costs more than
  one clock, and some such layer less than `1.24`.

**All this is for complex weights.** The clock with real weights costs `√2` times as much, so none
of it orders a layer against that clock. There the question stays open (`WrongWinnerPrice.lean`).
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound
open Transformer.TwoBases.HiddenPairs (EvenlyHidden cost lead lead_eq_of_recorded
  evenlyHidden_of_recorded exists_balanced_of_evenlyHidden margin_mul_le_cost root_mul_card)

variable {G : Type*} [AddCommGroup G]

/-- The lead of the other folder, for a layer of this one. -/
lemma lead_eq_sub (layer : Layer G) (x c candidate : G) :
    lead layer.left layer.right layer.out x c candidate =
      (layer.scores x c (x + c)).re - (layer.scores x c candidate).re := Complex.sub_re _ _

/-- A layer that leads by `1` has the lead `1` of the other folder. -/
lemma Layer.Leads.one_le_lead {layer : Layer G} {seen : Finset (G × G)} (leads : layer.Leads seen)
    (x c : G) (member : (x, c) ∈ seen) (candidate : G) (wrong : candidate ≠ x + c) :
    1 ≤ lead layer.left layer.right layer.out x c candidate := by
  rw [lead_eq_sub]
  linarith [leads (x, c) member candidate wrong]

lemma price_clock_eq : (clockLayer (univ : Finset (ZMod 97))).price = 1 * (√97 * 96) := by
  rw [price_clockLayer, card_univ, cast_card_97]
  ring

variable {seed : Fin 10} {layer : Layer (ZMod 97)}

/-- **When 500 pairs are evenly hidden no layer that leads at the others is cheaper than the
clock.** -/
lemma Layer.Leads.price_ge_of_evenlyHidden {seen : Finset (ZMod 97 × ZMod 97)}
    (leads : layer.Leads seen) (even : EvenlyHidden seen) :
    (clockLayer (univ : Finset (ZMod 97))).price ≤ layer.price := by
  obtain ⟨weight, balanced, positive, steady⟩ := exists_balanced_of_evenlyHidden even
  have nonneg : ∀ x c, 0 ≤ weight x c := fun x c =>
    (em ((x, c) ∈ seen)).elim (fun member => (positive x c member).le)
      fun outside => (balanced.hidden x c outside).ge
  have h := margin_mul_le_cost balanced nonneg (by norm_num) (by norm_num) steady
    leads.one_le_lead
  rw [root_mul_card] at h
  exact price_clock_eq.trans_le h

/-- **On every recorded split the clock is the cheapest layer that leads by `1` at the seen pairs**,
among all layers of product units with complex weights. Nothing is asked at the hidden pairs.

It is about the product of the three sizes, and it says nothing of where training ends. Among layers
with real weights the clock with real weights is not shown to be the cheapest
(`recorded_real_least`). -/
theorem recorded_isLeast (seed : Fin 10) :
    IsLeast (Layer.price '' {layer : Layer (ZMod 97) | layer.Leads (recordedSeen seed)})
      (clockLayer (univ : Finset (ZMod 97))).price := by
  refine ⟨⟨_, fun pair _ => leads_clockLayer univ pair (by simp), rfl⟩, ?_⟩
  rintro _ ⟨layer, member, rfl⟩
  have even := evenlyHidden_of_recorded seed.isLt
  rw [← recordedSeen_eq] at even
  exact Layer.Leads.price_ge_of_evenlyHidden member even

/-- **A layer no dearer than the clock leads by exactly `1` at every pair**, the 500 hidden ones
included, and over every wrong candidate, if it leads by `1` at the seen pairs of a recorded split.
The weights may be complex. -/
theorem recorded_lead_eq (leads : layer.Leads (recordedSeen seed))
    (cheap : layer.price ≤ (clockLayer (univ : Finset (ZMod 97))).price)
    (x c : ZMod 97) {candidate : ZMod 97} (wrong : candidate ≠ x + c) :
    (layer.scores x c (x + c)).re - (layer.scores x c candidate).re = 1 := by
  rw [recordedSeen_eq] at leads
  rw [← lead_eq_sub]
  exact lead_eq_of_recorded seed.isLt leads.one_le_lead (cheap.trans_eq price_clock_eq) x c wrong

/-- **One wrong winner is dearer than the clock**, with complex weights. A layer leads by `1` at the
seen pairs of a recorded split, and at some pair the answer does not beat some wrong candidate. Then
it costs more than the clock. By how much is not said, and nothing is said of the clock with real
weights, which costs `√2` times as much. -/
theorem recorded_wrong_winner_dearer (leads : layer.Leads (recordedSeen seed))
    {x c candidate : ZMod 97} (wrong : candidate ≠ x + c)
    (wins : (layer.scores x c (x + c)).re ≤ (layer.scores x c candidate).re) :
    (clockLayer (univ : Finset (ZMod 97))).price < layer.price := by
  by_contra! cheap
  linarith [recorded_lead_eq leads cheap x c wrong]

omit [AddCommGroup G] in
/-- Some element is left out. -/
lemma exists_notMem_of_card_compl [Fintype G] [DecidableEq G] {seen : Finset G} {hidden : ℕ}
    (left : #seenᶜ = hidden) (positive : 0 < hidden) : ∃ pair, pair ∉ seen := by
  obtain ⟨pair, member⟩ : (seenᶜ).Nonempty := card_pos.mp (left ▸ positive)
  exact ⟨pair, mem_compl.mp member⟩

/-- **The price of being wrong at every hidden pair, with complex weights**, on each recorded split:
every layer that leads by `1` at the seen pairs and has a wrong candidate that ties or wins at each
hidden pair costs more than the clock, and some layer where one wins less than `1.24` clocks. That
there is a least price is not said. -/
theorem recorded_wrong_everywhere (seed : Fin 10) :
    (∀ layer : Layer (ZMod 97), layer.Leads (recordedSeen seed) →
      (∀ pair ∉ recordedSeen seed, ∃ wrong ≠ pair.1 + pair.2,
        (layer.scores pair.1 pair.2 (pair.1 + pair.2)).re ≤
          (layer.scores pair.1 pair.2 wrong).re) →
      (clockLayer (univ : Finset (ZMod 97))).price < layer.price) ∧
    ∃ layer : Layer (ZMod 97), layer.Leads (recordedSeen seed) ∧
      (∀ pair ∉ recordedSeen seed, ∃ wrong,
        (layer.scores pair.1 pair.2 (pair.1 + pair.2)).re <
          (layer.scores pair.1 pair.2 wrong).re) ∧
      layer.price < 124 / 100 * (clockLayer (univ : Finset (ZMod 97))).price := by
  have hidden := (recorded_spread seed).1
  constructor
  · intro layer leads wrong
    obtain ⟨pair, outside⟩ := exists_notMem_of_card_compl hidden (by norm_num)
    obtain ⟨candidate, other, wins⟩ := wrong pair outside
    exact recorded_wrong_winner_dearer leads other wins
  · have : Nontrivial (ZMod 97) := ⟨0, 1, by decide⟩
    obtain ⟨layer, -, leads, wrong, -, price⟩ := exists_wrong_winner_of scores_clockLayer_univ
      (lead := 1 / 200) (recordedSeen seed) (most := 5)
      (by rw [hidden, ZMod.card]; norm_num) (by norm_num)
    refine ⟨layer, leads, fun pair outside => ?_, ?_⟩
    · obtain ⟨candidate, -, value⟩ := wrong pair outside
      exact ⟨candidate, by linarith⟩
    · obtain ⟨-, -, root_gt, -, -⟩ := table_numbers
      have root : √(97 * 500 : ℝ) < 22023 / 100 :=
        (Real.sqrt_lt' (by norm_num)).mpr (by norm_num)
      rw [hidden, cast_card_97, price_clock_eq] at price
      rw [price_clock_eq]
      push_cast at price
      linarith

/-! ## By the height -/

omit [AddCommGroup G] in
/-- A function less its mean, by its differences. -/
lemma card_mul_re_centered [Fintype G] (function : G → ℂ) (x : G) :
    Fintype.card G * (centered function x).re = ∑ y, ((function x).re - (function y).re) := by
  have : Nonempty G := ⟨x⟩
  have card_ne : (Fintype.card G : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  rw [centered, Complex.sub_re, Complex.div_natCast_re, Complex.re_sum, sum_sub_distrib, sum_const,
    card_univ, nsmul_eq_mul]
  field_simp

/-- **On a recorded split every layer whose height is not the clock's is dearer than the clock**,
with complex weights. The height is the mean lift of all 9,409 answers, `96 / 97` for the clock, and
the layer leads by `1` at the seen pairs. For more height `isLeast_price_of_height` has the least
price. For less it says only that it is above the clock's, and `recorded_height_le` has a number. -/
theorem recorded_height_dearer (leads : layer.Leads (recordedSeen seed))
    (other : ∑ pair, layer.lift pair ≠ 9409 * (96 / 97)) :
    (clockLayer (univ : Finset (ZMod 97))).price < layer.price := by
  by_contra! cheap
  refine other ?_
  have lift : ∀ pair, layer.lift pair = 96 / 97 := fun pair => by
    have h := card_mul_re_centered (layer.scores pair.1 pair.2) (pair.1 + pair.2)
    rw [← add_sum_erase _ _ (mem_univ (pair.1 + pair.2)), sub_self, zero_add,
      sum_congr rfl fun q member =>
        recorded_lead_eq leads cheap pair.1 pair.2 (ne_of_mem_erase member),
      sum_const, card_erase_of_mem (mem_univ _), card_univ, ZMod.card] at h
    rw [Layer.lift]
    norm_num at h
    linarith
  rw [sum_congr rfl fun pair _ => lift pair, sum_const, card_univ, Fintype.card_prod, ZMod.card]
  norm_num

/-! The witnesses: the clock, a layer with a wrong winner at every hidden pair of seed 4, and one of
the height zero. -/

example := recorded_lead_eq (seed := 4) (fun pair _ => leads_clockLayer univ pair (by simp)) le_rfl
  0 0 (candidate := 1) (by decide)

example : ∃ layer : Layer (ZMod 97), layer.Leads (recordedSeen 4) ∧
    ∃ x c q : ZMod 97, q ≠ x + c ∧ (layer.scores x c (x + c)).re ≤ (layer.scores x c q).re := by
  obtain ⟨layer, leads, wrong, -⟩ := (recorded_wrong_everywhere 4).2
  obtain ⟨pair, outside⟩ := exists_notMem_of_card_compl (recorded_spread 4).1 (by norm_num)
  obtain ⟨q, wins⟩ := wrong pair outside
  exact ⟨layer, leads, pair.1, pair.2, q, fun same => (same ▸ wins).false, wins.le⟩

example : ∃ layer : Layer (ZMod 97),
    (clockLayer (univ : Finset (ZMod 97))).price < layer.price := by
  obtain ⟨layer, -, leads, sum, -⟩ := exists_sunk (recorded_card 4)
  exact ⟨layer, recorded_height_dearer leads (by rw [sum]; norm_num)⟩

end Transformer.TwoBases.TablePrice
