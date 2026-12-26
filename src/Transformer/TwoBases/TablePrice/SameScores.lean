module

public import Transformer.TwoBases.TablePrice.DecayTurn

/-!
# The scores of a table, for less than one unit a pair

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E. In the experiment a table is a
part of the *scores* (`experiments/capri_milli_mixed/README.md`, the term `pairs`), and nothing is
said of the units that make it. The prices of `Turn.lean` are those of layers whose units read one
pair each. This file gives the same scores to other units. They are zero at the hidden pairs,
while the term `pairs` takes from the hidden answers what it lifts the seen ones by
(`PairTerm.lean`).

* `exists_same_scores`: the clock, and one unit for each *hidden* pair that takes its score there
  away, have exactly the scores of `tableLayer seen`, zero at the hidden pairs, for
  `(|G| - 1) √|G| + √(1 - 1 / |G|) · #hidden`. `exists_same_scores_real` has the same with real
  weights and `exists_same_scores_decay` for the plain weight decay.
* `exists_one_silent`: so a layer can lead by `1` at every pair but one, be silent there and be no
  clock, for `√(1 - 1 / |G|)` more than the clock costs.
* `isClock_tableLayer_univ`: with every pair seen, the table *is* a clock by its scores.
* `scores_clockLayer_eq`: the clock that reads only some values of `c` has the scores of the table
  of the pairs with these values.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound

variable {G : Type*}

namespace Layer

/-- The units of one layer, and those of another with what they write turned round. -/
noncomputable def less (first second : Layer G) : Layer G :=
  .ofUnits (k := Fin first.width ⊕ Fin second.width) (Sum.elim first.left second.left)
    (Sum.elim first.right second.right) (Sum.elim first.out fun j q => -second.out j q)

lemma scores_less (first second : Layer G) (x c q : G) :
    (first.less second).scores x c q = first.scores x c q - second.scores x c q := by
  rw [less, scores_ofUnits, Fintype.sum_sum_type]
  simp [scores, unitScores, sub_eq_add_neg]

lemma IsReal.less {first second : Layer G} (first_real : first.IsReal)
    (second_real : second.IsReal) : (first.less second).IsReal := fun j x => by
  simp only [Layer.less, ofUnits]
  generalize (Fintype.equivFin (Fin first.width ⊕ Fin second.width)).symm j = unit
  rcases unit with unit | unit
  · exact first_real unit x
  · obtain ⟨left, right, out⟩ := second_real unit x
    exact ⟨left, right, by simp [out]⟩

variable [Fintype G]

/-- The prices add up. -/
lemma price_less (first second : Layer G) :
    (first.less second).price = first.price + second.price := by
  rw [less, price_ofUnits, Fintype.sum_sum_type]
  simp [price, size]

/-- So do the sums of the roots, and with them the least weight decays at the given units. -/
lemma rootSum_less (first second : Layer G) :
    (first.less second).rootSum = first.rootSum + second.rootSum := by
  rw [less, rootSum_ofUnits, Fintype.sum_sum_type]
  simp [rootSum, unitPrice, size]

end Layer

variable [AddCommGroup G] [Fintype G] [DecidableEq G]

/-- The clock less the table of the hidden pairs has the scores of the table of the seen ones. -/
lemma scores_less_tableLayer {clock : Layer G}
    (value : ∀ x c q, clock.scores x c q = centered (Pi.single (x + c) 1) q)
    (seen : Finset (G × G)) (x c q : G) :
    (clock.less (tableLayer seenᶜ)).scores x c q = (tableLayer seen).scores x c q := by
  rw [Layer.scores_less, value, scores_tableLayer, scores_tableLayer]
  by_cases member : (x, c) ∈ seen <;> simp [member]

lemma scores_clockLayer_univ (x c q : G) :
    (clockLayer (univ : Finset G)).scores x c q = centered (Pi.single (x + c) 1) q := by
  rw [scores_clockLayer, ite_eq_left (mem_univ c)]

/-- **The scores of the table of the seen pairs at the price of the hidden ones.** The scores are
those of `tableLayer seen`, so they lead by `1` at the seen pairs and are zero at the hidden ones.

It promises that some layer has them at this price. It does not say that none is cheaper. -/
theorem exists_same_scores (seen : Finset (G × G)) :
    ∃ layer : Layer G, (∀ x c q, layer.scores x c q = (tableLayer seen).scores x c q) ∧
      layer.price = (Fintype.card G - 1) * √(Fintype.card G : ℝ) +
        √(1 - 1 / (Fintype.card G : ℝ)) * #seenᶜ :=
  ⟨_, scores_less_tableLayer scores_clockLayer_univ seen, by
    rw [Layer.price_less, price_clockLayer, price_tableLayer, card_univ]⟩

/-- **The same with real weights**, on a group of odd order. -/
theorem exists_same_scores_real (odd : Odd (Fintype.card G)) (seen : Finset (G × G)) :
    ∃ layer : Layer G, layer.IsReal ∧
      (∀ x c q, layer.scores x c q = (tableLayer seen).scores x c q) ∧
      layer.price = (Fintype.card G - 1) * √(2 * Fintype.card G : ℝ) +
        √(1 - 1 / (Fintype.card G : ℝ)) * #seenᶜ :=
  ⟨_, isReal_realClockLayer.less (isReal_tableLayer seenᶜ),
    scores_less_tableLayer scores_realClockLayer seen, by
      rw [Layer.price_less, price_realClockLayer odd, price_tableLayer]⟩

omit [Fintype G] [DecidableEq G] in
/-- What has the scores of a layer that leads leads too. -/
lemma Layer.Leads.of_scores_eq {layer other : Layer G} {seen : Finset (G × G)}
    (leads : layer.Leads seen) (same : ∀ x c q, other.scores x c q = layer.scores x c q) :
    other.Leads seen := fun pair member answer wrong => by
  rw [same, same]
  exact leads pair member answer wrong

/-- **The same with real weights in the plain weight decay**: `6 (|G| - 1) |G| ^ (1/3)` for the
clock of all waves and `3 (1 - 1 / |G|) ^ (1/3)` for each hidden pair. -/
theorem exists_same_scores_decay (odd : Odd (Fintype.card G)) (seen : Finset (G × G)) :
    ∃ layer : Layer G, layer.IsReal ∧
      (∀ x c q, layer.scores x c q = (tableLayer seen).scores x c q) ∧
      layer.decay = 6 * ((Fintype.card G - 1) * (Fintype.card G : ℝ) ^ (1 / 3 : ℝ)) +
        3 * ((1 - 1 / (Fintype.card G : ℝ)) ^ (1 / 3 : ℝ) * #seenᶜ) := by
  obtain ⟨layer, same, -, real, decay⟩ :=
    ((realClockLayer G).less (tableLayer seenᶜ)).exists_balanced
  refine ⟨layer, real (isReal_realClockLayer.less (isReal_tableLayer seenᶜ)), fun x c q =>
    (same x c q).trans (scores_less_tableLayer scores_realClockLayer seen x c q), ?_⟩
  rw [decay, Layer.rootSum_less, rootSum_tableLayer, rootSum_realClockLayer odd]
  ring

/-- **With every pair seen the table is a clock**: `IsClock` speaks of the scores and
`ReadsOnePair` of the units, and a layer can be both. -/
theorem isClock_tableLayer_univ : (tableLayer (univ : Finset (G × G))).IsClock := by
  obtain ⟨clock, value⟩ := isClock_clockLayer (G := G)
  refine ⟨clock, fun x c q => ?_⟩
  rw [← value, scores_clockLayer_univ, scores_tableLayer, ite_eq_left (mem_univ (x, c))]

/-- **The clock that reads some values of `c` only has the scores of the table** of the pairs with
these values, and is silent at the others. -/
theorem scores_clockLayer_eq (summands : Finset G) (x c q : G) :
    (clockLayer summands).scores x c q = (tableLayer (univ ×ˢ summands)).scores x c q := by
  rw [scores_clockLayer, scores_tableLayer]
  simp

/-- **What it costs to stay silent at one pair**: `√(1 - 1 / |G|)` more than the clock at most. The
layer leads by `1` at every other pair, is silent at this one, and is no clock.

So a preference of the size for right answers at hidden pairs, where there is one, is worth at most
one unit of the price for each hidden pair. For 97 remainders the clock costs about 945.5. -/
theorem exists_one_silent [Nontrivial G] (pair : G × G) :
    ∃ layer : Layer G, layer.Leads {pair}ᶜ ∧ (∀ q, layer.scores pair.1 pair.2 q = 0) ∧
      ¬ layer.Leads univ ∧ ¬ layer.IsClock ∧
      layer.price = (clockLayer (univ : Finset G)).price + √(1 - 1 / (Fintype.card G : ℝ)) := by
  obtain ⟨layer, same, price⟩ := exists_same_scores ({pair}ᶜ : Finset (G × G))
  obtain ⟨step, step_ne⟩ := exists_ne (0 : G)
  have silent : ∀ q, layer.scores pair.1 pair.2 q = 0 := fun q => by
    rw [same, scores_tableLayer]
    simp
  have leads : layer.Leads {pair}ᶜ := (leads_tableLayer _).of_scores_eq same
  have fails : ¬ layer.Leads univ := fun all => by
    have h := all pair (mem_univ _) (pair.1 + pair.2 + step) (by simpa using step_ne)
    rw [silent, silent] at h
    norm_num at h
  have nonempty : ({pair}ᶜ : Finset (G × G)).Nonempty :=
    ⟨pair + (step, 0), by simpa [Prod.ext_iff] using step_ne⟩
  refine ⟨layer, leads, silent, fails, fun clock => fails (clock.leads_univ nonempty leads), ?_⟩
  rw [price, price_clockLayer, card_univ]
  simp

example := exists_same_scores_decay (G := ZMod 5) (by rw [ZMod.card]; decide) {(0, 0)}ᶜ

example := exists_same_scores_real (G := ZMod 5) (by rw [ZMod.card]; decide) {(0, 0)}ᶜ

example :=
  haveI : Nontrivial (ZMod 5) := ⟨0, 1, by decide⟩
  exists_one_silent ((0, 0) : ZMod 5 × ZMod 5)

end Transformer.TwoBases.TablePrice
