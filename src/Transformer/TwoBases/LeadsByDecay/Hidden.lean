module

public import Transformer.TwoBases.HiddenPairs.DecayLeadsRecorded
public import Transformer.TwoBases.LeadsByDecay.AllSeen

/-!
# With pairs hidden: a layer much cheaper than every clock would be wrong at a hidden pair

Source: `experiments/capri_milli_mixed/README.md`, § *Weight decay and the hidden pairs*. The layer is asked
to lead by `1` at the seen pairs, and nothing is asked of the hidden ones. Of `|G|²` pairs `n` are seen.

The clock of `Waves` has the weight decay of the layer and the mean of its leads over all pairs, the hidden
ones too. If the layer is right at every hidden pair, by however little, this mean is at least `n / |G|²`, and
the clock made louder by the cube root leads by `1`.

* `exists_clock_of_mean_leads`: so for a layer whose mean leads are at least `share` there is a clock that
  leads by `1` at every pair with `share ^ (-2/3)` times its weight decay.
* `exists_clock_of_right`: **a layer that leads by `1` at the seen pairs and is right at the hidden ones has a
  clock beside it with at most `(|G|² / n) ^ (2/3)` times its weight decay.** The other way round, a layer that
  is cheaper than that against every clock is wrong at some hidden pair.
* `exists_clock_of_right_of_few_hidden`, `exists_clock_of_right_of_recorded`: with at most `500` pairs hidden
  modulo 97, as each recorded seed hides them, such a layer has at least `0.964` of the weight decay of some
  clock.

**What it does not say.** That such a cheaper layer exists, or that the layer of least weight decay for the seen pairs
is right at the hidden ones. For the runs the theorem leaves the least layer a room of 3.6 percent below the clocks,
in which it may be right or wrong. Of the hidden set only the number is used, and by the number alone the room cannot be
closed: with one whole row hidden, `97` pairs, some wrong layer is cheaper than every clock (`HiddenRow`). With pairs
on every row, column and answer seen a cheaper layer exists modulo 7, with 12 of 49 pairs hidden (`OtherGroup`) and with
real weights and one hidden pair (`SevenWrong`). For random hidden pairs in the share of the runs none was found
(`experiments/capri_milli_convergence/tracks/leads-by-decay.md`).
-/

@[expose] public section

namespace Transformer.TwoBases.LeadsByDecay

open Finset
open Transformer.TwoBases.HiddenPairs
open Transformer.TwoBases.SelfFound
open Transformer.TwoBases.TablePrice

/-- The layer with all weights multiplied by one number. -/
noncomputable def louder {G : Type*} (factor : ℝ) (layer : Layer G) : Layer G where
  width := layer.width
  left j x := factor * layer.left j x
  right j c := factor * layer.right j c
  out j q := factor * layer.out j q

lemma scores_louder {G : Type*} (factor : ℝ) (layer : Layer G) (x c q : G) :
    (louder factor layer).scores x c q = ((factor ^ 3 : ℝ) : ℂ) * layer.scores x c q := by
  simp only [Layer.scores, unitScores, louder, mul_sum]
  refine sum_congr rfl fun j _ => ?_
  push_cast
  ring

lemma isReal_louder {G : Type*} {factor : ℝ} {layer : Layer G} (real : layer.IsReal) :
    (louder factor layer).IsReal := fun unit x => by
  obtain ⟨left, right, out⟩ := real unit x
  simp [louder, left, right, out]

variable {G : Type*} [AddCommGroup G]

/-- At none of these pairs does a candidate have a larger score than the right answer. A tie is allowed. -/
def NotWrongOn (layer : Layer G) (pairs : Finset (G × G)) : Prop :=
  ∀ pair ∈ pairs, ∀ answer,
    (layer.scores pair.1 pair.2 answer).re ≤ (layer.scores pair.1 pair.2 (pair.1 + pair.2)).re

/-- Where a layer leads by `1` it is not wrong. -/
lemma notWrongOn_of_leads {layer : Layer G} {pairs : Finset (G × G)} (leads : layer.Leads pairs) :
    NotWrongOn layer pairs := fun pair member answer => by
  by_cases same : answer = pair.1 + pair.2
  · rw [same]
  · linarith [leads pair member answer same]

variable [Fintype G]

omit [AddCommGroup G] in
lemma decay_nonneg (layer : Layer G) : 0 ≤ layer.decay :=
  sum_nonneg (s := (univ : Finset (Fin layer.width))) fun _ _ => by positivity

omit [AddCommGroup G] in
lemma decay_louder {factor : ℝ} (nonneg : 0 ≤ factor) (layer : Layer G) :
    (louder factor layer).decay = factor ^ 2 * layer.decay := by
  simp only [Layer.decay, weightDecay, louder, Layer.smul_size factor nonneg, mul_sum]
  exact sum_congr rfl fun j _ => by ring

/-- **A layer whose leads are at least `share` on the mean over all pairs**, against the candidates at each
distance from the answer, has beside it a clock that leads by `1` at every pair with `share ^ (-2/3)` times
its weight decay. -/
theorem exists_clock_of_mean_leads {layer : Layer G} {share : ℝ} (positive : 0 < share)
    (mean : ∀ distance, distance ≠ 0 → share * (Fintype.card G : ℝ) ^ 2 ≤
      ∑ pair, (scoresByDistance layer pair 0 - scoresByDistance layer pair distance)) :
    ∃ clock : Layer G, clock.IsClock ∧ clock.Leads univ ∧
      share ^ (2 / 3 : ℝ) * clock.decay = layer.decay := by
  set factor := (share ^ (1 / 3 : ℝ))⁻¹ with factor_def
  have root_pos : 0 < share ^ (1 / 3 : ℝ) := Real.rpow_pos_of_pos positive _
  have cube : factor ^ 3 = share⁻¹ := by rw [factor_def, inv_pow, rpow_third_cube positive.le]
  obtain ⟨function, value⟩ := isClock_byWaves layer
  refine ⟨louder factor (byWaves layer), ⟨fun distance => ((factor ^ 3 : ℝ) : ℂ) * function distance,
    fun x c q => by rw [scores_louder, value]⟩, ?_, ?_⟩
  · rw [leads_iff_scoresByDistance]
    intro pair _ distance other
    have card_pos : (0 : ℝ) < (Fintype.card G : ℝ) ^ 2 :=
      pow_pos (by exact_mod_cast Fintype.card_pos) 2
    have loud (distance : G) : scoresByDistance (louder factor (byWaves layer)) pair distance =
        share⁻¹ * ((∑ other, scoresByDistance layer other distance) / (Fintype.card G : ℝ) ^ 2) := by
      rw [← scoresByDistance_byWaves layer pair, scoresByDistance, scores_louder, Complex.re_ofReal_mul,
        cube, scoresByDistance]
    have h := mean distance other
    rw [sum_sub_distrib, ← le_div_iff₀ card_pos, sub_div] at h
    have scaled := mul_le_mul_of_nonneg_left h (inv_pos.mpr positive).le
    rw [inv_mul_cancel₀ positive.ne', mul_sub] at scaled
    rw [loud, loud]
    linarith
  · have square : share ^ (2 / 3 : ℝ) = (share ^ (1 / 3 : ℝ)) ^ 2 := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul positive.le]
      norm_num
    rw [decay_louder (inv_pos.mpr root_pos).le, decay_byWaves, square, inv_pow, ← mul_assoc,
      mul_inv_cancel₀ (pow_pos root_pos 2).ne', one_mul]

/-- **A layer that leads by `1` at the seen pairs and is right at the hidden ones is not much cheaper than all
clocks.** Some clock leads by `1` at every pair with `(|G|² / n) ^ (2/3)` times its weight decay, where `n` is
the number of the seen pairs. At a hidden pair no candidate may beat the right answer; it need not lead. The
weights are complex, so real ones are covered, and the clock is a complex one. -/
theorem exists_clock_of_right [DecidableEq G] {layer : Layer G} {seen : Finset (G × G)}
    (nonempty : seen.Nonempty) (leads : layer.Leads seen) (right : NotWrongOn layer seenᶜ) :
    ∃ clock : Layer G, clock.IsClock ∧ clock.Leads univ ∧
      (#seen / (Fintype.card G : ℝ) ^ 2) ^ (2 / 3 : ℝ) * clock.decay = layer.decay := by
  have card_pos : (0 : ℝ) < (Fintype.card G : ℝ) ^ 2 := pow_pos (by exact_mod_cast Fintype.card_pos) 2
  refine exists_clock_of_mean_leads (div_pos (by exact_mod_cast nonempty.card_pos) card_pos)
    fun distance other => ?_
  rw [div_mul_cancel₀ _ card_pos.ne', ← sum_add_sum_compl seen]
  have seen_part : (#seen : ℝ) ≤
      ∑ pair ∈ seen, (scoresByDistance layer pair 0 - scoresByDistance layer pair distance) := by
    rw [card_eq_sum_ones, Nat.cast_sum, Nat.cast_one]
    refine sum_le_sum fun pair member => ?_
    linarith [leads_iff_scoresByDistance.mp leads pair member distance other]
  have hidden_part : 0 ≤ ∑ pair ∈ seenᶜ,
      (scoresByDistance layer pair 0 - scoresByDistance layer pair distance) := by
    refine sum_nonneg fun pair member => sub_nonneg.mpr ?_
    simpa only [scoresByDistance, zero_add] using right pair member _
  linarith

/-- **At most `500` pairs modulo 97 hidden.** A layer that leads by `1` at the other pairs and is right at the
hidden ones has at least `0.964` of the weight decay of some clock that leads by `1` at every pair. So a layer
that needs less than `0.964` of what every such clock needs is wrong at a hidden pair. It is not said
that there is a layer like this. -/
theorem exists_clock_of_right_of_few_hidden {hidden : Finset (ZMod 97 × ZMod 97)} (few : #hidden ≤ 500)
    {layer : Layer (ZMod 97)} (leads : layer.Leads hiddenᶜ) (right : NotWrongOn layer hidden) :
    ∃ clock : Layer (ZMod 97), clock.IsClock ∧ clock.Leads univ ∧
      964 / 1000 * clock.decay ≤ layer.decay := by
  have total := card_add_card_compl hidden
  rw [Fintype.card_prod, ZMod.card] at total
  have count : 8909 ≤ #hiddenᶜ := by omega
  obtain ⟨clock, is_clock, clock_leads, decay⟩ := exists_clock_of_right
    (card_pos.mp (by omega)) leads (by rwa [compl_compl])
  refine ⟨clock, is_clock, clock_leads, le_of_le_of_eq ?_ decay⟩
  refine mul_le_mul_of_nonneg_right ?_ (decay_nonneg clock)
  refine le_of_pow_le_pow_left₀ three_ne_zero (by positivity) ?_
  rw [rpow_two_thirds_cube (by positivity), ZMod.card]
  have many : (8909 : ℝ) ≤ #hiddenᶜ := by exact_mod_cast count
  calc (964 / 1000 : ℝ) ^ 3 ≤ (8909 / 97 ^ 2) ^ 2 := by norm_num
    _ ≤ _ := by push_cast; gcongr

/-- The pairs that a recorded seed hides are such a set. -/
theorem exists_clock_of_right_of_recorded {seed : ℕ} (recorded : seed < 10) {layer : Layer (ZMod 97)}
    (leads : layer.Leads (drawnPairs seed)ᶜ) (right : NotWrongOn layer (drawnPairs seed)) :
    ∃ clock : Layer (ZMod 97), clock.IsClock ∧ clock.Leads univ ∧
      964 / 1000 * clock.decay ≤ layer.decay :=
  exists_clock_of_right_of_few_hidden (card_drawnPairs recorded).le leads right

/-! The witnesses: tables, with a unit for each seen pair and silent at the hidden ones. They are no clocks. -/

lemma notWrongOn_tableLayer [DecidableEq G] (hidden : Finset (G × G)) : NotWrongOn (tableLayer hiddenᶜ) hidden :=
  fun pair member answer => by simp [scores_tableLayer, member]

/-- With every pair seen the mean lead of the table is `1`, so half of it is less. -/
example : ∃ clock : Layer (ZMod 5), clock.IsClock ∧ clock.Leads univ ∧ (1 / 2 : ℝ) ^ (2 / 3 : ℝ) * clock.decay =
    (tableLayer (univ : Finset (ZMod 5 × ZMod 5))).decay :=
  exists_clock_of_mean_leads (by norm_num) fun distance other => by
    have leads := card_nsmul_le_sum univ _ 1 fun pair _ => le_sub_iff_add_le'.mpr
      (leads_iff_scoresByDistance.mp (leads_tableLayer (univ : Finset (ZMod 5 × ZMod 5))) pair (mem_univ _)
        distance other)
    refine le_trans ?_ leads
    norm_num [card_univ, ZMod.card]

example : ∃ clock : Layer (ZMod 3), clock.IsClock ∧ clock.Leads univ ∧
    (#({(0, 1), (1, 1), (2, 0)} : Finset (ZMod 3 × ZMod 3)) / (Fintype.card (ZMod 3) : ℝ) ^ 2) ^
      (2 / 3 : ℝ) * clock.decay = (tableLayer ({(0, 1), (1, 1), (2, 0)} : Finset (ZMod 3 × ZMod 3))).decay :=
  exists_clock_of_right (by simp) (leads_tableLayer _) <| by
    simpa only [compl_compl] using notWrongOn_tableLayer ({(0, 1), (1, 1), (2, 0)} : Finset (ZMod 3 × ZMod 3))ᶜ

example : ∀ seed < 10, ∃ clock : Layer (ZMod 97), clock.IsClock ∧ clock.Leads univ ∧
    964 / 1000 * clock.decay ≤ (tableLayer (drawnPairs seed)ᶜ).decay := fun seed recorded =>
  exists_clock_of_right_of_recorded recorded (leads_tableLayer _) (notWrongOn_tableLayer (drawnPairs seed))

end Transformer.TwoBases.LeadsByDecay
