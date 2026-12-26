module

public import Mathlib.Analysis.Complex.ExponentialBounds
public import Transformer.CapriMilli.V3.ExistsNearby
public import Transformer.CapriMilli.V3.ExistsSilu
public import Transformer.CapriMilli.V3.StaysWhile

/-!
# The seen triples stay right: the seen half, and what the recorded runs say

Source: `experiments/capri_milli_mixed/src/model.rs`, `engine.rs` and `data.rs` (`Divide::hiding`),
the network, the AdamW and the seen half of the ten seeds of
`experiments/capri_milli_convergence/task.md`. The arithmetic is real, and every update sees all
seen triples.

`seenHalf_right_while` is `seedRun_right_while` for `N = 451632` seen triples, with `N log 2 / N`
rounded down to `0.693`, so that the margin is chosen: if `N` times the loss after `first`, and
`N ε = 0.00451632` times the fall of the penalty since then, are together at most `0.693`, all `N`
are right, or an offset or a gain has passed `bound`.

**Where the recorded runs meet the condition.** These numbers are read from the weight files and not
proved; `experiments/capri_milli_convergence/tracks/stays-right.md` has the program and the tables.
Every file of the recipe is in the box, with `bound = 128` and starts below `50`.

* **Three of the `100` files of the ten seeds have a loss that is low enough**, those after the last
  update of the seeds `2`, `5` and `7`. From there the penalty could fall by `72`, `136` and `90`,
  out of `332`, `383` and `391`. But nothing is recorded after them, so the condition holds between
  no two files of a run. None of the `992` files of the runs `s100` to `s131` has such a loss.
* **Before the end the answers of the ten seeds do not stay right.** In each of their `80` files
  after `50000` to `400000` updates some seen triples are wrong, `5` at the least. The cooldown
  begins after `396942`.
* **Where the condition does hold between files, answers are lost all the same.** This is the seed
  `9` of the ten runs with the rate `0.003` and the decay `0.1`; `activationRun_right_while_penalty`
  has the condition for them. The file after `300000` updates meets it with every later one, and
  even the loss and `ε` times the whole penalty are together below `log 2 / N` there, as
  `activationRun_keeps_right` asks. After `350000` and `400000` updates `77` and `299` seen triples
  are wrong, and after the last one none.

So that run is no case of these theorems. It has a rate that need not be below `rateBound`, drawn
batches and rounded arithmetic; which of the three matters was not tested. Why the last networks
are right, after a cooldown in which the rate falls to `0`, is not explained.

**The condition can hold.** `exists_start_right_while` has a start that is right on all `903264`
triples, for a decay below some bound that is not computed, and any set of seen triples. For the
decay `0.01` of the seeds and their seen half no weights are proved here to meet the condition; the
three files meet it by measurement. `StaysIdle` has a case with that decay and `9312` triples.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Grokking.FlatSpectrum.DivisionSum (Question answer)
open Grokking.Protocol.AdamConvergence
open Landscape.Neural (analyticAt_silu silu)

/-- **The seen half stays right while its loss and the fall of the penalty leave room**: for the
network, the constants and the schedule of the ten seeds and any `451632` seen triples, for every
small peak rate and every start in the decay box. If after `first` the loss of all of them together,
and `0.00451632` times what the penalty has lost by the update `later`, are at most `0.693`, then
after `later` an offset or a gain has passed `bound` or all of them are right. -/
theorem seenHalf_right_while {seen : Finset Question} (half : seen.card = 451632) {startRadius : ℝ}
    (radius_lt : startRadius < 100) (bound : ℝ) :
    ∃ rateBound > 0, ∀ rate, 0 ≤ rate → rate ≤ rateBound →
      ∀ (updates : ℕ) (start : Weights trainedShape),
      (∀ coordinate, decays coordinate → |start coordinate| ≤ startRadius) →
      let run := seedRun seen rate updates start
      ∀ first later, first ≤ later →
        451632 * meanLossWith (shape := trainedShape) silu seen (WithLp.toLp 2 (run first).params) +
          0.00451632 * (seedPenalty (run first).params - seedPenalty (run later).params) ≤ 0.693 →
        (∃ past ≤ later, ∃ coordinate, ¬ decays coordinate ∧
          bound < |(run past).params coordinate|) ∨
        ∀ question ∈ seen,
          LargestLogitWith (shape := trainedShape) silu (run later).params question := by
  obtain ⟨rateBound, rateBound_pos, right⟩ := seedRun_right_while seen radius_lt bound
    (margin := (Real.log 2 - 0.693) / 451632) (by
      have := Real.log_two_gt_d9
      refine div_pos (by norm_num at this ⊢; linarith) (by norm_num))
  refine ⟨rateBound, rateBound_pos, fun rate rate_nonneg rate_le updates start near => ?_⟩
  intro run first later after small
  refine right rate rate_nonneg rate_le updates start near first later after ?_
  rw [half]
  change _ ≤ 10 ^ 8 * (Real.log 2 / ((451632 : ℕ) : ℝ) - meanLossWith (shape := trainedShape) silu
    seen (WithLp.toLp 2 (run first).params) - _)
  push_cast
  norm_num at small ⊢
  linarith

/-- Pairs whose second part is in a given set, as many as wanted while there are enough. -/
private theorem exists_pairs {first second : Type*} [Fintype first] (allowed : Finset second)
    {count : ℕ} (enough : count ≤ Fintype.card first * allowed.card) :
    ∃ chosen : Finset (first × second), chosen.card = count ∧
      ∀ pair ∈ chosen, pair.2 ∈ allowed := by
  obtain ⟨chosen, inside, card_chosen⟩ := Finset.exists_subset_card_eq
    (enough.trans_eq (by rw [Finset.card_product, Finset.card_univ] :
      Fintype.card first * allowed.card =
        (Finset.univ ×ˢ allowed : Finset (first × second)).card))
  exact ⟨chosen, card_chosen, fun pair member => (Finset.mem_product.1 (inside member)).2⟩

attribute [local instance] Grokking.FlatSpectrum.DivisionSum.fact97 in
/-- A set of seen triples as those of the ten seeds exists: `451632` triples of which none has one
of `500` hidden pairs `(a / b, c)`. Here the hidden pairs have one of six summands. -/
theorem exists_seenHalf : ∃ (seen : Finset Question) (hidden : Finset (ZMod 97 × ZMod 97)),
    seen.card = 451632 ∧ hidden.card = 500 ∧
      ∀ question ∈ seen, (question.1.1 / (question.1.2 : ZMod 97), question.2) ∉ hidden := by
  obtain ⟨few, -, six⟩ := Finset.exists_subset_card_eq (s := (Finset.univ : Finset (ZMod 97)))
    (n := 6) (by rw [Finset.card_univ, ZMod.card]; norm_num)
  obtain ⟨hidden, card_hidden, inside⟩ := exists_pairs (first := ZMod 97) few (count := 500)
    (by rw [ZMod.card, six]; norm_num)
  obtain ⟨seen, card_seen, away⟩ := exists_pairs (first := ZMod 97 × (ZMod 97)ˣ) fewᶜ
    (count := 451632) (by
      rw [Fintype.card_prod, ZMod.card, ZMod.card_units_eq_totient,
        Nat.totient_prime (by norm_num), Finset.card_compl, ZMod.card, six]
      norm_num)
  exact ⟨seen, hidden, card_seen, card_hidden, fun question member hides =>
    Finset.mem_compl.1 (away question member) (inside _ hides)⟩

/-- **From some start a training keeps all its seen triples right while the penalty has fallen by at
most `70`, and these may be all `903264`.** The network, `β` and `ε` are those of the ten seeds. The
decay is any below some bound that is not computed, and the schedule any with small rates. The start
is written by hand and answers everything right already. -/
theorem exists_start_right_while : ∃ start : Weights trainedShape,
    (∀ band, start (.offset band) = 0) ∧ (∀ block head, start (.gain block head) = 1) ∧
    ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound → ∀ seen : Finset Question,
      ∃ rateBound > 0, ∀ rates : ℕ → ℝ, (∀ update, 0 ≤ rates update ∧ rates update ≤ rateBound) →
        let run := scheduledAdamRun rates (coordinateDecay decay decays) (9 / 10) (49 / 50)
          (1 / 10 ^ 8) (fun _ => programFieldWith (shape := trainedShape) silu seen) start
        ∀ later, decayedPenalty (shape := trainedShape) decay start -
            decayedPenalty (shape := trainedShape) decay (run later).params ≤ 70 →
          (∃ past ≤ later, ∃ coordinate, ¬ decays coordinate ∧
            128 < |(run past).params coordinate|) ∨
          ∀ question ∈ seen,
            LargestLogitWith (shape := trainedShape) silu (run later).params question := by
  have tiny : 96 * Real.exp (-32) < 1 / 10 ^ 8 := by
    have large : (5 / 2 : ℝ) ^ 32 ≤ Real.exp 32 := by
      rw [show (32 : ℝ) = (32 : ℕ) * 1 by norm_num, Real.exp_natCast_mul]
      exact pow_le_pow_left₀ (by norm_num) (by linarith [Real.exp_one_gt_d9]) _
    rw [Real.exp_neg, ← div_eq_mul_inv, div_lt_iff₀ (Real.exp_pos _)]
    norm_num at large ⊢
    linarith
  obtain ⟨start, offsets, gains, loss_le⟩ := exists_seed_weights_loss tiny
  refine ⟨start, offsets, gains, 1 / (‖start‖ + 1), by positivity,
    fun decay decay_pos decay_lt seen => ?_⟩
  have inside : decay * ‖start‖ < 1 := by
    rw [lt_div_iff₀ (by positivity)] at decay_lt
    linarith
  obtain ⟨rateBound, rateBound_pos, right⟩ := activationRun_right_while_penalty
    (shape := trainedShape) analyticAt_silu seen (beta1 := 9 / 10) (beta2 := 49 / 50)
    (eps := 1 / 10 ^ 8) (margin := 1 / 10 ^ 8) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) decay_pos inside 128 (by norm_num)
  refine ⟨rateBound, rateBound_pos, fun rates rates_mem => ?_⟩
  intro run later fallen
  rcases seen.eq_empty_or_nonempty with rfl | nonempty
  · exact Or.inr fun question member => absurd member (Finset.notMem_empty question)
  refine right rates rates_mem _ (isMinibatchPath_scheduledAdamRun _ _ _ _ _ _ _)
    (fun coordinate _ => norm_le_pi_norm start coordinate) 0 later (Nat.zero_le _)
      (fallen.trans ((le_div_iff₀ (by norm_num)).2 ?_))
  have threshold := threshold_le nonempty
  have loss_small := loss_le seen
  have := Real.log_two_gt_d9
  change _ ≤ Real.log 2 / _ - meanLossWith (shape := trainedShape) silu seen (WithLp.toLp 2 start) -
    1 / 10 ^ 8
  norm_num at this loss_small ⊢
  linarith

/-! The witness of `seenHalf_right_while`: a seen half, starts of size at most `50`, and `128` as
the bound of the offsets and the gains. -/

example : ∃ (seen : Finset Question) (rate : ℝ), seen.card = 451632 ∧ 0 < rate ∧
    ∀ start : Weights trainedShape, (∀ coordinate, |start coordinate| ≤ 50) →
      let run := seedRun seen rate 441047 start
      ∀ first later, first ≤ later →
        451632 * meanLossWith (shape := trainedShape) silu seen (WithLp.toLp 2 (run first).params) +
          0.00451632 * (seedPenalty (run first).params - seedPenalty (run later).params) ≤ 0.693 →
        (∃ past ≤ later, ∃ coordinate, ¬ decays coordinate ∧
          128 < |(run past).params coordinate|) ∨
        ∀ question ∈ seen,
          LargestLogitWith (shape := trainedShape) silu (run later).params question := by
  obtain ⟨seen, -, half, -, -⟩ := exists_seenHalf
  obtain ⟨rate, rate_pos, right⟩ := seenHalf_right_while half (startRadius := 50) (by norm_num) 128
  exact ⟨seen, rate, half, rate_pos, fun start small =>
    right rate rate_pos.le le_rfl 441047 start fun coordinate _ => small coordinate⟩

end Transformer.CapriMilli.V3
