module

public import Mathlib.Analysis.Complex.ExponentialBounds
public import Transformer.CapriMilli.V3.StaysRates

/-!
# The seen triples stay right: the seen half, and what the recorded runs say

Source: `experiments/capri_milli_mixed/src/model.rs`, `engine.rs` and `data.rs` (`Divide::hiding`),
the network, the AdamW and the seen half of the ten seeds of
`experiments/capri_milli_convergence/task.md`. The arithmetic is real, and every update sees all
seen triples.

`seenHalf_right_while` and `seenHalf_right_while_rates` are the theorems of `StaysWhile` and
`StaysRates` for `N = 451632` seen triples, with `N log 2 / N` rounded down to `0.693`, so that the
margin is chosen. **That their conditions can hold is not proved** for this many triples at the
decay `0.01`: no weights are known here that meet them. `StaysIdle` has a case with `9312` triples,
and `StaysStart` one with any seen triples and a smaller decay.

**Where the recorded runs meet the condition of the first.** These numbers are read from the weight
files; `experiments/capri_milli_convergence/tracks/stays-right.md` has the program and the tables.
Every file of the recipe is in the box, with `bound = 128` and starts below `50`.

* **Three of the `100` files of the ten seeds have a loss that is low enough**, those after the last
  update of the seeds `2`, `5` and `7`. From there the penalty could fall by `72`, `136` and `90`,
  out of `332`, `383` and `391`, and `seenHalf_right_while_rates` reaches as far as rates that add
  up to `0.034`, `0.060` and `0.039`; those of a whole training add up to `4168`. But nothing is
  recorded after these files, so the condition holds between no two files of a run. None of the
  `992` files of the runs `s100` to `s131` has such a loss.
* **Before the end the answers of the ten seeds do not stay right.** In each of their `80` files
  after `50000` to `400000` updates some seen triples are wrong, `5` at the least. The cooldown
  begins after `396942`.
* **Where the condition does hold between files, answers are lost all the same.** This is the seed
  `9` of the ten runs with the rate `0.003` and the decay `0.1`; `activationRun_right_while_penalty`
  has the condition for them. The file after `300000` updates meets it with every later one. The
  loss and `ε` times the whole penalty are together at `0.976` of `log 2 / N` there; the energy of
  `activationRun_keeps_right` has the memory of the past steps besides, which no file tells. After
  `350000` and `400000` updates `77` and `299` seen triples are wrong, and after the last one none.

So that run is no case of these theorems. It has drawn batches and rounded arithmetic, and a rate
far above the `rateBound` that the proof gives (`StaysMemory`); which of the three matters was not
tested. These theorems do not say why the last networks are right, after a cooldown in which
the rate falls to `0`. `Transformer.TwoBases.Cooldown` has a model of that.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Grokking.FlatSpectrum.DivisionSum (Question answer)
open Landscape.Neural (silu)

/-- **The seen half stays right while its loss and the fall of the penalty leave room**: for the
network, the constants and the schedule of the ten seeds and any `451632` seen triples, for every
small peak rate and every start in the decay box. If after `first` the loss of all of them together,
and `0.00451632` times what the penalty has lost by the update `later`, are at most `0.693`, then
after `later` an offset or a gain has passed `bound` or all of them are right.

`rateBound` depends on `seen`, on `startRadius` and on `bound`. That the condition on the loss and
the penalty can hold for this many triples is not proved. -/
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

/-- **The seen half stays right until the rates have added up to more than the weights allow.** As
`seenHalf_right_while`, for the offsets and the gains of the start at most `freeRadius`, with two
changes. In place of what the penalty has lost by the update `later` stands the most that it can
have lost: its speed at the weights after `first` times the sum of the rates since then. And no
offset or gain has to be watched, while all rates up to `later` add up to at most `total`.

`rateBound` depends on `seen`, on both radii and on `total`. That the condition on the loss and the
rates can hold for this many triples is not proved. -/
theorem seenHalf_right_while_rates {seen : Finset Question} (half : seen.card = 451632)
    {startRadius : ℝ} (radius_lt : startRadius < 100) (freeRadius total : ℝ) :
    ∃ rateBound > 0, ∀ rate, 0 ≤ rate → rate ≤ rateBound →
      ∀ (updates : ℕ) (start : Weights trainedShape),
      (∀ coordinate, |start coordinate| ≤ if decays coordinate then startRadius else freeRadius) →
      let run := seedRun seen rate updates start
      ∀ first later, first ≤ later → seedRateSum rate updates 0 later ≤ total →
        451632 * meanLossWith (shape := trainedShape) silu seen (WithLp.toLp 2 (run first).params) +
          0.00451632 *
            (seedPenaltySpeed (run first).params * seedRateSum rate updates first later) ≤ 0.693 →
        ∀ question ∈ seen,
          LargestLogitWith (shape := trainedShape) silu (run later).params question := by
  obtain ⟨rateBound, rateBound_pos, right⟩ := seedRun_right_while_rates seen radius_lt freeRadius
    total (margin := (Real.log 2 - 0.693) / 451632) (by
      have := Real.log_two_gt_d9
      refine div_pos (by norm_num at this ⊢; linarith) (by norm_num))
  refine ⟨rateBound, rateBound_pos, fun rate rate_nonneg rate_le updates start near => ?_⟩
  intro run first later after short small
  refine right rate rate_nonneg rate_le updates start near first later after short ?_
  rw [half]
  change meanLossWith (shape := trainedShape) silu seen (WithLp.toLp 2 (run first).params) + _ + _ ≤
    Real.log 2 / ((451632 : ℕ) : ℝ)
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

/-! The witnesses: a seen half, starts with no number above `50`, and `128` as the bound of the
offsets and the gains, or rates that add up to at most `1`. They show that such a seen half exists,
and not that the condition on the loss can hold for it. -/

example : ∃ seen : Finset Question, seen.card = 451632 ∧ ∃ rate > 0,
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
  exact ⟨seen, half, rate, rate_pos, fun start small =>
    right rate rate_pos.le le_rfl 441047 start fun coordinate _ => small coordinate⟩

example : ∃ seen : Finset Question, seen.card = 451632 ∧ ∃ rate > 0,
    ∀ start : Weights trainedShape, (∀ coordinate, |start coordinate| ≤ 50) →
      let run := seedRun seen rate 441047 start
      ∀ first later, first ≤ later → seedRateSum rate 441047 0 later ≤ 1 →
        451632 * meanLossWith (shape := trainedShape) silu seen (WithLp.toLp 2 (run first).params) +
          0.00451632 * (seedPenaltySpeed (run first).params * seedRateSum rate 441047 first later) ≤
            0.693 →
        ∀ question ∈ seen,
          LargestLogitWith (shape := trainedShape) silu (run later).params question := by
  obtain ⟨seen, -, half, -, -⟩ := exists_seenHalf
  obtain ⟨rate, rate_pos, right⟩ := seenHalf_right_while_rates half (startRadius := 50)
    (by norm_num) 50 1
  exact ⟨seen, half, rate, rate_pos, fun start small => right rate rate_pos.le le_rfl 441047 start
    fun coordinate => (small coordinate).trans_eq (ite_self _).symm⟩

end Transformer.CapriMilli.V3
