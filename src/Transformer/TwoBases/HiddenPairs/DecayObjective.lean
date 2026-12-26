module

public import Transformer.TwoBases.HiddenPairs.DecayNear
public import Transformer.TwoBases.HiddenPairs.Readable

/-!
# With a small coefficient on the weight decay readable hidden pairs are nearly right

Source: `experiments/capri_milli_mixed/README.md`, § *Weight decay and the hidden pairs*, and the argument
for `experiments/hidden_pair_margin/README.md`, § *The theorem to aim at*, for product units. `DecayLeast`
speaks of layers that fit the seen pairs exactly. Training lowers a sum: half the squared errors of the seen
pairs plus `decay` times the squares of all weights. A layer that is best for this sum is no worse than the
clock, whose value is `decay · 3 |G| ^ (4/3)`.

* `norm_error_le_of_objective`: let the seen pairs carry balanced weights and a `Trade` for the hidden pair, and
  let the two be steady together at `part`, as in `NearLeast`. **With a positive `decay` and
  `750 · decay · |G| ^ (4/3) ≤ 1` a layer that is no worse than the clock for the sum has at the hidden pair,
  for every candidate, an error of at most `9/4 · decay · |G| ^ (4/3) / part`.** The bound goes to `0` with the
  decay, in proportion to it.
* `lead_pos_of_readable_of_objective`: so with a small positive `decay` it answers every pair right, when every
  hidden pair is `Readable` with one number `factor`. `DecayObjectiveSets` has sets and numbers.

`SmallWeightDecay` has such a bound for a few hidden pairs only, for it goes through the cost.

**What it does not say.** That training makes the sum as small as the clock does. The loss is the sum of the
squared errors and not the cross-entropy, and the decay is in the loss and not taken off the weights as
AdamW does. No trade is given here for the hidden pairs of one line (`HiddenLine`). At `decay = 0` nothing
follows, for then every layer that fits the seen pairs is a best one.
-/

@[expose] public section

namespace Transformer.TwoBases.HiddenPairs

open Finset
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {seen : Finset (G × G)}
  {weight trade : G → G → ℝ} {spread reach part decay factor : ℝ} {k : Type*} [Fintype k]
  {left right out : k → G → ℂ} {pair : G × G}

/-- A layer that is no worse than the clock has a small misfit. -/
lemma misfit_le_of_objective (decay_pos : 0 < decay)
    (decay_small : 750 * (decay * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ)) ≤ 1)
    (objective : misfit seen left right out / 2 + decay * weightDecay left right out ≤
      decay * (3 * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ))) :
    misfit seen left right out ≤ 1 / 125 := by
  have nonneg : 0 ≤ decay * weightDecay left right out :=
    mul_nonneg decay_pos.le (sum_nonneg fun j _ => by positivity)
  linarith

/-- **How far a hidden pair can be from its label, with a small coefficient on the weight decay.** The seen
pairs carry balanced weights and a trade for the hidden pair, and the two are steady together at this `part`:
`(spread + part · reach)² + 2 (spread + part · reach) ≤ 1`. The `decay` is positive, with
`750 · decay · |G| ^ (4/3) ≤ 1`. For a layer for which half the misfit of the seen pairs plus `decay` times the
squares of all weights is at most the value of the clock, `part` times each error at the hidden pair is at
most `9/4 · decay · |G| ^ (4/3)`. It says nothing when `part` is `0`. -/
theorem norm_error_le_of_objective (balanced : Balanced seen weight) (traded : Trade seen pair trade)
    (outside : pair ∉ seen) (spread_nonneg : 0 ≤ spread) (reach_nonneg : 0 ≤ reach)
    (part_nonneg : 0 ≤ part)
    (small : (spread + part * reach) ^ 2 + 2 * (spread + part * reach) ≤ 1)
    (steady : SteadyTogether spread reach weight trade) (decay_pos : 0 < decay)
    (decay_small : 750 * (decay * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ)) ≤ 1)
    (objective : misfit seen left right out / 2 + decay * weightDecay left right out ≤
      decay * (3 * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ))) (candidate : G) :
    part * ‖error left right out pair.1 pair.2 candidate‖ ≤
      9 / 4 * (decay * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ)) := by
  have card_ge : (1 : ℝ) ≤ Fintype.card G := Nat.one_le_cast.mpr Fintype.card_pos
  have card_pos : (0 : ℝ) < Fintype.card G := by linarith
  have root_ge : 1 ≤ √(Fintype.card G) := Real.one_le_sqrt.mpr card_ge
  have third_pos := Real.rpow_pos_of_pos card_pos (1 / 3 : ℝ)
  have misfit_small := misfit_le_of_objective decay_pos decay_small objective
  have misfit_root := Real.sq_sqrt (misfit_nonneg seen left right out)
  have two := Real.sq_sqrt (zero_le_two (α := ℝ))
  rw [rpow_four_thirds card_pos] at decay_small objective ⊢
  set third := (Fintype.card G : ℝ) ^ (1 / 3 : ℝ) with third_eq
  obtain ⟨best, largest⟩ := Finite.exists_max fun candidate =>
    ‖error left right out pair.1 pair.2 candidate‖
  set top := ‖error left right out pair.1 pair.2 best‖ with top_eq
  set miss := √2 * √(misfit seen left right out) with miss_eq
  have top_nonneg : 0 ≤ top := norm_nonneg _
  have miss_square : miss ^ 2 = 2 * misfit seen left right out := by
    rw [miss_eq, mul_pow, two, misfit_root]
  have miss_small : miss ≤ 13 / 100 :=
    le_of_sq_le_sq (by rw [miss_square]; linarith) (by norm_num)
  have budget : miss ^ 2 ≤
      4 * (decay * third) * (3 * Fintype.card G - weightDecay left right out / third) := by
    have expand : 4 * (decay * third) * (3 * Fintype.card G - weightDecay left right out / third) =
        4 * (decay * (3 * (Fintype.card G * third)) - decay * weightDecay left right out) := by
      field_simp
    rw [expand, miss_square]
    linarith
  have rate_small : 40 * (decay * third) ≤ 8 / 150 := by
    have := mul_le_mul_of_nonneg_right card_ge (mul_pos decay_pos third_pos).le
    linarith
  -- The bound for any smaller part whose share of the error is at most `1/100`.
  have each {less : ℝ} (less_nonneg : 0 ≤ less) (less_le : less ≤ part) (tame : less * top ≤ 1 / 100) :
      less * top ≤ 9 / 4 * (Fintype.card G * (decay * third)) := by
    have product_nonneg := mul_nonneg less_nonneg top_nonneg
    refine wrong_le card_pos (mul_pos decay_pos third_pos) rate_small product_nonneg tame budget
      (price_of_error balanced traded outside spread_nonneg reach_nonneg less_nonneg ?_ steady best
        largest ?_)
    · have : less * reach ≤ part * reach := mul_le_mul_of_nonneg_right less_le reach_nonneg
      have := mul_nonneg less_nonneg reach_nonneg
      nlinarith
    · have : less * top / √(Fintype.card G) ≤ less * top := div_le_self product_nonneg root_ge
      linarith
  have whole : part * top ≤ 9 / 4 * (Fintype.card G * (decay * third)) := by
    by_cases tame : part * top ≤ 1 / 100
    · exact each part_nonneg le_rfl tame
    · rw [not_le] at tame
      have product_pos : 0 < part * top := by linarith
      have top_pos : 0 < top := pos_of_mul_pos_right product_pos part_nonneg
      have share : 1 / 100 / top * top = 1 / 100 := div_mul_cancel₀ _ top_pos.ne'
      have less_le : 1 / 100 / top ≤ part := (div_le_iff₀ top_pos).mpr tame.le
      have := each (div_nonneg (by norm_num) top_nonneg) less_le share.le
      rw [share] at this
      linarith
  refine (mul_le_mul_of_nonneg_left (largest candidate) part_nonneg).trans (whole.trans_eq ?_)
  ring

/-- **Right answers from the sum of loss and weight decay**, at every pair: every hidden pair is readable with
one number `factor`, and `decay` is positive and small enough for it. -/
theorem lead_pos_of_readable_of_objective (factor_pos : 0 < factor)
    (readable : ∀ pair, pair ∉ seen → Readable seen pair factor) (decay_pos : 0 < decay)
    (decay_small : 750 * (decay * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ)) ≤ 1)
    (enough : 9 / 2 * factor * (decay * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ)) < √(Fintype.card G))
    (objective : misfit seen left right out / 2 + decay * weightDecay left right out ≤
      decay * (3 * (Fintype.card G : ℝ) ^ (4 / 3 : ℝ)))
    (x y : G) {candidate : G} (wrong : candidate ≠ x + y) : 0 < lead left right out x y candidate := by
  refine lead_pos_of_norm_error_lt (fun candidate => ?_) wrong
  by_cases mem : (x, y) ∈ seen
  · refine (norm_error_le_sqrt_misfit left right out mem candidate).trans_lt ?_
    refine (Real.sqrt_lt' (by norm_num)).mpr ?_
    linarith [misfit_le_of_objective decay_pos decay_small objective]
  · obtain ⟨weight, trade, spread, reach, balanced, traded, spread_nonneg, reach_nonneg, steady, small⟩ :=
      readable (x, y) mem
    have root_pos : 0 < √(Fintype.card G : ℝ) :=
      Real.sqrt_pos.mpr (Nat.cast_pos.mpr Fintype.card_pos)
    have bound := norm_error_le_of_objective balanced traded mem spread_nonneg reach_nonneg
      (by positivity) small steady decay_pos decay_small objective candidate
    rw [div_mul_eq_mul_div, div_le_iff₀ factor_pos] at bound
    refine lt_of_mul_lt_mul_left ?_ root_pos.le
    linarith

end Transformer.TwoBases.HiddenPairs
