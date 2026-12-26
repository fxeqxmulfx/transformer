module

public import Transformer.TwoBases.TablePrice.Layers

/-!
# Where the order of one unit a pair and the clock turns

Source: `experiments/capri_milli_convergence/task.md`, hypothesis E, for layers of product units.

* `isLeast_readsOnePair`: the least price of a layer whose units each read one pair and that leads
  by `1` at the seen pairs is `√(1 - 1 / |G|) · n`, on a line with their number `n`.
* `isLeast_clock`: the least price of a clock that leads by `1` at some pair is `(|G| - 1) √|G|`,
  whatever the number of the seen pairs.
* `onePair_price_lt_iff`, `clock_price_lt_iff`: so units of one pair each are the cheaper ones while
  `n² < |G|² (|G| - 1)`, and the clock from there on. This is not where every layer with the scores
  of a table becomes the dearer one (`SameScores.lean`).
* `isLeast_of_summands`: with every `x` and some of the summands seen, `(|G| - 1) √|summands|` is
  the least price of *any* layer, and it is that of the clock that reads those summands only. By its
  scores that clock is the table of the seen pairs (`scores_clockLayer_eq`).
* `clock_price_lt_of_reads`: the clock is cheaper than every layer whose units read at most `count`
  values each, as soon as `count · |G|³ < n²`.
-/

@[expose] public section

namespace Transformer.TwoBases.TablePrice

open Finset
open Transformer.TwoBases.SelfFound

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G] {seen : Finset (G × G)}

/-- **The least price of a layer whose units each read one pair**, if it leads by `1` at the seen
pairs. It is not the least of the scores of a table: above `(|G|² + |G| √(|G| - 1)) / 2` seen pairs
other units have the same scores for less (`exists_same_scores`). -/
theorem isLeast_readsOnePair (seen : Finset (G × G)) :
    IsLeast (Layer.price '' {layer : Layer G | layer.Leads seen ∧ layer.ReadsOnePair})
      (√(1 - 1 / (Fintype.card G : ℝ)) * #seen) := by
  refine ⟨⟨tableLayer seen, ⟨leads_tableLayer seen, readsOnePair_tableLayer seen⟩,
    price_tableLayer seen⟩, ?_⟩
  rintro _ ⟨layer, ⟨leads, table⟩, rfl⟩
  exact leads.onePair_price_ge table

omit [DecidableEq G] in
/-- `(|G| - 1) √count` in the form in which the bounds give it. -/
lemma le_of_root_mul_le {count price : ℝ} (count_nonneg : 0 ≤ count) (price_nonneg : 0 ≤ price)
    (h : (1 - 1 / (Fintype.card G : ℝ)) * (Fintype.card G * count) ≤ √count * price) :
    (Fintype.card G - 1) * √count ≤ price := by
  have card_pos : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  rcases (Real.sqrt_nonneg count).eq_or_lt with zero | positive
  · rwa [← zero, mul_zero]
  · refine le_of_mul_le_mul_left ?_ positive
    calc √count * ((Fintype.card G - 1) * √count) = (Fintype.card G - 1) * (√count * √count) := by
          ring
      _ = (1 - 1 / (Fintype.card G : ℝ)) * (Fintype.card G * count) := by
          rw [Real.mul_self_sqrt count_nonneg]
          field_simp
      _ ≤ _ := h


/-- **With every `x` and some of the summands seen, the cheapest of all layers** costs
`(|G| - 1) √|summands|`, and the clock that reads only those summands attains it. That layer has the
scores of the table of the seen pairs and is silent at the other summands
(`scores_clockLayer_eq`). No pair with a seen summand is hidden here. -/
theorem isLeast_of_summands (summands : Finset G) :
    IsLeast (Layer.price '' {layer : Layer G | layer.Leads (univ ×ˢ summands)})
      ((Fintype.card G - 1) * √(#summands : ℝ)) := by
  refine ⟨⟨clockLayer summands, leads_clockLayer summands, price_clockLayer summands⟩, ?_⟩
  rintro _ ⟨layer, leads, rfl⟩
  refine le_of_root_mul_le (Nat.cast_nonneg _) layer.price_nonneg ?_
  have h := leads.card_le_of_lines (most := #summands) fun answer => by
    refine card_le_card_of_injOn Prod.snd (fun pair member => ?_) fun first hfirst second hsecond
      same => ?_
    · exact (mem_product.mp (mem_filter.mp member).1).2
    · have one := (mem_filter.mp hfirst).2
      have two := (mem_filter.mp hsecond).2
      exact Prod.ext (add_right_cancel (b := first.2) (by rw [one]; rw [same]; exact two.symm)) same
  rwa [card_product, card_univ, Nat.cast_mul] at h

/-- **When every pair is seen the clock is the cheapest of all layers**, at `(|G| - 1) √|G|`. -/
theorem isLeast_of_all_seen : IsLeast (Layer.price '' {layer : Layer G | layer.Leads univ})
    ((Fintype.card G - 1) * √(Fintype.card G : ℝ)) := by
  simpa using isLeast_of_summands (univ : Finset G)

/-- **The least price of a clock** that leads by `1` at some pair is `(|G| - 1) √|G|`. -/
theorem isLeast_clock (nonempty : seen.Nonempty) :
    IsLeast (Layer.price '' {layer : Layer G | layer.Leads seen ∧ layer.IsClock})
      ((Fintype.card G - 1) * √(Fintype.card G : ℝ)) := by
  refine ⟨⟨clockLayer univ, ⟨fun pair _ => leads_clockLayer univ pair (by simp),
    isClock_clockLayer⟩, by simpa using price_clockLayer (univ : Finset G)⟩, ?_⟩
  rintro _ ⟨layer, ⟨leads, clock⟩, rfl⟩
  exact isLeast_of_all_seen.2 ⟨layer, clock.leads_univ nonempty leads, rfl⟩

omit [DecidableEq G] in
/-- The squares of the two prices, times `|G|`. -/
lemma sq_prices (count factor : ℕ) :
    (√(1 - 1 / (Fintype.card G : ℝ)) * count) ^ 2 * Fintype.card G =
        (Fintype.card G - 1) * count ^ 2 ∧
      ((Fintype.card G - 1) * √(factor * Fintype.card G : ℝ)) ^ 2 * Fintype.card G =
        (Fintype.card G - 1) * (factor * (Fintype.card G ^ 2 * (Fintype.card G - 1))) := by
  have card_pos : (0 : ℝ) < Fintype.card G := by exact_mod_cast Fintype.card_pos
  constructor
  · rw [mul_pow, sq (√_), Layer.root_mul_root]
    field_simp
  · rw [mul_pow, Real.sq_sqrt (by positivity)]
    ring

omit [DecidableEq G] in
/-- **The order turns at `n² = |G|² (|G| - 1)`** for complex weights, `factor = 1`, and at twice
that for real ones, `factor = 2`: below it units of one pair each are the cheaper ones. -/
theorem onePair_price_lt_iff (nontrivial : 1 < Fintype.card G) (count factor : ℕ) :
    √(1 - 1 / (Fintype.card G : ℝ)) * count <
        (Fintype.card G - 1) * √(factor * Fintype.card G : ℝ) ↔
      count ^ 2 < factor * (Fintype.card G ^ 2 * (Fintype.card G - 1)) := by
  have card_gt : (1 : ℝ) < Fintype.card G := by exact_mod_cast nontrivial
  have gap : (0 : ℝ) < Fintype.card G - 1 := by linarith
  obtain ⟨table, clock⟩ := sq_prices (G := G) count factor
  rw [← sq_lt_sq₀ (by positivity) (by positivity),
    ← mul_lt_mul_iff_left₀ (show (0 : ℝ) < Fintype.card G by linarith), table, clock,
    mul_lt_mul_iff_right₀ gap, ← Nat.cast_lt (α := ℝ)]
  push_cast [Nat.cast_sub nontrivial.le]
  rfl

omit [DecidableEq G] in
/-- And above it the clock. -/
theorem clock_price_lt_iff (nontrivial : 1 < Fintype.card G) (count factor : ℕ) :
    (Fintype.card G - 1) * √(factor * Fintype.card G : ℝ) <
        √(1 - 1 / (Fintype.card G : ℝ)) * count ↔
      factor * (Fintype.card G ^ 2 * (Fintype.card G - 1)) < count ^ 2 := by
  have card_gt : (1 : ℝ) < Fintype.card G := by exact_mod_cast nontrivial
  have gap : (0 : ℝ) < Fintype.card G - 1 := by linarith
  obtain ⟨table, clock⟩ := sq_prices (G := G) count factor
  rw [← sq_lt_sq₀ (by positivity) (by positivity),
    ← mul_lt_mul_iff_left₀ (show (0 : ℝ) < Fintype.card G by linarith), table, clock,
    mul_lt_mul_iff_right₀ gap, ← Nat.cast_lt (α := ℝ)]
  push_cast [Nat.cast_sub nontrivial.le]
  rfl

/-- **The clock against units that read few values**: once `count · |G|³ < n²`, the cheapest clock
costs less than every layer that leads by `1` at the `n` seen pairs and whose units read at most
`count` values of `x` or at most `count` values of `c`. -/
theorem clock_price_lt_of_reads {layer : Layer G} (leads : layer.Leads seen) {count : ℕ}
    (reads : layer.ReadsAtMost count) (nontrivial : 1 < Fintype.card G)
    (many : count * Fintype.card G ^ 3 < #seen ^ 2) :
    (Fintype.card G - 1) * √(Fintype.card G : ℝ) < layer.price := by
  have card_gt : (1 : ℝ) < Fintype.card G := by exact_mod_cast nontrivial
  have gap : (0 : ℝ) < Fintype.card G - 1 := by linarith
  have h := leads.card_le_of_reads reads
  have seen_large : √count * (Fintype.card G * √(Fintype.card G : ℝ)) < #seen := by
    refine lt_of_pow_lt_pow_left₀ 2 (Nat.cast_nonneg _) ?_
    rw [mul_pow, mul_pow, Real.sq_sqrt (Nat.cast_nonneg _), Real.sq_sqrt (Nat.cast_nonneg _)]
    calc (count : ℝ) * (Fintype.card G ^ 2 * Fintype.card G) = count * Fintype.card G ^ 3 := by ring
      _ < _ := by exact_mod_cast many
  refine lt_of_mul_lt_mul_left ?_ (Real.sqrt_nonneg (count : ℝ))
  calc √count * ((Fintype.card G - 1) * √(Fintype.card G : ℝ))
      = (1 - 1 / (Fintype.card G : ℝ)) * (√count * (Fintype.card G * √(Fintype.card G : ℝ))) := by
        field_simp
    _ < (1 - 1 / (Fintype.card G : ℝ)) * #seen := by
        refine mul_lt_mul_of_pos_left seen_large ?_
        rw [sub_pos, div_lt_one (by positivity)]
        exact card_gt
    _ ≤ _ := h

/-! The witnesses: the table of all pairs of remainders modulo 5, and the clock. -/

example := (onePair_price_lt_iff (G := ZMod 5) (by rw [ZMod.card]; norm_num) 9 1).mpr
  (by rw [ZMod.card]; norm_num)

example := (clock_price_lt_iff (G := ZMod 5) (by rw [ZMod.card]; norm_num) 11 1).mpr
  (by rw [ZMod.card]; norm_num)

example := (leads_tableLayer (univ : Finset (ZMod 5 × ZMod 5))).onePair_price_ge
  (readsOnePair_tableLayer univ)

example : let layer := tableLayer (univ : Finset (ZMod 5 × ZMod 5))
    ∃ pairs : Fin layer.width → ZMod 5 × ZMod 5, √(1 - 1 / (Fintype.card (ZMod 5) : ℝ)) ≤
      ∑ j with pairs j = 0, size (layer.left j) * size (layer.right j) * size (layer.out j) := by
  choose pairs reads using readsOnePair_tableLayer (univ : Finset (ZMod 5 × ZMod 5))
  exact ⟨pairs, (leads_tableLayer univ).onePair_ge reads (mem_univ 0)⟩

example := isLeast_clock (G := ZMod 5) (singleton_nonempty (0, 0))

example := (isClock_clockLayer (G := ZMod 5)).leads_univ (singleton_nonempty (0, 0)) fun pair _ =>
  leads_clockLayer univ pair (by simp)

example := (leads_tableLayer (univ : Finset (ZMod 5 × ZMod 5))).card_le_of_reads
  (readsOnePair_tableLayer univ).readsAtMost_one

example := (leads_tableLayer (univ : Finset (ZMod 5 × ZMod 5))).card_le_of_lines (most := 25)
  fun _ => card_le_univ _

example := clock_price_lt_of_reads (leads_tableLayer (univ : Finset (ZMod 5 × ZMod 5)))
  (readsOnePair_tableLayer univ).readsAtMost_one (by rw [ZMod.card]; norm_num) (by
    rw [card_univ, Fintype.card_prod, ZMod.card]
    norm_num)

example := (leads_tableLayer (univ : Finset (ZMod 5 × ZMod 5))).weight_le_sum
  (weight := fun _ => 1) (fun _ => zero_le_one) fun pair outside => (outside (mem_univ pair)).elim

end Transformer.TwoBases.TablePrice
