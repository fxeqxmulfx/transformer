module

public import Transformer.TwoBases.TableAtRest.Beside
public import Transformer.TwoBases.TableAtRest.Descent

/-!
# A unit that is small once dies, whatever the others do

Source: `experiments/capri_milli_convergence/task.md`, *What is known*, 2 and 3. The clock would have
to grow in some units while a table stands. In gradient flow on the mean cross-entropy of `N` seen
pairs plus weight decay it cannot do so in units that are small.

* `slope_ge`: the loss pulls at any change of the scores by at most `√(2 · squares / N)`.
* `sum_scoresOf_sq_le`: the squares of the scores of a unit sum to at most the cube of a third of the
  squares of its weights.
* `IsDescent.squaresOf_le`: so a unit whose squares are at most `bound`, with `bound` below
  `3 / 2 · decay² · N`, never has more, and shrinks at a rate that is at least a fixed number.
* `IsDescent.small_unit_dies`: it goes to zero.

All units move, those of the table too, and the theorem holds for each unit by itself. That there is a
descent from every start, and an example in which the loss does pull at the small unit, is in
`DescentExists.lean`.
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Finset Filter Topology

variable {k G : Type*} [Fintype k] [Fintype G] [AddCommGroup G] {seen : Finset (G × G)}

omit [Fintype k] in
/-- **The loss pulls by a bounded amount**: its slope along a change of the scores is at least
`-√(2 · squares / N)`, for any scores. -/
lemma slope_ge (scores change : Scores G) :
    -√(2 * (∑ x, ∑ c, ∑ q, change x c q ^ 2) / #seen) ≤ fderiv ℝ (seenLoss seen) scores change := by
  have moves := hasDerivAt_line (differentiable_seenLoss seen scores) change
  refine ge_of_tendsto (hasDerivAt_iff_tendsto_slope_zero.mp moves |>.mono_left
    (nhdsWithin_mono (0 : ℝ) (s := Set.Ioi 0) (t := {0}ᶜ) fun height positive =>
      ne_of_gt (Set.mem_Ioi.mp positive))) ?_
  filter_upwards [self_mem_nhdsWithin] with height (positive : 0 < height)
  have least := seenLoss_sub_le seen scores (height • change)
  have root : √(2 * (∑ x, ∑ c, ∑ q, (height • change) x c q ^ 2) / #seen) =
      height * √(2 * (∑ x, ∑ c, ∑ q, change x c q ^ 2) / #seen) := by
    nth_rewrite 2 [← Real.sqrt_sq positive.le]
    rw [← Real.sqrt_mul (sq_nonneg _)]
    congr 1
    simp only [Pi.smul_apply, smul_eq_mul, mul_pow, ← mul_sum]
    ring
  rw [root] at least
  simp only [zero_add, zero_smul, add_zero, smul_eq_mul]
  rw [← div_eq_inv_mul, le_div_iff₀ positive]
  linarith

omit [Fintype k] [AddCommGroup G] in
/-- One unit by itself scores little when its weights are small. -/
lemma sum_scoresOf_sq_le (weights : Weights k G) (unit : k) :
    ∑ x, ∑ c, ∑ q, scoresOf weights unit x c q ^ 2 ≤ (squaresOf weights unit / 3) ^ 3 := by
  have h := sum_scores_sq_le (m := Unit)
    (fun _ => weights.1 unit, fun _ => weights.2.1 unit, fun _ => weights.2.2 unit)
  simpa [layerScores, layerSquares, scoresOf, squaresOf] using h

omit [Fintype k] [AddCommGroup G] in
lemma squaresOf_nonneg (weights : Weights k G) (unit : k) : 0 ≤ squaresOf weights unit :=
  sum_nonneg fun _ _ => by positivity

variable {decay : ℝ} {flow : ℝ → Weights k G}

omit [Fintype k] in
/-- **How fast the squares of a unit can grow**: at most at twice the rate
`√(2 · squares / (3 N)) - decay`. -/
lemma growth_le (weights : Weights k G) (unit : k) (scores : Scores G) :
    -6 * fderiv ℝ (seenLoss seen) scores (scoresOf weights unit) -
        2 * decay * squaresOf weights unit ≤
      2 * (√(2 * squaresOf weights unit / (3 * #seen)) - decay) * squaresOf weights unit := by
  have own := squaresOf_nonneg weights unit
  have pull := slope_ge (seen := seen) scores (scoresOf weights unit)
  have small : √(2 * (∑ x, ∑ c, ∑ q, scoresOf weights unit x c q ^ 2) / #seen) ≤
      √(2 * squaresOf weights unit / (3 * #seen)) * (squaresOf weights unit / 3) := by
    refine (Real.sqrt_le_sqrt (div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left
      (sum_scoresOf_sq_le weights unit) two_pos.le) (Nat.cast_nonneg _))).trans (le_of_eq ?_)
    nth_rewrite 2 [← Real.sqrt_sq (div_nonneg own three_pos.le)]
    rw [← Real.sqrt_mul (by positivity)]
    congr 1
    ring
  linarith

/-- **A unit that is small once stays small and shrinks.** Along gradient flow of the whole layer let
the squares of one unit be at most `bound` at the time `0`, with `bound` below
`3 / 2 · decay² · N`. Then at every later time `t` they are at most
`bound · exp (-2 (decay - √(2 · bound / (3 N))) t)`.

For the 8,909 seen pairs and the decay `0.01` that is every unit with squares below `1.33`. -/
theorem IsDescent.squaresOf_le (descent : IsDescent (seenLoss seen) decay flow)
    (some : seen.Nonempty) (decays : 0 < decay) {unit : k} {bound : ℝ} (positive : 0 < bound)
    (small : 2 * bound < 3 * decay ^ 2 * #seen) (start : squaresOf (flow 0) unit ≤ bound) {t : ℝ}
    (after : 0 ≤ t) : squaresOf (flow t) unit ≤
      bound * Real.exp (-(2 * (decay - √(2 * bound / (3 * #seen))) * t)) := by
  have count : (0 : ℝ) < #seen := by exact_mod_cast some.card_pos
  set rate := 2 * (decay - √(2 * bound / (3 * #seen))) with rate_def
  have root : √(2 * bound / (3 * #seen)) < decay := by
    rw [Real.sqrt_lt' decays, div_lt_iff₀ (by positivity)]
    linarith
  have moves := fun s (hs : 0 ≤ s) => hasDerivAt_squaresOf descent unit hs
  have continuous : ContinuousOn (fun s => squaresOf (flow s) unit) (Set.Ici 0) := fun s hs =>
    (moves s hs).continuousAt.continuousWithinAt
  -- The squares never pass the bound, for they fall where they touch it.
  have below : ∀ s, 0 ≤ s → squaresOf (flow s) unit ≤ bound := fun s hs => by
    refine image_le_of_deriv_right_lt_deriv_boundary (a := 0) (b := s) (B := fun _ => bound)
      (B' := fun _ => 0) (continuous.mono Set.Icc_subset_Ici_self)
      (fun r hr => (moves r hr.1).hasDerivWithinAt) start (fun r => hasDerivAt_const r bound)
      (fun r hr touch => ?_) ⟨hs, le_rfl⟩
    refine lt_of_le_of_lt (growth_le (flow r) unit _) ?_
    rw [touch]
    exact mul_neg_of_neg_of_pos (by linarith) positive
  have falls : AntitoneOn (fun s => squaresOf (flow s) unit * Real.exp (rate * s)) (Set.Ici 0) := by
    have step : ∀ s, 0 ≤ s → HasDerivAt (fun s => squaresOf (flow s) unit * Real.exp (rate * s))
        ((-6 * fderiv ℝ (seenLoss seen) (layerScores (flow s)) (scoresOf (flow s) unit) -
          2 * decay * squaresOf (flow s) unit + rate * squaresOf (flow s) unit) *
            Real.exp (rate * s)) s := fun s hs =>
      ((moves s hs).fun_mul (((hasDerivAt_id s).const_mul rate).exp)).congr_deriv (by
        simp only [id]
        ring)
    refine antitoneOn_of_deriv_nonpos (convex_Ici 0)
      (fun s hs => (step s hs).continuousAt.continuousWithinAt)
      (fun s hs => (step s (interior_subset hs)).differentiableAt.differentiableWithinAt)
      fun s hs => ?_
    have hs : 0 ≤ s := interior_subset hs
    rw [(step s hs).deriv]
    have growth := growth_le (seen := seen) (decay := decay) (flow s) unit (layerScores (flow s))
    have smaller : √(2 * squaresOf (flow s) unit / (3 * #seen)) ≤ √(2 * bound / (3 * #seen)) :=
      Real.sqrt_le_sqrt (div_le_div_of_nonneg_right (by linarith [below s hs]) (by positivity))
    have own := squaresOf_nonneg (flow s) unit
    have slower : 2 * (√(2 * squaresOf (flow s) unit / (3 * #seen)) - decay) *
        squaresOf (flow s) unit ≤ -rate * squaresOf (flow s) unit :=
      mul_le_mul_of_nonneg_right (by linarith) own
    have grows := Real.exp_pos (rate * s)
    exact mul_nonpos_of_nonpos_of_nonneg (by linarith) grows.le
  have last := falls (Set.self_mem_Ici) after after
  simp only [mul_zero, Real.exp_zero, mul_one] at last
  rw [Real.exp_neg, ← div_eq_mul_inv, le_div_iff₀ (Real.exp_pos _)]
  exact last.trans start

/-- **A unit that is small once dies**: along gradient flow of the whole layer its squares go to zero
if they are below `3 / 2 · decay² · N` at the start, whatever the other units are and do. -/
theorem IsDescent.small_unit_dies (descent : IsDescent (seenLoss seen) decay flow)
    (some : seen.Nonempty) (decays : 0 < decay) {unit : k}
    (small : 2 * squaresOf (flow 0) unit < 3 * decay ^ 2 * #seen) :
    Tendsto (fun t => squaresOf (flow t) unit) atTop (𝓝 0) := by
  have count : (0 : ℝ) < #seen := by exact_mod_cast some.card_pos
  obtain ⟨bound, above, low⟩ := exists_between (show max (squaresOf (flow 0) unit) 0 <
    3 / 2 * decay ^ 2 * #seen from max_lt (by linarith) (by positivity))
  have positive : 0 < bound := (le_max_right _ _).trans_lt above
  have root : √(2 * bound / (3 * #seen)) < decay := by
    rw [Real.sqrt_lt' decays, div_lt_iff₀ (by positivity)]
    linarith
  have limit : Tendsto (fun t => bound *
      Real.exp (-(2 * (decay - √(2 * bound / (3 * #seen))) * t))) atTop (𝓝 0) := by
    simpa using (Real.tendsto_exp_neg_atTop_nhds_zero.comp
      (tendsto_id.const_mul_atTop (show 0 < 2 * (decay - √(2 * bound / (3 * #seen))) by
        linarith))).const_mul bound
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds limit
    (.of_forall fun t => squaresOf_nonneg _ _) ?_
  filter_upwards [eventually_ge_atTop 0] with t after
  exact descent.squaresOf_le some decays positive (by linarith)
    ((le_max_left _ _).trans above.le) after

end Transformer.TwoBases.TableAtRest
