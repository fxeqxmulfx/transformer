module

public import Transformer.TwoBases.TableAtRest.Saddle

/-!
# The plain table at rest under the squared error is a strict saddle

Source: `experiments/capri_milli_convergence/task.md`, *What is known*, 2 and 3. Under the
cross-entropy the plain table of one unit for each seen pair is not at rest (`NotAtRest.lean`): each
unit is pushed down where it would lift a wrong candidate of another pair. Under half the squared
error against the labels it is at rest at the right height, with any pairs hidden, and one can say
what kind of rest it is.

* `seenSquares`: half the squared error on the seen pairs.
* `plainTable`: the unit of `(x, c)` reads this pair at the size `height` and writes its answer at
  that size, so its score is `height ^ 3`.
* `plainTable_isRestPoint`: it is at rest when `height * (1 - height ^ 3)` is the decay. Below `0.472`
  each decay has two such heights. Loss plus decay of the plain table is `N / 2` times
  `(1 - height ^ 3) ^ 2 + 3 * decay * height ^ 2`, whose second derivative at rest has the sign of
  `4 * height ^ 3 - 1`. So among the plain tables the larger height is a minimum and the smaller one a
  maximum. The table that stands is the one of the larger height, above `0.63`.
* `plainTable_falls`: with fewer than a quarter of the pairs hidden it is a strict saddle there.
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Finset Filter Topology

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]

/-- Half the squared error between the scores of the seen pairs and their labels. -/
noncomputable def seenSquares (seen : Finset (G × G)) (scores : Scores G) : ℝ :=
  (∑ pair ∈ seen, ∑ q, (scores pair.1 pair.2 q - peak 1 0 (pair.1 + pair.2) q) ^ 2) / 2

lemma contDiff_seenSquares (seen : Finset (G × G)) : ContDiff ℝ 2 (seenSquares seen) := by
  unfold seenSquares
  fun_prop

/-- The slope of the squared error. -/
lemma fderiv_seenSquares (seen : Finset (G × G)) (scores change : Scores G) :
    fderiv ℝ (seenSquares seen) scores change = ∑ pair ∈ seen, ∑ q,
      (scores pair.1 pair.2 q - peak 1 0 (pair.1 + pair.2) q) * change pair.1 pair.2 q := by
  refine (hasDerivAt_line ((contDiff_seenSquares seen).differentiable (by norm_num) scores)
    change).unique ?_
  have line : ∀ pair : G × G, ∀ q, HasDerivAt
      (fun height : ℝ => scores pair.1 pair.2 q + height * change pair.1 pair.2 q -
        peak 1 0 (pair.1 + pair.2) q) (change pair.1 pair.2 q) 0 := fun pair q => by
    simpa using (((hasDerivAt_id (0 : ℝ)).mul_const (change pair.1 pair.2 q)).const_add
      (scores pair.1 pair.2 q)).sub_const (peak 1 0 (pair.1 + pair.2) q)
  refine ((HasDerivAt.fun_sum fun pair _ => HasDerivAt.fun_sum fun q _ =>
    (line pair q).fun_pow 2).div_const 2).congr_deriv ?_
  rw [sum_div]
  refine sum_congr rfl fun pair _ => ?_
  rw [sum_div]
  refine sum_congr rfl fun q _ => ?_
  push_cast
  ring

/-- **The plain table**: the unit of a seen pair reads this pair and writes its answer, at one size
in all three functions. -/
def plainTable (seen : Finset (G × G)) (height : ℝ) : Weights seen G :=
  pairTable seen (peak height 0) (peak height 0) (peak height 0)

omit [Fintype G] in
/-- At the answer of a seen pair the scores move with the unit of this pair alone. -/
lemma movedScores_plainTable {seen : Finset (G × G)} (height : ℝ) (direction : Weights seen G)
    (pair : seen) : movedScores (plainTable seen height) direction pair.1.1 pair.1.2
      (pair.1.1 + pair.1.2) = height ^ 2 * (direction.1 pair pair.1.1 +
        direction.2.1 pair pair.1.2 + direction.2.2 pair (pair.1.1 + pair.1.2)) := by
  simp only [movedScores, plainTable, pairTable, unitProduct, peak]
  rw [Fintype.sum_eq_single pair fun other apart => ?_]
  · simp only [ite_true]
    ring
  · by_cases one : pair.1.1 = other.1.1 <;> by_cases two : pair.1.2 = other.1.2
    · exact absurd (Subtype.ext (Prod.ext one two)).symm apart
    · simp [one, two]
    · simp [one, two]
    · by_cases sums : pair.1.1 + pair.1.2 = other.1.1 + other.1.2 <;> simp [one, two, sums]

omit [Fintype G] in
lemma scores_plainTable {seen : Finset (G × G)} (height : ℝ) (pair : seen) (q : G) :
    layerScores (plainTable seen height) pair.1.1 pair.1.2 q =
      height ^ 3 * peak 1 0 (pair.1.1 + pair.1.2) q := by
  simp only [layerScores, plainTable, pairTable, unitProduct, peak]
  rw [Fintype.sum_eq_single pair fun other apart => ?_]
  · simp only [ite_true]
    split_ifs <;> ring
  · by_cases one : pair.1.1 = other.1.1 <;> by_cases two : pair.1.2 = other.1.2
    · exact absurd (Subtype.ext (Prod.ext one two)).symm apart
    all_goals simp [one, two]

/-- **The plain table is at rest at the right height**: loss plus decay has no slope in any
direction when `height * (1 - height ^ 3)` is the decay. -/
theorem plainTable_isRestPoint (seen : Finset (G × G)) {height decay : ℝ}
    (balance : height * (1 - height ^ 3) = decay) :
    IsRestPoint (seenSquares seen) decay (plainTable seen height) := fun direction => by
  have pull : fderiv ℝ (seenSquares seen) (layerScores (plainTable seen height))
      (movedScores (plainTable seen height) direction) = ∑ pair : seen, (height ^ 3 - 1) *
        (height ^ 2 * (direction.1 pair pair.1.1 + direction.2.1 pair pair.1.2 +
          direction.2.2 pair (pair.1.1 + pair.1.2))) := by
    rw [fderiv_seenSquares, ← sum_coe_sort seen]
    refine sum_congr rfl fun pair _ => ?_
    rw [Fintype.sum_eq_single (pair.1.1 + pair.1.2) fun q wrong => ?_, scores_plainTable,
      movedScores_plainTable]
    · simp [peak]
    · rw [scores_plainTable]
      simp [peak, wrong]
  have holds : weightsPairing (plainTable seen height) direction = ∑ pair : seen, height *
      (direction.1 pair pair.1.1 + direction.2.1 pair pair.1.2 +
        direction.2.2 pair (pair.1.1 + pair.1.2)) := by
    simp only [weightsPairing, plainTable, pairTable, peak]
    refine sum_congr rfl fun pair _ => ?_
    simp [sum_add_distrib, mul_add]
  rw [pull, holds, mul_sum, ← sum_add_distrib]
  refine sum_eq_zero fun pair _ => ?_
  rw [← balance]
  ring

/-- **At rest the plain table is a strict saddle** of half the squared error plus decay: there is a
differentiable way that starts at it, on which the sum falls at least as a positive multiple of the
square of the parameter. The group has odd order and fewer than a quarter of the pairs are hidden.

It is about the squared error, and holds at both heights that belong to a decay. Under the
cross-entropy the plain table is not at rest, and what is known of the one that is stands in
`TableDescent.lean`. Where the way ends is not said. -/
theorem plainTable_falls [Nontrivial G] (odd : Odd (Fintype.card G)) {seen : Finset (G × G)}
    (few : 4 * #seenᶜ < Fintype.card (G × G)) {height decay : ℝ} (decays : 0 < decay)
    (balance : height * (1 - height ^ 3) = decay) :
    IsRestPoint (seenSquares seen) decay (plainTable seen height) ∧
    ∃ way : ℝ → Weights seen G, Differentiable ℝ way ∧ way 0 = plainTable seen height ∧
      ∃ fall > 0, ∀ᶠ place in 𝓝 (0 : ℝ), objective (seenSquares seen) decay (way place) ≤
        objective (seenSquares seen) decay (plainTable seen height) - fall * place ^ 2 := by
  have rest := plainTable_isRestPoint seen balance
  refine ⟨rest, ?_⟩
  obtain ⟨step, moves⟩ := exists_ne (0 : G)
  obtain ⟨x, c, one, two, three, four⟩ := exists_box few step
  have some : height ≠ 0 := fun zero => by
    rw [zero, zero_mul] at balance
    exact decays.ne balance
  refine falls_from_box (first := ⟨_, one⟩) (second := ⟨_, two⟩) (third := ⟨_, three⟩)
    (fourth := ⟨_, four⟩) (contDiff_seenSquares seen).contDiffAt decays rest
    (fun same => moves (by simpa using congrArg (fun pair : seen => pair.1.1) same))
    (by simp only [plainTable, pairTable]; rw [show x + step + (c - step) = x + c by abel])
    rfl rfl rfl rfl ⟨x + (c - step), ?_⟩
  simp only [plainTable, pairTable, peak, ite_true]
  rw [ite_eq_right (box_answers_ne odd moves x c), add_zero]
  exact some

/-- On the split of seed 4, at the larger of the two heights: `9 / 10` at the decay `0.2439`. -/
example := by
  have : Fact (1 < 97) := ⟨by norm_num⟩
  exact plainTable_falls TablePrice.odd_card (seen := TablePrice.recordedSeen 4)
    (by rw [(TablePrice.recorded_spread 4).1, Fintype.card_prod, ZMod.card]; norm_num)
    (height := 9 / 10) (decay := 2439 / 10000) (by norm_num) (by norm_num)

/-- The box of four units of the plain table of three numbers at rest, by itself. -/
example := falls_from_box (contDiff_seenSquares (univ : Finset (ZMod 3 × ZMod 3))).contDiffAt
  (show (0 : ℝ) < 2439 / 10000 by norm_num) (plainTable_isRestPoint univ (height := 9 / 10) (by norm_num))
  (first := ⟨(0, 0), mem_univ _⟩) (second := ⟨(1, 2), mem_univ _⟩) (third := ⟨(0, 2), mem_univ _⟩)
  (fourth := ⟨(1, 0), mem_univ _⟩) (by decide) rfl rfl rfl rfl rfl
  ⟨2, by simp [plainTable, pairTable, peak, show (2 : ZMod 3) ≠ 1 by decide]⟩

end Transformer.TwoBases.TableAtRest
