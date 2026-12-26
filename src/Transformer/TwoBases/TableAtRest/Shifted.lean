module

public import Transformer.TwoBases.TableAtRest.AlmostNever

/-!
# Layers that a shift of the two numbers does not change

Source: `experiments/capri_milli_convergence/task.md`, *What is known*, 2 and 3. Under the
cross-entropy the plain table is not at rest (`NotAtRest.lean`), and the table that is at rest near it
is not known by a formula. But a table keeps its symmetry along a descent, and the symmetry alone
gives a box of four units.

* `shifted`: the layer whose unit `j` does at `x`, `c` and `q` what the unit `move j` of the given one
  does at `x + first`, `c + second` and `q + first + second`.
* `IsDescent.shifted_eq`: a descent that starts at a layer that a shift does not change stays so, if
  the loss does not see the shift.
* `hasBox_of_shifted`: a layer that neither a shift of `x` nor one of `c` changes has a box of four
  units, unless it writes nothing. The group has odd order.

`TableDescent.lean` applies this to the descent that starts at a table.
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Finset Filter Topology

variable {k G : Type*} [AddCommGroup G]

/-- **A layer with its units renamed and its three functions shifted.** -/
def shifted (move : Equiv.Perm k) (first second : G) (weights : Weights k G) : Weights k G :=
  (fun j x => weights.1 (move j) (x + first), fun j c => weights.2.1 (move j) (c + second),
    fun j q => weights.2.2 (move j) (q + (first + second)))

/-- Scores with the two numbers and the candidate shifted. -/
def shiftedScores (first second : G) (scores : Scores G) : Scores G :=
  fun x c q => scores (x + first) (c + second) (q + (first + second))

lemma continuous_shifted (move : Equiv.Perm k) (first second : G) :
    Continuous (shifted move first second) := by
  unfold shifted
  fun_prop

lemma shifted_shifted_back (move : Equiv.Perm k) (first second : G) (weights : Weights k G) :
    shifted move first second (shifted move.symm (-first) (-second) weights) = weights := by
  refine Prod.ext ?_ (Prod.ext ?_ ?_) <;> ext j x
  · simp [shifted]
  · simp [shifted]
  · change weights.2.2 (move.symm (move j)) (x + (first + second) + (-first + -second)) = _
    rw [Equiv.symm_apply_apply, show x + (first + second) + (-first + -second) = x by abel]

variable [Fintype k]

lemma scores_shifted (move : Equiv.Perm k) (first second : G) (weights : Weights k G) :
    layerScores (shifted move first second weights) =
      shiftedScores first second (layerScores weights) := by
  ext x c q
  exact Equiv.sum_comp move fun j => weights.1 j (x + first) * weights.2.1 j (c + second) *
    weights.2.2 j (q + (first + second))

lemma movedScores_shifted (move : Equiv.Perm k) (first second : G) (weights direction : Weights k G) :
    movedScores (shifted move first second weights) (shifted move first second direction) =
      shiftedScores first second (movedScores weights direction) := by
  ext x c q
  exact Equiv.sum_comp move fun j => unitProduct (direction.1 j) (weights.2.1 j) (weights.2.2 j)
      (x + first) (c + second) (q + (first + second)) +
    unitProduct (weights.1 j) (direction.2.1 j) (weights.2.2 j)
      (x + first) (c + second) (q + (first + second)) +
    unitProduct (weights.1 j) (weights.2.1 j) (direction.2.2 j)
      (x + first) (c + second) (q + (first + second))

variable [Fintype G]

lemma pairing_shifted (move : Equiv.Perm k) (first second : G) (one two : Weights k G) :
    weightsPairing (shifted move first second one) (shifted move first second two) =
      weightsPairing one two := by
  have each : ∀ (step : G) (term : k → G → ℝ),
      ∑ j, ∑ x, term (move j) (x + step) = ∑ j, ∑ x, term j x := fun step term => by
    have row : ∀ j, ∑ x, term (move j) (x + step) = ∑ x, term (move j) x := fun j =>
      Equiv.sum_comp (Equiv.addRight step) (term (move j))
    rw [sum_congr rfl fun j _ => row j]
    exact Equiv.sum_comp move fun j => ∑ x, term j x
  simp only [weightsPairing, sum_add_distrib]
  exact congrArg₂ _ (congrArg₂ _ (each first fun j x => one.1 j x * two.1 j x)
    (each second fun j x => one.2.1 j x * two.2.1 j x))
      (each (first + second) fun j x => one.2.2 j x * two.2.2 j x)

variable {loss : Scores G → ℝ} {decay : ℝ}

/-- A loss that does not see the shift has the same slope after it. -/
lemma fderiv_shifted (smooth : Differentiable ℝ loss) {first second : G}
    (blind : ∀ scores, loss (shiftedScores first second scores) = loss scores)
    (scores change : Scores G) : fderiv ℝ loss (shiftedScores first second scores)
      (shiftedScores first second change) = fderiv ℝ loss scores change := by
  have moved := hasDerivAt_line (smooth (shiftedScores first second scores))
    (shiftedScores first second change)
  have same : (fun height : ℝ => loss (shiftedScores first second scores +
      height • shiftedScores first second change)) =
        fun height : ℝ => loss (scores + height • change) := funext fun height =>
    blind (scores + height • change)
  rw [same] at moved
  exact moved.unique (hasDerivAt_line (smooth scores) change)

/-- The shift of a descent is a descent. -/
lemma IsDescent.shifted (smooth : Differentiable ℝ loss) {flow : ℝ → Weights k G}
    (descent : IsDescent loss decay flow) (move : Equiv.Perm k) {first second : G}
    (blind : ∀ scores, loss (shiftedScores first second scores) = loss scores) :
    IsDescent loss decay fun t => TableAtRest.shifted move first second (flow t) := by
  intro t after
  obtain ⟨velocity, moves, law⟩ := descent t after
  refine ⟨TableAtRest.shifted move first second velocity, ?_, fun direction => ?_⟩
  · refine HasDerivAt.prodMk ?_ (HasDerivAt.prodMk ?_ ?_) <;>
      refine hasDerivAt_pi.mpr fun j => hasDerivAt_pi.mpr fun x => ?_
    · exact hasDerivAt_pi.mp (hasDerivAt_pi.mp moves.fst (move j)) _
    · exact hasDerivAt_pi.mp (hasDerivAt_pi.mp moves.snd.fst (move j)) _
    · exact hasDerivAt_pi.mp (hasDerivAt_pi.mp moves.snd.snd (move j)) _
  · rw [← shifted_shifted_back move first second direction, pairing_shifted, pairing_shifted,
      movedScores_shifted, scores_shifted, fderiv_shifted smooth blind]
    exact law _

/-- **A descent keeps the shifts that do not change its start.** -/
theorem IsDescent.shifted_eq (smooth : ContDiff ℝ 2 loss) {flow : ℝ → Weights k G}
    (descent : IsDescent loss decay flow) {move : Equiv.Perm k} {first second : G}
    (blind : ∀ scores, loss (shiftedScores first second scores) = loss scores)
    (start : TableAtRest.shifted move first second (flow 0) = flow 0) {t : ℝ} (after : 0 ≤ t) :
    TableAtRest.shifted move first second (flow t) = flow t :=
  (descent.shifted (smooth.differentiable (by norm_num)) move blind).eq_of_start smooth descent start
    after

omit [Fintype k] in
/-- **A layer that a shift of `x` and a shift of `c` do not change has a box of four units**, if some
unit writes something. The two shifts are by one step, which is not zero, the group has odd order,
and the two renamings of the units commute and never agree. -/
theorem hasBox_of_shifted (odd : Odd (Fintype.card G)) {step : G} {one two : Equiv.Perm k}
    (commute : ∀ j, one (two j) = two (one j)) (apart : ∀ j, one j ≠ two j) {weights : Weights k G}
    (one_same : shifted one step 0 weights = weights)
    (two_same : shifted two 0 step weights = weights) (writes : weights.2.2 ≠ 0) :
    HasBox weights := by
  have left_one : ∀ j x, weights.1 (one j) (x + step) = weights.1 j x := fun j x =>
    congrFun (congrFun (congrArg Prod.fst one_same) j) x
  have left_two : ∀ j x, weights.1 (two j) x = weights.1 j x := fun j x => by
    simpa [shifted] using congrFun (congrFun (congrArg Prod.fst two_same) j) x
  have right_one : ∀ j x, weights.2.1 (one j) x = weights.2.1 j x := fun j x => by
    simpa [shifted] using congrFun (congrFun (congrArg (fun all => all.2.1) one_same) j) x
  have out_one : ∀ j q, weights.2.2 (one j) (q + step) = weights.2.2 j q := fun j q => by
    simpa [shifted] using congrFun (congrFun (congrArg (fun all => all.2.2) one_same) j) q
  have out_two : ∀ j q, weights.2.2 (two j) (q + step) = weights.2.2 j q := fun j q => by
    simpa [shifted] using congrFun (congrFun (congrArg (fun all => all.2.2) two_same) j) q
  obtain ⟨unit, loud⟩ := Function.ne_iff.mp writes
  refine ⟨one unit, two unit, one (two unit), unit, apart unit, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · ext q
    rw [← sub_add_cancel q step, out_one, out_two]
  · ext x
    rw [commute, left_two]
  · exact funext (right_one _)
  · exact (funext (left_two _)).symm
  · exact (funext (right_one _)).symm
  · by_contra! even
    refine loud (funext fun q => ?_)
    have turns : ∀ q, weights.2.2 unit (q + (step + step)) = -weights.2.2 unit q := fun q => by
      have h := even (q + (step + step))
      rw [← add_assoc, out_one, out_two] at h
      rw [← add_assoc]
      linarith
    have many : ∀ count : ℕ, weights.2.2 unit (q + count • (step + step)) =
        (-1) ^ count * weights.2.2 unit q := fun count => by
      induction count with
      | zero => simp
      | succ count previous =>
        rw [succ_nsmul, ← add_assoc, turns, previous, pow_succ]
        ring
    have around := many (Fintype.card G)
    rw [card_nsmul_eq_zero, add_zero, odd.neg_one_pow] at around
    change weights.2.2 unit q = 0
    linarith

end Transformer.TwoBases.TableAtRest
