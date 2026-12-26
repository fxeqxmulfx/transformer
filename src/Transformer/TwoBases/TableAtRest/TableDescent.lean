module

public import Transformer.TwoBases.TableAtRest.RaceDecay
public import Transformer.TwoBases.TableAtRest.Shifted

/-!
# Where the descent from a plain table ends under the cross-entropy

Source: `experiments/capri_milli_convergence/task.md`, *What is known*, 2 and 3. The plain table is not
at rest under the cross-entropy (`NotAtRest.lean`). Gradient flow takes it to some layer that is. If
the seen pairs do not change when the first number, or the second, is moved by one step, the descent
keeps that symmetry, and so the layer at its end has a box of four units.

* `table_descent_ends`: so it ends at no weights at all or at a layer at rest with such a box, which is
  a strict saddle (`HasBox.isStrictSaddle`).

The plain table and the numbers modulo 97 are in `PlainDescent.lean`. Hidden pairs are allowed as far
as they keep the symmetry, as in its example modulo 15. Modulo 97 a
step runs through all numbers, so there it is the case of no hidden pair, and the 500 pairs of a
recorded split are not covered.
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Finset Filter Topology

variable {G : Type*} [AddCommGroup G] [Fintype G]

/-- The loss does not see a shift that keeps the seen pairs. -/
lemma seenLoss_shifted {seen : Finset (G × G)} {first second : G}
    (keeps : ∀ x c, (x + first, c + second) ∈ seen ↔ (x, c) ∈ seen) (scores : Scores G) :
    seenLoss seen (shiftedScores first second scores) = seenLoss seen scores := by
  classical
  rw [seenLoss, seenLoss]
  congr 1
  refine sum_bij' (fun pair _ => (pair.1 + first, pair.2 + second))
    (fun pair _ => (pair.1 - first, pair.2 - second)) (fun pair member => (keeps _ _).mpr member)
    (fun pair member => (keeps _ _).mp (by simpa using member)) (fun pair _ => by simp)
    (fun pair _ => by simp) fun pair _ => ?_
  have total : ∑ q, Real.exp (scores (pair.1 + first) (pair.2 + second) (q + (first + second))) =
      ∑ q, Real.exp (scores (pair.1 + first) (pair.2 + second) q) :=
    Equiv.sum_comp (Equiv.addRight (first + second))
      fun q => Real.exp (scores (pair.1 + first) (pair.2 + second) q)
  simp only [DirichletClocks.crossEntropy, shiftedScores, total]
  rw [show pair.1 + pair.2 + (first + second) = pair.1 + first + (pair.2 + second) by abel]

/-- The renaming of the units of a table that goes with a shift. -/
def shiftUnits {seen : Finset (G × G)} {first second : G}
    (keeps : ∀ x c, (x + first, c + second) ∈ seen ↔ (x, c) ∈ seen) : Equiv.Perm seen :=
  (Equiv.addRight (first, second)).subtypeEquiv fun pair => (keeps pair.1 pair.2).symm

variable [DecidableEq G]

/-- **The descent from a plain table ends at no weights at all or at a strict saddle.** The loss is
the mean cross-entropy on the seen pairs, and the decay is positive. The seen pairs do not change
when the first number, or the second, is moved by `step`, which is not zero, and the group has odd
order. The table has a unit for each seen pair that reads a peak at `x`, a peak at `c` and writes a
peak at the answer.

*Strict saddle* is `HasBox` with `IsRestPoint`: loss plus decay falls from there with the square of
the way (`falls_from_box`), and from almost every start no descent ends there
(`ae_not_tendsto_box`). The descent from the table itself is one of the others, for it keeps a
symmetry that almost no start has. -/
theorem table_descent_ends (odd : Odd (Fintype.card G)) {step : G} (moves : step ≠ 0)
    {seen : Finset (G × G)} (keeps_first : ∀ x c, (x + step, c + 0) ∈ seen ↔ (x, c) ∈ seen)
    (keeps_second : ∀ x c, (x + 0, c + step) ∈ seen ↔ (x, c) ∈ seen)
    {read_top read_bottom other_top other_bottom top bottom decay : ℝ} (decays : 0 < decay)
    {flow : ℝ → Weights seen G} (descent : IsDescent (seenLoss seen) decay flow)
    (start : flow 0 = pairTable seen (peak read_top read_bottom) (peak other_top other_bottom)
      (peak top bottom)) :
    ∃ limit, Tendsto flow atTop (𝓝 limit) ∧ IsRestPoint (seenLoss seen) decay limit ∧
      objective (seenLoss seen) decay limit ≤ objective (seenLoss seen) decay (flow 0) ∧
      (limit = 0 ∨ HasBox limit) := by
  obtain ⟨limit, tends, rest, lower⟩ :=
    descent.exists_limit (analyticOnNhd_seenLoss seen) (seenLoss_nonneg seen) decays
  refine ⟨limit, tends, rest, lower, ?_⟩
  have peaks : ∀ (high low : ℝ) (place other move : G),
      peak high low (place + move) (other + move) = peak high low place other :=
    fun high low place other move => by simp [peak]
  have keeps : ∀ {first second : G} (kept : ∀ x c, (x + first, c + second) ∈ seen ↔ (x, c) ∈ seen),
      shifted (shiftUnits kept) first second limit = limit := fun {first second} kept => by
    refine tendsto_nhds_unique (((continuous_shifted _ _ _).tendsto limit).comp tends)
      (tends.congr' ?_)
    filter_upwards [eventually_ge_atTop 0] with t after
    refine (descent.shifted_eq (analyticOnNhd_seenLoss seen).contDiff (seenLoss_shifted kept) ?_
      after).symm
    rw [start]
    refine Prod.ext ?_ (Prod.ext ?_ ?_) <;> ext pair place
    · exact peaks _ _ pair.1.1 place first
    · exact peaks _ _ pair.1.2 place second
    · refine Eq.trans ?_ (peaks top bottom (pair.1.1 + pair.1.2) place (first + second))
      change peak top bottom (pair.1.1 + first + (pair.1.2 + second)) _ = _
      rw [show pair.1.1 + first + (pair.1.2 + second) = pair.1.1 + pair.1.2 + (first + second) by
        abel]
  by_cases writes : limit.2.2 = 0
  · -- What writes nothing is held up by nothing.
    refine .inl (by_contra fun loud => ?_)
    have h := rest limit
    have silent : movedScores limit limit = 0 := by
      ext x c q
      simp [movedScores, unitProduct, writes]
    have squares : weightsPairing limit limit = layerSquares limit :=
      sum_congr rfl fun j _ => sum_congr rfl fun x _ => by ring
    rw [silent, map_zero, zero_add, squares] at h
    exact (mul_pos decays (layerSquares_pos loud)).ne' h
  · refine .inr (hasBox_of_shifted odd (one := shiftUnits keeps_first)
      (two := shiftUnits keeps_second) (fun pair => ?_) (fun pair same => moves ?_)
      (keeps keeps_first) (keeps keeps_second) writes)
    · refine Subtype.ext (Prod.ext ?_ ?_) <;> simp [shiftUnits, Equiv.subtypeEquiv]
    · have h := congrArg (fun unit : seen => unit.1.1) same
      simpa [shiftUnits, Equiv.subtypeEquiv] using h

end Transformer.TwoBases.TableAtRest
