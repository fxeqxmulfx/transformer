module

public import Transformer.TwoBases.TableAtRest.Saddle

/-!
# Under the cross-entropy a table of units that read one pair each is not at rest

Source: `experiments/capri_milli_convergence/task.md`, *What is known*, 2 and 3. The plain table has a
unit for each seen pair that reads this pair only and writes a peak at its answer. The slope of the
mean cross-entropy pushes what the unit of `(x, c)` reads at another number `other`: there it would
lift `x + c` at the pair `(other, c)`, whose answer is another. The second reader of this track found
it.

* `peak_table_not_isRestPoint`: so no such table is at rest, at any decay, if two seen pairs share
  their second number.
* `recorded_peak_table_not_isRestPoint`: on none of the ten recorded splits.

So that such a table is no local minimum (`recorded_table_not_isLocalMin`) says nothing by itself of
the table that is at rest near it. `TableDescent.lean` has that one in cases with a symmetry.
-/

@[expose] public section

namespace Transformer.TwoBases.TableAtRest

open Finset

variable {G : Type*} [AddCommGroup G] [Fintype G] [DecidableEq G]

/-- **No table whose units read one pair each and write a peak is at rest** under the mean
cross-entropy on the seen pairs plus any multiple of the squares of the weights, as soon as two seen
pairs share their second number. -/
theorem peak_table_not_isRestPoint {seen : Finset (G × G)} {x other c : G} (apart : other ≠ x)
    (here : (x, c) ∈ seen) (there : (other, c) ∈ seen) {one two top bottom : ℝ} (two_ne : two ≠ 0)
    (peaked : top ≠ bottom) (decay : ℝ) : ¬IsRestPoint (seenLoss seen) decay
      (pairTable seen (peak one 0) (peak two 0) (peak top bottom)) := by
  intro rest
  set weights := pairTable seen (peak one 0) (peak two 0) (peak top bottom) with weights_def
  set own : seen := ⟨(x, c), here⟩ with own_def
  have h := rest (fun j => if j = own then Pi.single other 1 else 0, 0, 0)
  have scores : movedScores weights (fun j => if j = own then Pi.single other 1 else 0, 0, 0) =
      unitProduct (Pi.single other 1) (weights.2.1 own) (weights.2.2 own) := by
    ext a b q
    simp only [movedScores, unitProduct]
    rw [Fintype.sum_eq_single own fun j far => by simp [far]]
    simp
  have squares : weightsPairing weights
      (fun j => if j = own then Pi.single other 1 else 0, 0, 0) = 0 := by
    simp only [weightsPairing]
    rw [Fintype.sum_eq_single own fun j far => by simp [far]]
    simp [weights_def, own_def, pairTable, peak, Pi.single_apply, apart]
  rw [scores, squares, mul_zero, add_zero, fderiv_seenLoss, div_eq_zero_iff] at h
  have count : (#seen : ℝ) ≠ 0 := by exact_mod_cast (card_pos.mpr ⟨_, here⟩).ne'
  have h := h.resolve_right count
  -- Of all seen pairs only `(other, c)` hears the moved unit.
  rw [sum_eq_single_of_mem (other, c) there fun pair _ far => ?_] at h
  · set score := layerScores weights other c with score_def
    have total : (∑ q, Real.exp (score q)) ≠ 0 :=
      (sum_pos (fun q _ => Real.exp_pos _) ⟨x, mem_univ x⟩).ne'
    have writes : ∀ q, unitProduct (Pi.single other 1) (weights.2.1 own) (weights.2.2 own) other c q =
        two * peak top bottom (x + c) q := fun q => by
      simp [unitProduct, weights_def, own_def, pairTable, peak]
    have wrong : other + c ≠ x + c := fun same => apart (add_right_cancel same)
    simp only [writes] at h
    have value : (∑ q, Real.exp (score q) * (two * peak top bottom (x + c) q)) =
        two * bottom * (∑ q, Real.exp (score q)) +
          two * (top - bottom) * Real.exp (score (x + c)) := by
      have each : ∀ q, Real.exp (score q) * (two * peak top bottom (x + c) q) =
          two * bottom * Real.exp (score q) +
            if q = x + c then two * (top - bottom) * Real.exp (score q) else 0 := fun q => by
        by_cases same : q = x + c <;> simp [peak, same] <;> ring
      rw [sum_congr rfl fun q _ => each q, sum_add_distrib, ← mul_sum, Fintype.sum_ite_eq']
    rw [value, show peak top bottom (x + c) (other + c) = bottom by simp [peak, wrong], add_div,
      mul_div_cancel_right₀ _ total, add_sub_cancel_left, div_eq_zero_iff] at h
    have h := h.resolve_right total
    exact mul_ne_zero (mul_ne_zero two_ne (sub_ne_zero.mpr peaked)) (Real.exp_pos _).ne' h
  · have none : (Pi.single other 1 : G → ℝ) pair.1 * weights.2.1 own pair.2 = 0 := by
      by_cases first : pair.1 = other
      · have second : pair.2 ≠ c := fun same => far (Prod.ext first same)
        simp [weights_def, own_def, pairTable, peak, second]
      · simp [first]
    simp [unitProduct, none]

/-- **On no recorded split is such a table at rest** under the cross-entropy, at any decay. The
units read their own pair only, and write one number at the answer and another elsewhere. -/
theorem recorded_peak_table_not_isRestPoint (seed : Fin 10) {one two top bottom : ℝ}
    (two_ne : two ≠ 0) (peaked : top ≠ bottom) (decay : ℝ) :
    ¬IsRestPoint (seenLoss (TablePrice.recordedSeen seed)) decay
      (pairTable (TablePrice.recordedSeen seed) (peak one 0) (peak two 0) (peak top bottom)) := by
  have few : 4 * #(TablePrice.recordedSeen seed)ᶜ < Fintype.card (ZMod 97 × ZMod 97) := by
    rw [(TablePrice.recorded_spread seed).1, Fintype.card_prod, ZMod.card]
    norm_num
  generalize TablePrice.recordedSeen seed = seen at few ⊢
  obtain ⟨x, c, first, -, -, second⟩ := exists_box few (1 : ZMod 97)
  have apart : x + 1 ≠ x := fun same => absurd (add_eq_left.mp same) (by decide)
  exact peak_table_not_isRestPoint apart first second two_ne peaked decay

/-- The plain table of seed 4 that writes the label at the height `3`, at the decay `0.01`. -/
example := recorded_peak_table_not_isRestPoint 4 (one := 1) one_ne_zero
  (show (3 : ℝ) ≠ 0 by norm_num) (1 / 100)

end Transformer.TwoBases.TableAtRest
