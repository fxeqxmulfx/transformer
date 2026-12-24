module

public import Transformer.CapriMilli.Wide.JointBound
public import Transformer.CapriMilli.Wide.JointGap

/-!
# A much wider Capri-Milli, all weights trained together: the bound in terms of the gap

`rest_excess_le` with the gap of the features in place of the rows that read them off: if every
combination of the features with the coefficient `1` at some question is at least `gap` long, then
at a point of rest no write of mean square at most `1` improves a question by more than

`3 N C / gap² (decay eps + size² N / gap √(2 scale eps decay))`

(`rest_excess_le_of_hasGap`). For features of bounded length the right side is below any tolerance
once the decay is below a bound that depends on the gap, the tolerance and the numbers of questions
and channels, but not on the point, the table, the stream before the write, or the width of the
layer (`rest_nearly_best`). This uniformity is what training of all weights together needs, since
there the features move too.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, in the real arithmetic
of `CapriMilli.V3.Defs`.
-/

@[expose] public section

open Filter Topology
open Transformer.Landscape.Neural (crossEntropy)

namespace Transformer.CapriMilli.Wide

variable {question unit channel category : Type*} [Fintype question] [Fintype unit]
  [Fintype channel] [Fintype category] {eps scale decay gap size : ℝ}
  {features : question → unit → ℝ} {base : question → channel → ℝ} {rows : category → channel → ℝ}
  {target : question → category} {down : EuclideanSpace ℝ (unit × channel)}

/-- **At rest every question has nearly the best last write**, for features with a gap. -/
theorem rest_excess_le_of_hasGap (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (scale_nonneg : 0 ≤ scale) (room : Fintype.card category < Fintype.card channel)
    (rows_le : ∀ answer, rows answer ⬝ᵥ rows answer ≤ Fintype.card channel)
    (features_le : ∀ item, features item ⬝ᵥ features item ≤ size ^ 2) (gap_pos : 0 < gap)
    (has : HasGap gap features)
    (rests : RestsAt (stageLoss eps scale decay features base rows target) down)
    (item : question) {write : channel → ℝ} (write_le : write ⬝ᵥ write ≤ Fintype.card channel) :
    crossEntropy (scoresAfter scale rows (base item) (written eps features down item))
        (target item) ≤
      crossEntropy (scoresAfter scale rows (base item) write) (target item) +
        restExcess (Fintype.card question) (Fintype.card channel) (1 / gap) size scale eps
          decay := by
  choose duals reads duals_le using fun item => has.exists_readsOff gap_pos item
  exact rest_excess_le eps_pos decay_pos scale_nonneg (by positivity) room rows_le features_le reads
    duals_le rests item write_le

/-- **A decay bound for a tolerance**, the same for every point, table and stream. -/
theorem exists_decay_restExcess_lt (questions channels reach size scale eps : ℝ) {tolerance : ℝ}
    (tolerance_pos : 0 < tolerance) : ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound →
      restExcess questions channels reach size scale eps decay < tolerance := by
  obtain ⟨decayBound, bound_pos, near⟩ := Metric.eventually_nhds_iff.1
    ((tendsto_restExcess questions channels reach size scale eps).eventually_lt_const tolerance_pos)
  exact ⟨decayBound, bound_pos, fun decay positive small => near (by
    rwa [Real.dist_eq, sub_zero, abs_of_pos positive])⟩

/-- **Nearly the best last write at rest, for every small decay.** -/
theorem rest_nearly_best (eps_pos : 0 < eps) (scale_nonneg : 0 ≤ scale)
    (room : Fintype.card category < Fintype.card channel) (gap_pos : 0 < gap) (size : ℝ)
    {tolerance : ℝ} (tolerance_pos : 0 < tolerance) :
    ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound →
      ∀ (features : question → unit → ℝ) (base : question → channel → ℝ)
        (rows : category → channel → ℝ) (target : question → category)
        (down : EuclideanSpace ℝ (unit × channel)),
      (∀ answer, rows answer ⬝ᵥ rows answer ≤ Fintype.card channel) →
      (∀ item, features item ⬝ᵥ features item ≤ size ^ 2) → HasGap gap features →
      RestsAt (stageLoss eps scale decay features base rows target) down →
      ∀ item, ∀ write : channel → ℝ, write ⬝ᵥ write ≤ Fintype.card channel →
        crossEntropy (scoresAfter scale rows (base item) (written eps features down item))
            (target item) <
          crossEntropy (scoresAfter scale rows (base item) write) (target item) + tolerance := by
  obtain ⟨decayBound, bound_pos, small⟩ := exists_decay_restExcess_lt (Fintype.card question)
    (Fintype.card channel) (1 / gap) size scale eps tolerance_pos
  exact ⟨decayBound, bound_pos, fun decay decay_pos below features base rows target down rows_le
    features_le has rests item write write_le =>
      (rest_excess_le_of_hasGap eps_pos decay_pos scale_nonneg room rows_le features_le gap_pos has
        rests item write_le).trans_lt (by linarith [small decay decay_pos below])⟩

/-! The witnesses: two questions with the unit rows of two units, two classes with the same row
`(1, 1, 1)`, and the zero matrix. -/

example := rest_excess_le (eps := 1) (scale := 1) (decay := 1) (reach := 1) (size := 1) one_pos
  one_pos zero_le_one zero_le_one (by simp) (fun _ => by simp [dotProduct])
    (fun item => by simp [dotProduct]) readsOff_one (fun _ => by simp [dotProduct])
      (restsAt_zero_of_alike _ 0 (fun _ : Fin 3 => 1) (id : Fin 2 → Fin 2) 1 1 zero_le_one) 0
        (write := 1) (by simp [dotProduct])

example := rest_excess_le_of_hasGap (eps := 1) (scale := 1) (decay := 1) (size := 1) one_pos
  one_pos zero_le_one (by simp) (fun _ => by simp [dotProduct])
    (fun item => by simp [dotProduct]) one_pos hasGap_one
      (restsAt_zero_of_alike _ 0 (fun _ : Fin 3 => 1) (id : Fin 2 → Fin 2) 1 1 zero_le_one) 0
        (write := 1) (by simp [dotProduct])

example := exists_decay_restExcess_lt 2 3 1 1 1 1 one_pos

example := rest_nearly_best (question := Fin 2) (unit := Fin 2) (channel := Fin 3)
  (category := Fin 2) (eps := 1) (scale := 1) one_pos zero_le_one (by simp) (gap := 1) one_pos 1
    (tolerance := 1) one_pos

end Transformer.CapriMilli.Wide
