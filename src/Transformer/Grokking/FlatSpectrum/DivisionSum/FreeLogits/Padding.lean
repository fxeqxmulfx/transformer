module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits.EmptyNetwork
public import Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits.LineForm

/-!
# With a shared readout no width removes the second-order limits of a narrower network

Source: as in `SharedReadout`. The statements are not there.

Add units whose three numbers are all `0` to a network with a shared readout (`padded`). Along any line
the logits of the larger network are those of the smaller one up to the third order, because a new unit
needs all of its three numbers (`sharedLogit_padded_line`). So a second-order limit of AdamW of the
smaller network is one of the larger network (`padded_second_order`), with the same answers
(`sharedLogit_padded`). The empty network is the case without units. Whatever a network of a small
width answers wrongly at such a limit, one wave too few for instance, a network of any larger width
answers wrongly at a second-order limit as well.

What this does not say: that runs of the larger network end there. For the empty network this is
`exists_ball_run_to_empty_network`.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits

open Transformer.Grokking.FlatSpectrum.Training
open Transformer.Grokking.Geometry (probability probability_pos sum_probability)
open Transformer.Grokking.Protocol.AdamConvergence
open Transformer.Landscape.Neural (crossEntropy)

variable {pair summand candidate width extra : Type*} [Fintype candidate] [Fintype width]
  [Fintype extra]

/-- The network with new units whose numbers are all `0`. -/
def padded (weights : SharedPlace pair summand candidate width → ℝ) :
    SharedPlace pair summand candidate (width ⊕ extra) → ℝ :=
  fun place => Sum.elim (fun unit => weights (place.1, unit)) (fun _ => 0) place.2

omit [Fintype candidate] in
/-- The new units change no logit. -/
theorem sharedLogit_padded (weights : SharedPlace pair summand candidate width → ℝ)
    (question : pair × summand) (option : candidate) :
    sharedLogit (padded (extra := extra) weights) question option =
      sharedLogit weights question option := by
  simp [sharedLogit, padded]

omit [Fintype candidate] in
/-- Along a line the new units enter to the third order. -/
lemma sharedLogit_padded_line (weights : SharedPlace pair summand candidate width → ℝ)
    (direction : SharedPlace pair summand candidate (width ⊕ extra) → ℝ) (time : ℝ)
    (question : pair × summand) (option : candidate) :
    sharedLogit (padded weights + time • direction) question option =
      sharedLogit (weights + time • fun place => direction (place.1, .inl place.2)) question option +
        time ^ 3 * sharedLogit (fun place : SharedPlace pair summand candidate extra =>
          direction (place.1, .inr place.2)) question option := by
  simp only [sharedLogit, padded, Fintype.sum_sum_type, Pi.add_apply, Pi.smul_apply, smul_eq_mul,
    Sum.elim_inl, Sum.elim_inr, zero_add, Finset.mul_sum]
  congr 1
  exact Finset.sum_congr rfl fun unit _ => by ring

/-- The cross-entropy changes by at most twice the largest change of a logit. -/
lemma abs_crossEntropy_sub_le (first second : candidate → ℝ) (target : candidate) {size : ℝ}
    (small : ∀ option, |first option - second option| ≤ size) :
    |crossEntropy first target - crossEntropy second target| ≤ 2 * size := by
  have mean (logits change : candidate → ℝ) (bound : ∀ option, |change option| ≤ size) :
      |∑ option, probability logits option * change option| ≤ size := by
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    refine (Finset.sum_le_sum fun option _ => (?_ : _ ≤ probability logits option * size)).trans ?_
    · rw [abs_mul, abs_of_pos (probability_pos _ _)]
      exact mul_le_mul_of_nonneg_left (bound option) (probability_pos _ _).le
    · rw [← Finset.sum_mul, sum_probability _ target, one_mul]
  have forward := crossEntropy_first_order second first target
  have backward := crossEntropy_first_order first second target
  have small' (option : candidate) : |second option - first option| ≤ size := by
    rw [abs_sub_comm]
    exact small option
  have upper := abs_le.1 (mean first (fun option => second option - first option) small')
  have lower := abs_le.1 (mean second (fun option => first option - second option) small)
  have own := abs_le.1 (small target)
  rw [abs_le]
  constructor <;> linarith

variable [Fintype pair] [Fintype summand] {seen : Finset (pair × summand)}
  {label : pair × summand → candidate}

/-- The losses of the two networks agree along a line up to the third order. -/
lemma sharedLoss_padded_line (weights : SharedPlace pair summand candidate width → ℝ)
    (direction : SharedPlace pair summand candidate (width ⊕ extra) → ℝ) :
    ∃ room : ℝ, ∀ time : ℝ, |time| ≤ 1 →
      |sharedLoss seen label (WithLp.toLp 2 (padded weights + time • direction)) -
        sharedLoss seen label (WithLp.toLp 2
          (weights + time • fun place => direction (place.1, .inl place.2)))| ≤ room * |time| ^ 3 := by
  set change : pair × summand → candidate → ℝ := sharedLogit
    (fun place : SharedPlace pair summand candidate extra => direction (place.1, .inr place.2))
  refine ⟨(∑ question ∈ seen, 2 * ∑ option, |change question option|) / seen.card,
    fun time _ => ?_⟩
  rw [sharedLoss, sharedLoss, ← sub_div, ← Finset.sum_sub_distrib, abs_div, Nat.abs_cast,
    div_mul_eq_mul_div]
  refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg _)
  rw [Finset.sum_mul]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun question _ => ?_)
  refine (abs_crossEntropy_sub_le (size := |time| ^ 3 * ∑ option, |change question option|) _ _ _
    fun option => ?_).trans_eq (by ring)
  rw [sharedLogit_padded_line, add_sub_cancel_left, abs_mul, abs_pow]
  exact mul_le_mul_of_nonneg_left (Finset.single_le_sum (f := fun option =>
    |change question option|) (fun _ _ => abs_nonneg _) (Finset.mem_univ option)) (by positivity)

/-- **The gradient of the padded network**: that of the smaller one at its places, `0` at the new. -/
theorem lossField_padded (weights : SharedPlace pair summand candidate width → ℝ)
    (place : SharedPlace pair summand candidate (width ⊕ extra)) :
    lossField (sharedLoss seen label) (padded weights) place =
      padded (lossField (sharedLoss seen label) weights) place := by
  classical
  obtain ⟨room, close⟩ := sharedLoss_padded_line (seen := seen) (label := label) weights
    (Pi.single place 1)
  have slope := (slope_eq_and_form_eq analyticAt_sharedLoss analyticAt_sharedLoss _ _ _ _ close).1
  simp only [Pi.single_apply, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq', Finset.mem_univ,
    ite_true] at slope
  rw [slope]
  rcases place with ⟨row, unit | unit⟩
  · rw [Finset.sum_eq_single (row, unit) (fun other _ different => ite_eq_right fun same =>
      different (by simp_all [Prod.ext_iff])) (by simp)]
    simp [padded]
  · simp [padded, Prod.ext_iff]

/-- **A second-order limit stays one when units without weights are added.** Let `weights` satisfy the
identity of a limit of AdamW on the mean cross-entropy, with a second-order form of at least
`-margin |d|²`, `margin ≥ 0`. Then so does the padded network. By `sharedLogit_padded` it gives the
same answers. -/
theorem padded_second_order {weights : SharedPlace pair summand candidate width → ℝ}
    {eps decay margin : ℝ} (eps_pos : 0 < eps) (decay_pos : 0 < decay) (margin_nonneg : 0 ≤ margin)
    (limit : ∀ place, decay * weights place = -(lossField (sharedLoss seen label) weights place /
      (|lossField (sharedLoss seen label) weights place| + eps)))
    (curved : ∀ direction, -margin * ∑ place, direction place ^ 2 ≤
      penalizedCurvature (lossField (sharedLoss seen label)) eps decay weights direction) :
    (∀ place : SharedPlace pair summand candidate (width ⊕ extra), decay * padded weights place =
      -(lossField (sharedLoss seen label) (padded weights) place /
        (|lossField (sharedLoss seen label) (padded weights) place| + eps))) ∧
    ∀ direction : SharedPlace pair summand candidate (width ⊕ extra) → ℝ,
      -margin * ∑ place, direction place ^ 2 ≤ penalizedCurvature
        (lossField (sharedLoss seen label)) eps decay (padded weights) direction := by
  constructor
  · rintro ⟨row, unit | unit⟩
    · rw [lossField_padded]
      exact limit (row, unit)
    · rw [lossField_padded]
      simp [padded]
  · intro direction
    obtain ⟨room, close⟩ := sharedLoss_padded_line (seen := seen) (label := label) weights direction
    have form := (slope_eq_and_form_eq analyticAt_sharedLoss analyticAt_sharedLoss _ _ _ _ close).2
    have split (value : SharedPlace pair summand candidate (width ⊕ extra) → ℝ) :
        ∑ place, value place = ∑ place : SharedPlace pair summand candidate width,
            value (place.1, .inl place.2) +
          ∑ place : SharedPlace pair summand candidate extra, value (place.1, .inr place.2) := by
      simp only [Fintype.sum_prod_type, Fintype.sum_sum_type, Finset.sum_add_distrib]
    have old := curved fun place => direction (place.1, .inl place.2)
    have new : 0 ≤ ∑ place : SharedPlace pair summand candidate extra,
        direction (place.1, .inr place.2) ^ 2 := by positivity
    rw [penalizedCurvature] at old ⊢
    rw [form, split fun place => direction place ^ 2, split fun place =>
      (|lossField (sharedLoss seen label) (padded weights) place| + eps) ^ 2 / eps *
        direction place ^ 2]
    simp only [lossField_padded, padded, Sum.elim_inl, Sum.elim_inr, abs_zero, zero_add]
    rw [← Finset.mul_sum]
    have cost : 0 ≤ decay * (eps ^ 2 / eps * ∑ place : SharedPlace pair summand candidate extra,
        direction (place.1, .inr place.2) ^ 2) := by positivity
    nlinarith [mul_nonneg margin_nonneg new]

/-- The empty network with one unit and two new ones, on two pairs and two summands. -/
example := padded_second_order (extra := Fin 2) (eps := 1) (decay := 1) (margin := 0) one_pos one_pos
  le_rfl (empty_network_is_second_order (width := Fin 1) (Finset.univ : Finset (Fin 2 × Fin 2))
    (fun question => question.1 + question.2) one_pos).1 fun direction => by
      rw [(empty_network_is_second_order (width := Fin 1) (Finset.univ : Finset (Fin 2 × Fin 2))
        (fun question => question.1 + question.2) one_pos).2]
      simp only [neg_zero, zero_mul, one_mul]
      positivity

end Transformer.Grokking.FlatSpectrum.DivisionSum.FreeLogits
