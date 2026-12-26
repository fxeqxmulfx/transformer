module

public import Transformer.CapriMilli.V3.OffsetFaces

/-!
# Capri-Milli v3: bounds that an exchange of two bands reaches

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference` and `train_division`;
`experiments/capri_milli_v2/capri_milli_v2.cu`, `Layout` and `adamw`, which v3 shares. The theorems
are not in the source.

An initial point has the offsets `0`. Exchange two of its bands in all queries and keys; then the
offsets of these two bands are the logarithms of the ratios of their base frequencies, one the
negative of the other, and no logit changes (`OffsetExchange`). So `FacesAbove`, the condition of
`RightTable` that the energy is high wherever an offset or a gain reaches `bound`, is false for this
distance and all bounds near it, if it is above `1` (`eventually_not_faces_exchange`). At the
trained shape these are `k log(10000) / 16`, `k = 2, …, 15`, from `1.15` to `8.63`.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Filter Topology
open Capri (Band baseFrequency)
open Grokking.FlatSpectrum.DivisionSum (Question)
open Grokking.Protocol.AdamConvergence

variable {shape : Shape} {activationBound eps decay barrier : ℝ} {seen : Finset Question}

variable {witness : EuclideanSpace ℝ (Coordinate (divisionShape shape))} (decay_pos : 0 < decay)
  (inside : ∀ i, decays i → decay * |witness i| < 1) (offsets : ∀ band, witness (.offset band) = 0)
  (gains : ∀ block head, witness (.gain block head) = 1)
  (low : energy (meanLoss activationBound seen) decays eps decay witness < barrier)

include decay_pos inside offsets gains low

/-- **A low initial point has a copy with two offsets at `2 k log(10000) / headWidth`**, one up and
one down, for two bands `k` apart, so the energy is not high on the faces of this `bound` and of
those near it, if it is above `1`. At the trained shape it is `k log(10000) / 16`, and above `1` for
`k ≥ 2`. -/
theorem eventually_not_faces_exchange {first second : Band (divisionShape shape).toShape}
    {bound : ℝ} (value : bound = 2 * ((second.val : ℝ) - first.val) * Real.log 10000 /
      (divisionShape shape).headWidth) (bound_gt : 1 < bound) :
    ∀ᶠ near in 𝓝 bound, ¬ FacesAbove shape activationBound seen eps decay near barrier := by
  let order : Equiv.Perm (Band (divisionShape shape).toShape) := Equiv.swap first second
  have offset_eq (band : Band (divisionShape shape).toShape) :
      exchanged (WithLp.ofLp witness) order (.offset band) =
        2 * ((band.val : ℝ) - (order band).val) * Real.log 10000 /
          (divisionShape shape).headWidth := by
    rw [exchanged_offset, log_baseFrequency_div]
    exact (congrArg (· + _) (offsets _)).trans (zero_add _)
  have bound_pos : 0 < bound := one_pos.trans bound_gt
  have at_second : |exchanged (WithLp.ofLp witness) order (.offset second)| = bound := by
    rw [offset_eq, show order second = first from Equiv.swap_apply_right _ _, ← value,
      abs_of_pos bound_pos]
  refine eventually_not_faces (other := exchanged (WithLp.ofLp witness) order) bound_gt decay_pos
    (fun i decayed => ?_) (fun block head => gains block head) (fun band => ?_) at_second
      ((energy_exchanged _ order).trans_lt low)
  · rw [exchanged_of_decays _ order decayed]
    exact inside (movedCoordinate order i) (by rwa [decays_movedCoordinate])
  · by_cases is_second : band = second
    · rw [is_second, at_second]
    by_cases is_first : band = first
    · rw [is_first, offset_eq, show order first = second from Equiv.swap_apply_left _ _, ← abs_neg,
        ← abs_of_pos bound_pos, value]
      exact (congrArg abs (by ring)).le
    · rw [offset_eq, show order band = band from Equiv.swap_apply_of_ne_of_ne is_first is_second,
        sub_self, mul_zero, zero_mul, zero_div, abs_zero]
      exact bound_pos.le

/-! The witness, at the trained shape: the hand-written weights of `exists_trained_low_energy`,
below `log 2 / 903264`, with the bounds around `2 log(10000) / 16 = 1.151…`. -/


example : ∃ decay > 0, ∃ eps > 0, ∀ᶠ bound in 𝓝 (2 * Real.log 10000 / 16),
    ¬ FacesAbove trainedShape 6 Finset.univ eps decay bound (Real.log 2 / 903264) := by
  obtain ⟨weights, offsets, gains, decayBound, decayBound_pos, low⟩ :=
    exists_trained_low_energy (activationBound := 6) (by norm_num)
  obtain ⟨decay, decay_pos, decay_lt⟩ := exists_between decayBound_pos
  obtain ⟨inside, epsBound, epsBound_pos, low⟩ := low decay decay_pos decay_lt
  obtain ⟨eps, eps_pos, eps_lt⟩ := exists_between epsBound_pos
  refine ⟨decay, decay_pos, eps, eps_pos, eventually_not_faces_exchange (shape := trainedShape)
    decay_pos (fun i _ => inside i) offsets gains (low eps eps_pos eps_lt) (first := (0 : Fin 16))
      (second := (2 : Fin 16)) ?_ ?_⟩
  · change _ = 2 * (((2 : ℕ) : ℝ) - (0 : ℕ)) * Real.log 10000 / (32 : ℕ)
    push_cast
    ring
  · have large : (9 : ℝ) ≤ Real.log 10000 := by
      rw [Real.le_log_iff_exp_le (by norm_num)]
      calc Real.exp 9 = Real.exp 1 ^ 9 := by rw [← Real.exp_natCast_mul]; norm_num
        _ ≤ 2.7182818286 ^ 9 := by gcongr; exact Real.exp_one_lt_d9.le
        _ ≤ 10000 := by norm_num
    linarith

end Transformer.CapriMilli.V3
