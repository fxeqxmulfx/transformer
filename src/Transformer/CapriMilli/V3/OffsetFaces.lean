module

public import Transformer.CapriMilli.V3.OffsetEnergy
public import Transformer.CapriMilli.V3.RightTable

/-!
# Capri-Milli v3: bounds of the offsets that the energy cannot wall off

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference` and `train_division`;
`experiments/capri_milli_v2/capri_milli_v2.cu`, `Layout` and `adamw`, which v3 shares;
`review/flat_spectrum.md`, WD13 and WD17, for the energy. The theorems are not in the source.

`RightTable` lets training end at right answers, or lets an offset of LeRoPE or a gain of SSMax
reach a number `bound`. It excludes the second case when the energy is at least `log 2 / 903264` at
every point of the decay box where an offset or a gain is `bound` in absolute value and the others
are at most `bound` (`FacesAbove`). It also asks for an initial point, with the offsets `0` and the
gains `1`, below this number. For some `bound` the two contradict each other, because the initial
point has copies with the same energy (`OffsetEnergy`):

* `eventually_not_faces_turns`: `log(1 + 2 π m / 10000 ^ (-2 band / headWidth))`, for every band and
  every `m ≥ 1`. For the band `0` this is `log(1 + 2 π m) = 1.985…, 2.608…, …`. So the condition is
  false for arbitrarily large bounds (`exists_not_faces`);
* `eventually_not_faces_exchange` (`OffsetFacesExchange`): `2 k log(10000) / headWidth`, when it is
  above `1` and there are two bands `k` apart: `k log(10000) / 16` for `k = 2, …, 15` at the trained
  shape.

It is false for these bounds and for all bounds in an interval around each, because the copy lies
strictly below the number and the energy is continuous (`eventually_not_faces`). The length of the
intervals is not computed, and for the bounds between them nothing is known here. That a point is a
copy of the initial point does not say that a run from there reaches it.

For the recorded runs of the task a look at the weights tells more than these theorems. In the
weight files of the ten seeds of `experiments/capri_milli_convergence/task.md` the gains reach
`90.7` and the offsets `12.7`, and after `400000` updates the largest offset of each is between
`6.3` and `12.7`. So for the small bounds named here these runs are in the case of an escape.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Filter Topology
open Capri (Band baseFrequency)
open Grokking.FlatSpectrum.DivisionSum (Question)
open Grokking.Protocol.AdamConvergence

variable {shape : Shape} {activationBound eps decay : ℝ} {seen : Finset Question}

/-- The condition by which `RightTable` excludes an escape: the energy is at least `barrier` at
every point of the decay box where an offset or a gain is `bound` in absolute value and the others
are at most `bound`. -/
def FacesAbove (shape : Shape) (activationBound : ℝ) (seen : Finset Question)
    (eps decay bound barrier : ℝ) : Prop :=
  ∀ point : EuclideanSpace ℝ (Coordinate (divisionShape shape)),
    (∀ i, decays i → decay * |point i| < 1) → (∀ i, ¬ decays i → |point i| ≤ bound) →
      (∃ i, ¬ decays i ∧ |point i| = bound) →
        barrier ≤ energy (meanLoss activationBound seen) decays eps decay point

variable {barrier : ℝ}

/-- **Around the largest offset of a low point the faces are not high.** The point is in the decay
box, its energy is below `barrier`, its gains are `1`, and `bound > 1` is the largest absolute value
of its offsets. Scale all offsets together: the largest one runs through the numbers near `bound`,
and the energy, which is continuous, stays below `barrier`. -/
theorem eventually_not_faces {bound : ℝ} (bound_gt : 1 < bound) (decay_pos : 0 < decay)
    {other : Weights (divisionShape shape)} (inside : ∀ i, decays i → decay * |other i| < 1)
    (gains : ∀ block head, other (.gain block head) = 1)
    (offsets_le : ∀ band, |other (.offset band)| ≤ bound)
    {band : Band (divisionShape shape).toShape} (reached : |other (.offset band)| = bound)
    (low : energy (meanLoss activationBound seen) decays eps decay (WithLp.toLp 2 other) <
      barrier) :
    ∀ᶠ near in 𝓝 bound, ¬ FacesAbove shape activationBound seen eps decay near barrier := by
  have bound_pos : 0 < bound := one_pos.trans bound_gt
  let copy (near : ℝ) : Weights (divisionShape shape)
    | .offset place => near / bound * other (.offset place)
    | coordinate => other coordinate
  have copy_bound : copy bound = other := by
    funext coordinate
    cases coordinate <;> simp [copy, bound_pos.ne']
  have continuous : Continuous copy := by
    refine continuous_pi fun coordinate => ?_
    cases coordinate with
    | offset place => exact (continuous_id.div_const bound).mul continuous_const
    | _ => exact continuous_const
  have energies : ContinuousAt (fun near => energy (meanLoss activationBound seen) decays eps decay
      (WithLp.toLp 2 (copy near))) bound := by
    refine ContinuousAt.comp (g := energy (meanLoss activationBound seen) decays eps decay) ?_
      ((PiLp.continuous_toLp 2 _).comp continuous).continuousAt
    refine continuousAt_energy (analyticAt_meanLoss _ _ _).continuousAt eps decay_pos ?_
    simpa only [Function.comp_apply, copy_bound] using inside
  filter_upwards [energies.tendsto.eventually_lt_const (by simpa only [copy_bound] using low),
    eventually_gt_nhds bound_gt] with near near_low near_gt faces
  have near_pos : 0 < near := one_pos.trans near_gt
  have scaled (place : Band (divisionShape shape).toShape) :
      |copy near (.offset place)| = near / bound * |other (.offset place)| := by
    change |near / bound * _| = _
    rw [abs_mul, abs_of_pos (div_pos near_pos bound_pos)]
  refine (faces (WithLp.toLp 2 (copy near)) (fun i decayed => ?_) (fun i free => ?_)
    ⟨.offset band, Bool.false_ne_true, ?_⟩).not_gt near_low
  · cases i <;> first | exact inside _ decayed | exact absurd decayed Bool.false_ne_true
  · cases i with
    | offset place =>
      refine (scaled place).trans_le ((mul_le_mul_of_nonneg_left (offsets_le place)
        (div_pos near_pos bound_pos).le).trans_eq (div_mul_cancel₀ _ bound_pos.ne'))
    | gain block head => exact ((congrArg abs (gains block head)).trans abs_one).trans_le near_gt.le
    | _ => exact absurd rfl free
  · exact (scaled band).trans (by rw [reached, div_mul_cancel₀ _ bound_pos.ne'])

variable {witness : EuclideanSpace ℝ (Coordinate (divisionShape shape))} (decay_pos : 0 < decay)
  (inside : ∀ i, decays i → decay * |witness i| < 1) (offsets : ∀ band, witness (.offset band) = 0)
  (gains : ∀ block head, witness (.gain block head) = 1)
  (low : energy (meanLoss activationBound seen) decays eps decay witness < barrier)

include decay_pos inside offsets gains low

/-- **A low initial point has copies with an offset at `log(1 + 2 π m / base frequency)`**, so the
energy is not high on the faces of this `bound`, nor on those of the bounds near it. The band is
any, and `m ≥ 1`. -/
theorem eventually_not_faces_turns (band : Band (divisionShape shape).toShape) {turns : ℕ}
    (turns_pos : 0 < turns) : ∀ᶠ bound in
      𝓝 (Real.log (1 + turns * (2 * Real.pi) / baseFrequency (divisionShape shape).toShape band)),
        ¬ FacesAbove shape activationBound seen eps decay bound barrier := by
  set bound := Real.log
    (1 + turns * (2 * Real.pi) / baseFrequency (divisionShape shape).toShape band) with bound_def
  have bound_gt : 1 < bound := by
    have frequency_le : baseFrequency (divisionShape shape).toShape band ≤ 1 :=
      Real.rpow_le_one_of_one_le_of_nonpos (by norm_num) (div_nonpos_of_nonpos_of_nonneg
        (neg_nonpos.2 (by positivity)) (Nat.cast_nonneg _))
    have one_le : (1 : ℝ) ≤ turns := by exact_mod_cast turns_pos
    have turn_le : 2 * Real.pi ≤
        turns * (2 * Real.pi) / baseFrequency (divisionShape shape).toShape band := by
      rw [le_div_iff₀ (baseFrequency_pos band)]
      nlinarith [Real.pi_pos]
    rw [bound_def, Real.lt_log_iff_exp_lt (by linarith [Real.pi_pos])]
    linarith [Real.exp_one_lt_d9, Real.two_le_pi]
  let choice : Band (divisionShape shape).toShape → ℕ := Pi.single band turns
  have at_band : withTurns (WithLp.ofLp witness) choice (.offset band) = bound := by
    change Real.log (Real.exp (witness (.offset band)) + choice band * _ / _) = bound
    rw [offsets, Real.exp_zero, show choice band = turns by simp [choice]]
  have size : |withTurns (WithLp.ofLp witness) choice (.offset band)| = bound := by
    rw [at_band, abs_of_pos (one_pos.trans bound_gt)]
  refine eventually_not_faces (other := withTurns (WithLp.ofLp witness) choice) bound_gt decay_pos
    (fun i decayed => ?_) (fun block head => gains block head) (fun place => ?_) size
      ((energy_withTurns _ choice).trans_lt low)
  · rw [withTurns_of_ne _ _ fun place same => ?_]
    · exact inside i decayed
    · subst same
      exact Bool.false_ne_true decayed
  · by_cases same : place = band
    · rw [same, size]
    · rw [withTurns_eq_of_zero _ (Pi.single_eq_of_ne same _), offsets, abs_zero]
      exact (one_pos.trans bound_gt).le

/-- **The faces are not high for arbitrarily large bounds**, once an initial point is low. -/
theorem exists_not_faces (height : ℝ) :
    ∃ bound ≥ height, ¬ FacesAbove shape activationBound seen eps decay bound barrier := by
  let band : Band (divisionShape shape).toShape := ⟨0, shape.bands.pos⟩
  have frequency_pos := baseFrequency_pos (shape := divisionShape shape) band
  obtain ⟨turns, large⟩ := exists_nat_ge
    (Real.exp height * baseFrequency (divisionShape shape).toShape band / (2 * Real.pi))
  rw [div_le_iff₀ (by positivity), ← le_div_iff₀ frequency_pos] at large
  have turns_pos : 0 < turns := Nat.pos_of_ne_zero fun zero => by
    rw [zero, Nat.cast_zero, zero_mul, zero_div] at large
    exact large.not_gt (Real.exp_pos height)
  refine ⟨_, ?_, (eventually_not_faces_turns decay_pos inside offsets gains low band
    turns_pos).self_of_nhds⟩
  rw [ge_iff_le, Real.le_log_iff_exp_le (by positivity)]
  linarith

/-! The witnesses, at the trained shape: gains `1` and every other number `0`, below a barrier over
its energy; and the hand-written weights of `exists_trained_low_energy`, below `log 2 / 903264`,
with the bounds around `log(1 + 2 π) = 1.985…`. -/

example (height : ℝ) := exists_not_faces (shape := trainedShape) (activationBound := 6)
  (seen := Finset.univ) (eps := 1 / 10 ^ 8) (decay := 1 / 100)
  (witness := WithLp.toLp 2 (undecayedStart trainedShape)) (by norm_num) (fun i decayed => by
    cases i <;> first | (simp [undecayedStart]; done) | exact absurd decayed Bool.false_ne_true)
  (fun _ => rfl) (fun _ _ => rfl) (lt_add_one _) height

example : ∃ decay > 0, ∃ eps > 0, ∀ᶠ bound in 𝓝 (Real.log (1 + 2 * Real.pi)),
    ¬ FacesAbove trainedShape 6 Finset.univ eps decay bound (Real.log 2 / 903264) := by
  obtain ⟨weights, offsets, gains, decayBound, decayBound_pos, low⟩ :=
    exists_trained_low_energy (activationBound := 6) (by norm_num)
  obtain ⟨decay, decay_pos, decay_lt⟩ := exists_between decayBound_pos
  obtain ⟨inside, epsBound, epsBound_pos, low⟩ := low decay decay_pos decay_lt
  obtain ⟨eps, eps_pos, eps_lt⟩ := exists_between epsBound_pos
  have wrong := eventually_not_faces_turns (shape := trainedShape) decay_pos (fun i _ => inside i)
    offsets gains (low eps eps_pos eps_lt) (0 : Fin 16) (turns := 1) one_pos
  have frequency : baseFrequency (divisionShape trainedShape).toShape (0 : Fin 16) = 1 := by
    simp [baseFrequency]
  rw [frequency, Nat.cast_one, one_mul, div_one] at wrong
  exact ⟨decay, decay_pos, eps, eps_pos, wrong⟩

end Transformer.CapriMilli.V3
