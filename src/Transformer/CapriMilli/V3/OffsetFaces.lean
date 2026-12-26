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

* `not_faces_turns`: `bound = log(1 + 2 π m / 10000 ^ (-2 band / headWidth))`, for every band and
  every `m ≥ 1`. For the band `0` this is `log(1 + 2 π m) = 1.985…, 2.608…, …`. So the condition is
  false for arbitrarily large bounds (`exists_not_faces`);
* `not_faces_exchange`: `bound = 2 k log(10000) / headWidth`, when it is at least `1` and there are
  two bands `k` apart: `k log(10000) / 16` for `k = 2, …, 15` at the trained shape.

For every other `bound` nothing is known here. That a point is a copy of the initial point does not
say that a run from there reaches it.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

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

variable {barrier : ℝ} {witness : EuclideanSpace ℝ (Coordinate (divisionShape shape))}
  (inside : ∀ i, decays i → decay * |witness i| < 1) (offsets : ∀ band, witness (.offset band) = 0)
  (gains : ∀ block head, witness (.gain block head) = 1)
  (low : energy (meanLoss activationBound seen) decays eps decay witness < barrier)

include inside offsets gains low

/-- **A low initial point has copies with an offset at `log(1 + 2 π m / base frequency)`**, so the
energy is not high on the faces of this `bound`. The band is any, and `m ≥ 1`. -/
theorem not_faces_turns (band : Band (divisionShape shape).toShape) {turns : ℕ}
    (turns_pos : 0 < turns) : ¬ FacesAbove shape activationBound seen eps decay
      (Real.log (1 + turns * (2 * Real.pi) / baseFrequency (divisionShape shape).toShape band))
        barrier := by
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
  let other : Weights (divisionShape shape) := withTurns (WithLp.ofLp witness) choice
  have at_band : other (.offset band) = bound := by
    change Real.log (Real.exp (witness (.offset band)) + choice band * _ / _) = bound
    rw [offsets, Real.exp_zero, show choice band = turns by simp [choice]]
  have elsewhere {place : Band (divisionShape shape).toShape} (different : place ≠ band) :
      other (.offset place) = 0 :=
    (withTurns_eq_of_zero _ (Pi.single_eq_of_ne different _)).trans (offsets place)
  refine fun faces => (faces (WithLp.toLp 2 other) (fun i decayed => ?_) (fun i free => ?_)
    ⟨.offset band, Bool.false_ne_true, ?_⟩).not_gt ((energy_withTurns _ choice).trans_lt low)
  · refine lt_of_eq_of_lt (congrArg (decay * |·|) (withTurns_of_ne _ _ fun place same => ?_))
      (inside i decayed)
    subst same
    exact Bool.false_ne_true decayed
  · change |other i| ≤ bound
    cases i with
    | offset place =>
      by_cases same : place = band
      · rw [same, at_band, abs_of_pos (one_pos.trans bound_gt)]
      · rw [elsewhere same, abs_zero]
        exact (one_pos.trans bound_gt).le
    | gain block head =>
      change |witness (.gain block head)| ≤ bound
      rw [gains, abs_one]
      exact bound_gt.le
    | _ => exact absurd rfl free
  · change |other (.offset band)| = bound
    rw [at_band, abs_of_pos (one_pos.trans bound_gt)]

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
  refine ⟨_, ?_, not_faces_turns inside offsets gains low band turns_pos⟩
  rw [ge_iff_le, Real.le_log_iff_exp_le (by positivity)]
  linarith

/-- **A low initial point has a copy with two offsets at `2 k log(10000) / headWidth`**, one up and
one down, for two bands `k` apart. At the trained shape this is `k log(10000) / 16`, and
`1 ≤ bound` holds for `k ≥ 2`. -/
theorem not_faces_exchange {first second : Band (divisionShape shape).toShape} {bound : ℝ}
    (value : bound = 2 * ((second.val : ℝ) - first.val) * Real.log 10000 /
      (divisionShape shape).headWidth) (bound_ge : 1 ≤ bound) :
    ¬ FacesAbove shape activationBound seen eps decay bound barrier := by
  let order : Equiv.Perm (Band (divisionShape shape).toShape) := Equiv.swap first second
  let other : Weights (divisionShape shape) := exchanged (WithLp.ofLp witness) order
  have offset_eq (band : Band (divisionShape shape).toShape) : other (.offset band) =
      2 * ((band.val : ℝ) - (order band).val) * Real.log 10000 /
        (divisionShape shape).headWidth := by
    change exchanged _ order _ = _
    rw [exchanged_offset, log_baseFrequency_div]
    exact (congrArg (· + _) (offsets _)).trans (zero_add _)
  have at_second : other (.offset second) = bound := by
    rw [offset_eq, value, show order second = first from Equiv.swap_apply_right _ _]
  have at_first : other (.offset first) = -bound := by
    rw [offset_eq, value, show order first = second from Equiv.swap_apply_left _ _]
    ring
  have bound_pos : 0 < bound := one_pos.trans_le bound_ge
  refine fun faces => (faces (WithLp.toLp 2 other) (fun i decayed => ?_) (fun i free => ?_)
    ⟨.offset second, Bool.false_ne_true, ?_⟩).not_gt ((energy_exchanged _ order).trans_lt low)
  · refine lt_of_eq_of_lt (congrArg (decay * |·|) (exchanged_of_decays _ order decayed))
      (inside (movedCoordinate order i) ?_)
    rwa [decays_movedCoordinate]
  · change |other i| ≤ bound
    cases i with
    | offset band =>
      by_cases is_first : band = first
      · rw [is_first, at_first, abs_neg, abs_of_pos bound_pos]
      by_cases is_second : band = second
      · rw [is_second, at_second, abs_of_pos bound_pos]
      rw [offset_eq, show order band = band from Equiv.swap_apply_of_ne_of_ne is_first is_second,
        sub_self, mul_zero, zero_mul, zero_div, abs_zero]
      exact bound_pos.le
    | gain block head =>
      exact (congrArg abs (gains block head)).trans_le (abs_one.trans_le bound_ge)
    | _ => exact absurd rfl free
  · exact (congrArg abs at_second).trans (abs_of_pos bound_pos)

/-! The witnesses, at the trained shape: gains `1` and every other number `0`, below a barrier over
its energy; and the hand-written weights of `exists_trained_low_energy`, below `log 2 / 903264`,
with the bounds `log(1 + 2 π) = 1.985…` and `2 log(10000) / 16 = 1.151…`. -/

example (height : ℝ) := exists_not_faces (shape := trainedShape) (activationBound := 6)
  (seen := Finset.univ) (eps := 1 / 10 ^ 8) (decay := 1 / 100)
  (witness := WithLp.toLp 2 (undecayedStart trainedShape)) (fun i decayed => by
    cases i <;> first | (simp [undecayedStart]; done) | exact absurd decayed Bool.false_ne_true)
  (fun _ => rfl) (fun _ _ => rfl) (lt_add_one _) height

example : ∃ decay > 0, ∃ eps > 0,
    ¬ FacesAbove trainedShape 6 Finset.univ eps decay (Real.log (1 + 2 * Real.pi))
        (Real.log 2 / 903264) ∧
      ¬ FacesAbove trainedShape 6 Finset.univ eps decay (2 * Real.log 10000 / 16)
        (Real.log 2 / 903264) := by
  obtain ⟨weights, offsets, gains, decayBound, decayBound_pos, low⟩ :=
    exists_trained_low_energy (activationBound := 6) (by norm_num)
  obtain ⟨decay, decay_pos, decay_lt⟩ := exists_between decayBound_pos
  obtain ⟨inside, epsBound, epsBound_pos, low⟩ := low decay decay_pos decay_lt
  obtain ⟨eps, eps_pos, eps_lt⟩ := exists_between epsBound_pos
  have small := low eps eps_pos eps_lt
  refine ⟨decay, decay_pos, eps, eps_pos, ?_, ?_⟩
  · have wrong := not_faces_turns (shape := trainedShape) (fun i _ => inside i) offsets gains small
      (0 : Fin 16) (turns := 1) one_pos
    have frequency : baseFrequency (divisionShape trainedShape).toShape (0 : Fin 16) = 1 := by
      simp [baseFrequency]
    rwa [frequency, Nat.cast_one, one_mul, div_one] at wrong
  · refine not_faces_exchange (shape := trainedShape) (fun i _ => inside i) offsets gains small
      (first := (0 : Fin 16)) (second := (2 : Fin 16)) ?_ ?_
    · change _ = 2 * (((2 : ℕ) : ℝ) - (0 : ℕ)) * Real.log 10000 / (32 : ℕ)
      push_cast
      ring
    · have large : (8 : ℝ) ≤ Real.log 10000 := by
        rw [Real.le_log_iff_exp_le (by norm_num)]
        calc Real.exp 8 = Real.exp 1 ^ 8 := by rw [← Real.exp_natCast_mul]; norm_num
          _ ≤ 2.7182818286 ^ 8 := by gcongr; exact Real.exp_one_lt_d9.le
          _ ≤ 10000 := by norm_num
      linarith

end Transformer.CapriMilli.V3
