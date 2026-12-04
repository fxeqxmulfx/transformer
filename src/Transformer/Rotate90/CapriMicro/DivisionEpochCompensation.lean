module

public import Transformer.Rotate90.CapriMicro.DivisionEpochRateShares
public import Transformer.Rotate90.CapriMicro.DivisionAdamWReachability

/-!
# Weight displacement of a compensated native AdamW epoch

Source: `review/flat_spectrum.md`, *Compensating for the short batch with positive rates*.
The rate shares apply to the actual scheduled minibatches at moving
weights, starting from either exact seed. The inherited first moment,
adaptive denominators, and decoupled decay remain explicit in the resulting
finite displacement.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Filter Grokking.AdamW
open scoped Topology

/-- The sampler output at a prescribed continuation step and realized state. -/
noncomputable def divisionContinuationSample (s : DivisionAdamWState) (t : ℕ) :
    Reference.Shuffle CapriMini.fullTraining.rows × List (Fin 9312) :=
  (CapriMini.scheduledBatch_total CapriMini.fullTraining (2000 + t) s.table s.sampler).choose

theorem divisionContinuationSample_spec (s : DivisionAdamWState) (t : ℕ) :
    CapriMini.scheduledBatch CapriMini.fullTraining (2000 + t) s.table s.sampler =
      some (divisionContinuationSample s t) :=
  (CapriMini.scheduledBatch_total CapriMini.fullTraining (2000 + t) s.table s.sampler).choose_spec

/-- The native mean gradient at the actual weights before the scheduled batch. -/
noncomputable def divisionContinuationGradient (s : DivisionAdamWState) (t : ℕ) :
    Weights 8 16 4 :=
  divisionBatchGradient CapriMini.epsilon s.weights (divisionContinuationSample s t).2

/-- The full divisor of the raw first moment at the new buffer state. -/
noncomputable def divisionMomentDivisor (s : ScalarState) : ℝ :=
  (1 - (9 / 10 : ℝ) ^ s.clock) *
    (Real.sqrt (s.variance / (1 - (98 / 100 : ℝ) ^ s.clock)) + 1 / 100000000)

/-- Insert the gradient of the actual next batch into the retained coordinate state. -/
theorem divisionContinuation_optimizer {seed : UInt32} {rate : ℕ → ℝ}
    {state : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (state t))
    (t : ℕ) (i : Coordinate 8 16 4) :
    (state (t + 1)).optimizer i =
      scalarNativeStep (9 / 10) (98 / 100) (1 / 100000000) (1 / 100) (rate t)
        ((state t).optimizer i) (divisionContinuationGradient (state t) t i) := by
  have he := Option.some.inj ((divisionAdamWContinuation_step hpath t).symm.trans
    (divisionAdamWStep_eq_some_of_batch (rate t) (2000 + t) (state t)
      (divisionContinuationSample (state t) t).1 (divisionContinuationSample (state t) t).2
      (divisionContinuationSample_spec (state t) t)))
  exact congrArg (fun s : DivisionAdamWState => s.optimizer i) he

private theorem continuation_weight_sub {seed : UInt32} {rate : ℕ → ℝ}
    {state : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (state t))
    (t : ℕ) (i : Coordinate 8 16 4) :
    (state (t + 1)).weights i - (state t).weights i =
      -(rate t * ((state t).weights i / 100 +
        ((state (t + 1)).optimizer i).moment / divisionMomentDivisor ((state (t + 1)).optimizer i))) := by
  unfold DivisionAdamWState.weights
  rw [divisionContinuation_optimizer hpath t i]
  simp only [scalarNativeStep, nextBufferDirection, divisionMomentDivisor, div_div]
  ring

private theorem sum_weight_sub (w : ℕ → ℝ) (n : ℕ) :
    (∑ j ∈ range n, (w (j + 1) - w j)) = w n - w 0 := by
  induction n with
  | zero => simp
  | succ n ih => rw [sum_range_succ, ih]; ring

private theorem rateShare_direction (w m g D : ℕ → ℝ) (reference : ℝ)
    (hm : ∀ j < 10, m (j + 1) = (9 / 10) * m j + (1 - 9 / 10) * g j) :
    (∑ j ∈ range 10, divisionEpochRateShare j * (w j / 100 + m (j + 1) / D j)) =
      w 0 / 100 + ((97 / 193) * ((∑ j ∈ range 10, (divisionEpochSampleCount j : ℝ) * g j) / 4656) +
        (96 / 193) * m 0) / reference +
      ∑ j ∈ range 10, divisionEpochRateShare j *
        ((w j - w 0) / 100 + m (j + 1) * ((D j)⁻¹ - reference⁻¹)) := by
  let E (j : ℕ) := (w j - w 0) / 100 + m (j + 1) * ((D j)⁻¹ - reference⁻¹)
  have he (j : ℕ) : divisionEpochRateShare j * (w j / 100 + m (j + 1) / D j) =
      divisionEpochRateShare j * (w 0 / 100) +
        (divisionEpochRateShare j * m (j + 1)) / reference +
        divisionEpochRateShare j * E j := by
    dsimp only [E]
    simp only [div_eq_mul_inv]
    ring
  simp only [he, sum_add_distrib]
  rw [← sum_mul, divisionEpochRateShare_sum, one_mul, ← sum_div, divisionEpochRateShare_moment m g hm]

/-- An epoch with the compensated rates has this exact coordinate
displacement. The gradient average is weighted by the actual batch
sizes. The first moment entering the epoch contributes explicitly, as
do the changing bias-corrected second moment and decay at moving weights. -/
theorem divisionAdamW_compensatedEpoch_displacement {seed : UInt32} {rate : ℕ → ℝ}
    {state : ℕ → DivisionAdamWState}
    (hpath : ∀ t, divisionAdamWContinuation rate t seed = some (state t))
    (epoch : ℕ) (amplitude : ℝ)
    (hrate : ∀ j < 10, rate (10 * epoch + j) = amplitude * divisionEpochRateShare j)
    (i : Coordinate 8 16 4) (reference : ℝ) :
    let s (j : ℕ) := state (10 * epoch + j)
    let G := (∑ j ∈ range 10, ((divisionContinuationSample (s j) (10 * epoch + j)).2.length : ℝ) *
      divisionContinuationGradient (s j) (10 * epoch + j) i) / 4656
    let error := ∑ j ∈ range 10, divisionEpochRateShare j *
      (((s j).weights i - (s 0).weights i) / 100 +
        ((s (j + 1)).optimizer i).moment *
          ((divisionMomentDivisor ((s (j + 1)).optimizer i))⁻¹ - reference⁻¹))
    (s 10).weights i - (s 0).weights i =
      -(amplitude * ((s 0).weights i / 100 +
        ((97 / 193) * G + (96 / 193) * ((s 0).optimizer i).moment) / reference + error)) := by
  let s (j : ℕ) := state (10 * epoch + j)
  let w (j : ℕ) := (s j).weights i
  let m (j : ℕ) := ((s j).optimizer i).moment
  let g (j : ℕ) := divisionContinuationGradient (s j) (10 * epoch + j) i
  let D (j : ℕ) := divisionMomentDivisor ((s (j + 1)).optimizer i)
  have hm (j : ℕ) (_ : j < 10) :
      m (j + 1) = (9 / 10) * m j + (1 - 9 / 10) * g j := by
    have he := congrArg ScalarState.moment (divisionContinuation_optimizer hpath (10 * epoch + j) i)
    simpa only [m, s, g, Nat.add_assoc, scalarNativeStep] using he
  have hstep (j : ℕ) (hj : j < 10) :
      w (j + 1) - w j =
        -(amplitude * (divisionEpochRateShare j * (w j / 100 + m (j + 1) / D j))) := by
    have he := continuation_weight_sub hpath (10 * epoch + j) i
    rw [hrate j hj, mul_assoc] at he
    simpa only [w, m, D, s, Nat.add_assoc] using he
  have hsum : w 10 - w 0 =
      -(amplitude * ∑ j ∈ range 10, divisionEpochRateShare j * (w j / 100 + m (j + 1) / D j)) := by
    rw [← sum_weight_sub w 10, mul_sum, ← sum_neg_distrib]
    exact sum_congr rfl fun j hj => hstep j (mem_range.mp hj)
  have hcount : (∑ j ∈ range 10,
      (((divisionContinuationSample (s j) (10 * epoch + j)).2.length : ℕ) : ℝ) * g j) =
      ∑ j ∈ range 10, (divisionEpochSampleCount j : ℝ) * g j := by
    apply sum_congr rfl
    intro j hj
    have hl : (divisionContinuationSample (s j) (10 * epoch + j)).2.length =
        divisionEpochSampleCount j :=
      division_scheduledEpochBatch_length epoch j (mem_range.mp hj)
        (divisionContinuationSample_spec (s j) (10 * epoch + j))
    rw [hl]
  have h := hsum.trans (congrArg (fun a : ℝ => -(amplitude * a))
    (rateShare_direction w m g D reference hm))
  rw [← hcount] at h
  exact h

example (η : ℝ) (i : Coordinate 8 16 4) :=
  divisionAdamW_compensatedEpoch_displacement
    (fun t => (divisionAdamWContinuation_total (fun k => η * divisionEpochRateShare k) t 11).choose_spec)
    0 η (fun _ _ => by simp only [Nat.mul_zero, Nat.zero_add]) i 1

/-- Both original seeds admit a positive compensated first epoch
followed by a convergent positive tail that keeps that epoch intact. -/
theorem division_adamW_compensatedEpoch_converges (seed : UInt32)
    {amplitude : ℝ} (ha : 0 < amplitude) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ j < 10, rate j = amplitude * divisionEpochRateShare j) ∧
      (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) := by
  let trial (t : ℕ) := amplitude * divisionEpochRateShare t
  obtain ⟨s, hs⟩ := divisionAdamWContinuation_total trial 10 seed
  have hp (t : ℕ) (ht : t < 10) : 0 < trial t :=
    mul_pos ha (divisionEpochRateShare_pos ht)
  obtain ⟨rate, state, w, hprefix, hrun, _, _, hpos, hzero, hw, _⟩ :=
    division_adamW_limit_mem_of_reached_open (S := Set.univ) isOpen_univ hs hp (Set.mem_univ _)
  exact ⟨rate, state, w, hprefix, hpos, hzero, hrun, hw⟩

example := division_adamW_compensatedEpoch_converges 11 (amplitude := 1 / 100) (by norm_num)

end Transformer.Rotate90.CapriMicro
