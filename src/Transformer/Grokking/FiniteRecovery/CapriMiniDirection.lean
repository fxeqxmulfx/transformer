module

public import Transformer.Grokking.FiniteRecovery.CapriMiniConvergence
public import Transformer.Grokking.AdamW.SquareDirection

/-!
# A direction enclosure for the real capri-mini trajectory

The real capri-mini recurrence uses the AdamW buffers and completed
clock in `experiments/rotate90_analytic/src/stacks/program.rs`.
Extract the actual gradient stream of the total seeded sampler, then
apply the initialized moment estimate to that stream. The enclosure
can bound an interval calculation of the direction when the two
moment intervals separately give a wide quotient.
-/

@[expose] public section

namespace Transformer.Grokking.FiniteRecovery.CapriMini

open Transformer.Rotate90
open Transformer.Rotate90.CapriMini
open Transformer.Grokking.AdamW

/-- At each completed update the formal seeded optimizer supplies a state. -/
noncomputable def stateAt (cfg : RunConfig) (t : ℕ) : RunState cfg :=
  Classical.choose (run_total cfg t)

theorem run_eq_stateAt (cfg : RunConfig) (t : ℕ) : run cfg t = some (stateAt cfg t) :=
  Classical.choose_spec (run_total cfg t)

/-- The actual gradient coordinate at the next update, with the source
minibatch and the current total real state. -/
noncomputable def gradientAt (cfg : RunConfig) (i : Paired.Coordinate cfg.pairs cfg.depth)
    (t : ℕ) : ℝ :=
  let s := stateAt cfg t
  let rows := ((nextBatch t s).map Prod.snd).getD []
  Paired.batchGradient rows s.weights i

theorem step_eq_stateAt (cfg : RunConfig) (t : ℕ) :
    step t (stateAt cfg t) = some (stateAt cfg (t + 1)) := by
  have h := run_eq_stateAt cfg (t + 1)
  change (run cfg t).bind (step t) = _ at h
  rw [run_eq_stateAt cfg t] at h
  exact h

/-- Both moments of the real stack are the initialized scalar histories
of its own minibatch gradients. The clock is the completed-step count. -/
theorem stateAt_moments (cfg : RunConfig) (i : Paired.Coordinate cfg.pairs cfg.depth)
    (t : ℕ) :
    let s := (stateAt cfg t).optimizer i
    s.moment = firstMomentAt cfg.adamw.beta1 (gradientAt cfg i) t ∧
      s.variance = secondMomentAt cfg.adamw.beta2 (gradientAt cfg i) t ∧
      s.clock = t := by
  induction t with
  | zero =>
    have h := run_eq_stateAt cfg 0
    change initial cfg = _ at h
    cases htable : Reference.splitOrder cfg.splitSeed with
    | none => simp [initial, htable] at h
    | some table =>
      cases hsampler : Reference.firstShuffle cfg.trainingSize.rows
          (cfg.trainingSeed.toNat ^^^ 0x6261746368657303) with
      | none => simp [initial, htable, hsampler] at h
      | some sampler =>
        simp [initial, htable, hsampler] at h
        rw [← h]
        simp [seededScalarState, firstMomentAt, secondMomentAt, momentAt]
  | succ t ih =>
    dsimp only at ih
    have h := step_eq_stateAt cfg t
    cases hb : nextBatch t (stateAt cfg t) with
    | none => simp [step, hb] at h
    | some pair =>
      obtain ⟨sampler, batch⟩ := pair
      simp [step, hb, stepFromBatch] at h
      change ((stateAt cfg (t + 1)).optimizer i).moment = _ ∧
        ((stateAt cfg (t + 1)).optimizer i).variance = _ ∧
        ((stateAt cfg (t + 1)).optimizer i).clock = _
      rw [← h]
      simp [scalarNativeStep, gradientAt, hb, firstMomentAt, secondMomentAt, momentAt,
        ih.1, ih.2.1, ih.2.2]

/-- For the actual seed-11 run, each adaptive scalar direction is
bounded by 7/6 independently of the minibatch sequence. This follows
from the jointly generated first and second histories with betas
0.9 and 0.95 and keeps both bias corrections. -/
theorem seed11_direction_ceiling (i : Paired.Coordinate 6 8) (t : ℕ) :
    let s := (stateAt seed11Wsd t).optimizer i
    |nextBufferDirection (9 / 10) (95 / 100) (1 / 100000000)
      s.moment s.variance (gradientAt seed11Wsd i t) s.clock| ≤ 7 / 6 := by
  let grad := gradientAt seed11Wsd i
  have hm := stateAt_moments seed11Wsd i t
  change ((stateAt seed11Wsd t).optimizer i).moment = firstMomentAt (9 / 10) grad t ∧
    ((stateAt seed11Wsd t).optimizer i).variance = secondMomentAt (95 / 100) grad t ∧
    ((stateAt seed11Wsd t).optimizer i).clock = t at hm
  dsimp only
  rw [hm.1, hm.2.1, hm.2.2, ← history_direction_succ]
  have h := native_initialized_direction_ceiling (9 / 10) (95 / 100) (1 / 100000000)
    grad (t + 1) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by omega)
  refine h.trans ?_
  apply (Real.sqrt_le_iff).2
  constructor <;> norm_num [nativeMomentSquareScale]

end Transformer.Grokking.FiniteRecovery.CapriMini
