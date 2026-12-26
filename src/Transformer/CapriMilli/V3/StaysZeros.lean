module

public import Transformer.CapriMilli.V3.StaysLetters
public import Transformer.Grokking.Protocol.AdamConvergence.RegionNetwork

/-!
# With SiLU and the constants of the seeds, training keeps right answers for `a = 0`

Source: `experiments/capri_milli_mixed/src/model.rs` and `engine.rs`, the network and the AdamW of
the ten seeds of `experiments/capri_milli_convergence/task.md`;
`experiments/capri_milli_v2/capri_milli_v2.cu`, `initial`, for the law of the start. The arithmetic
is real, every update sees all seen triples, and those are here the `9312` with `a = 0`.

This is a case in which the condition of `activationRun_keeps_right` holds for SiLU at the recorded
`ε` and decay, for more than one triple and with no random number `0`, so with every matrix in use
(`exists_starts_zeros_right`). It is a case and not the task: the answer is `c` there, and the
starts already give it. The weights of `ExistsSilu` answer all `903264` triples
with SiLU, but no bound of their size is known, so they are no start for the decay `0.01`.
-/

@[expose] public section

namespace Transformer.CapriMilli.V3

open Filter Topology MeasureTheory
open Grokking.Protocol.AdamConvergence
open Landscape.Neural (analyticAt_silu silu)

/-- **Training with SiLU keeps the right answers for `a = 0`, with positive probability.** The
start's random numbers are all different from `0`, so all matrices are in use. For every small peak
rate, any number of updates and every such start: after every update an offset or a gain has passed
`bound`, or all `9312` triples with `a = 0`, which are the seen ones here, are right. -/
theorem exists_starts_zeros_right {variance : Coordinate trainedShape → NNReal}
    (variance_pos : ∀ coordinate, decays coordinate → 0 < variance coordinate) (bound : ℝ) :
    ∃ starts : Set (Weights trainedShape), IsOpen starts ∧
      0 < initialLaw decays variance (undecayedStart trainedShape) starts ∧
      (∀ start ∈ starts, ∀ coordinate, decays coordinate → start coordinate ≠ 0) ∧
      ∃ rateBound > 0, ∀ rate, 0 ≤ rate → rate ≤ rateBound → ∀ updates, ∀ start ∈ starts,
        let run := seedRun zeroTriples rate updates start
        ∀ later, (∃ past ≤ later, ∃ coordinate, ¬ decays coordinate ∧
            bound < |(run past).params coordinate|) ∨
          ∀ question ∈ zeroTriples,
            LargestLogitWith (shape := trainedShape) silu (run later).params question := by
  have threshold : (2 / 10 ^ 5 : ℝ) < Real.log 2 / zeroTriples.card := by
    rw [card_zeroTriples, lt_div_iff₀ (by norm_num)]
    have := Real.one_sub_inv_le_log_of_pos (two_pos (α := ℝ))
    norm_num at this ⊢
    linarith
  have bounded (coordinate : Coordinate trainedShape) : |letterTable coordinate| ≤ 1 := by
    cases coordinate <;> simp only [letterTable] <;> (try split_ifs) <;> norm_num
  have low : energy (meanLossWith (shape := trainedShape) silu zeroTriples) decays (1 / 10 ^ 8)
      (1 / 100) (WithLp.toLp 2 letterTable) < Real.log 2 / zeroTriples.card := by
    refine lt_of_le_of_lt (add_le_add meanLossWith_letterTable_le (mul_le_mul_of_nonneg_left
      seedPenalty_letterTable_le (by norm_num))) (lt_trans (by norm_num) threshold)
  let good (start : Weights trainedShape) : Prop :=
    energy (meanLossWith (shape := trainedShape) silu zeroTriples) decays (1 / 10 ^ 8)
      (1 / 100) (WithLp.toLp 2 start) < Real.log 2 / zeroTriples.card ∧
        ∀ coordinate, |start coordinate| ≤ 2
  have near : ∀ᶠ start in 𝓝 letterTable, good start := by
    refine (Tendsto.eventually_lt_const low ((continuousAt_energy
      (analyticAt_meanLossWith (shape := trainedShape) analyticAt_silu _ _).continuousAt _
        (by norm_num) fun coordinate _ => ?_).comp
          (PiLp.continuous_toLp 2 _).continuousAt)).and
          (eventually_all.2 fun coordinate => ?_)
    · change 1 / 100 * |letterTable coordinate| < 1
      linarith [bounded coordinate]
    · have continuous : Continuous fun start : Weights trainedShape => |start coordinate| :=
        (continuous_apply coordinate).abs
      exact (continuous.continuousAt.eventually_lt_const
        ((bounded coordinate).trans_lt one_lt_two)).mono fun _ => le_of_lt
  let moved (shift : ℝ) : Weights trainedShape := fun coordinate =>
    if decays coordinate ∧ letterTable coordinate = 0 then shift else letterTable coordinate
  have moved_tendsto : Tendsto moved (𝓝[≠] 0) (𝓝 letterTable) := by
    refine (tendsto_pi_nhds.2 fun coordinate => ?_).mono_left nhdsWithin_le_nhds
    by_cases empty : decays coordinate ∧ letterTable coordinate = 0
    · simp only [moved, ite_eq_left empty, empty.2]
      exact tendsto_id
    · simp only [moved, ite_eq_right empty]
      exact tendsto_const_nhds
  obtain ⟨shift, around, shift_ne⟩ := ((moved_tendsto.eventually near.eventually_nhds).and
    self_mem_nhdsWithin).exists
  have full : ∀ᶠ start in 𝓝 (moved shift), ∀ coordinate, decays coordinate →
      start coordinate ≠ 0 := by
    refine eventually_all.2 fun coordinate => eventually_all.2 fun decayed =>
      (continuous_apply coordinate).continuousAt.eventually_ne ?_
    by_cases empty : letterTable coordinate = 0
    · simpa [moved, decayed, empty] using shift_ne
    · simp [moved, empty]
  obtain ⟨rateBound, rateBound_pos, keeps⟩ := activationRun_keeps_right (shape := trainedShape)
    analyticAt_silu zeroTriples (beta1 := 9 / 10) (beta2 := 49 / 50) (eps := 1 / 10 ^ 8)
    (decay := 1 / 100) (startRadius := 2) (weight := 1) (by norm_num) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) bound one_pos
  refine ⟨interior _, isOpen_interior, initialLaw_pos_of_mem_nhds decays variance_pos
    (witness := moved shift) (fun coordinate free => ?_) (interior_mem_nhds.2 (around.and full)),
      fun start member => (interior_subset member).2, rateBound, rateBound_pos, ?_⟩
  · cases coordinate <;> first | exact absurd rfl free | rfl
  · intro rate rate_nonneg rate_le updates start member run later
    obtain ⟨⟨small, size⟩, -⟩ := interior_subset member
    have rates_mem (update : ℕ) := scheduleRate_mem rate_nonneg (programWarmup updates)
      (programCooldown updates) updates update
    refine keeps _ (fun update => ⟨(rates_mem update).1, (rates_mem update).2.trans rate_le⟩) _
      (isMinibatchPath_scheduledAdamRun _ _ _ _ _ _ _) (fun coordinate _ => size coordinate) 0 ?_
        later (Nat.zero_le _)
    refine (add_eq_left.2 ?_).trans_lt small
    rw [Finset.range_zero, Finset.sum_empty, zero_pow two_ne_zero, mul_zero]

/-! The witness, with the variances `1`. -/

example := exists_starts_zeros_right (variance := 1) (fun _ _ => one_pos) 128

end Transformer.CapriMilli.V3
