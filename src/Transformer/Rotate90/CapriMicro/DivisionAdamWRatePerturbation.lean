module

public import Transformer.Rotate90.CapriMicro.DivisionAdamWReachability
public import Transformer.Rotate90.CapriMicro.DivisionAdamWFanIn

/-!
# Approximating nonnegative continuation rates by positive rates

Source: `review/flat_spectrum.md`, *Minibatch AdamW on the same split*.
The batch sequence and bias clock do not depend on the extra rates. Local
continuity of the native minibatch gradients on a finite reference path
therefore suffices to approximate its endpoint with positive rates.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Set Grokking.AdamW
open scoped Topology

/-- Evaluate the original update using the sampler output and the mean gradient
with its original RMS epsilon. -/
theorem divisionAdamWStep_eq_some_of_batch (rate : ℝ) (completed : ℕ)
    (s : DivisionAdamWState) (sampler : Reference.Shuffle CapriMini.fullTraining.rows)
    (batch : List (Fin 9312))
    (hb : CapriMini.scheduledBatch CapriMini.fullTraining completed s.table s.sampler =
      some (sampler, batch)) :
    divisionAdamWStepWithRate rate completed s =
      (let optimizer i := scalarNativeStep (9 / 10) (98 / 100) (1 / 100000000) (1 / 100)
          rate (s.optimizer i) (divisionBatchGradient CapriMini.epsilon s.weights batch i)
       some { s with sampler, optimizer }) := by
  simp only [divisionAdamWStepWithRate, hb, divisionBatchGradient,
    CapriNorm.WithEpsilon.rowGradient_default]
  rfl

/-- The exact seeded continuation supplies states for any chosen rates. -/
theorem divisionAdamWContinuation_total (rate : ℕ → ℝ) (t : ℕ) (seed : UInt32 := 17) :
    ∃ s, divisionAdamWContinuation rate t seed = some s := by
  rw [← scheduledRun_tail rate t seed]
  exact scheduledRun_total _ _ seed

/-- A continuation uses the original step at the retained completed clock. -/
theorem divisionAdamWContinuation_step {seed : UInt32} {rate : ℕ → ℝ}
    {state : ℕ → DivisionAdamWState}
    (hs : ∀ t, divisionAdamWContinuation rate t seed = some (state t)) (t : ℕ) :
    divisionAdamWStepWithRate (rate t) (2000 + t) (state t) = some (state (t + 1)) := by
  simpa only [divisionAdamWContinuation, hs t, Option.bind_some] using hs (t + 1)

/-- The retained-buffer direction admits limits at a fixed clock,
including when the one-sided buffer limits differ from their base values. -/
theorem tendsto_divisionBufferDirection {m v g : ℝ → ℝ} {μ ν γ : ℝ} {F : Filter ℝ}
    (hm : Tendsto m F (𝓝 μ)) (hv : Tendsto v F (𝓝 ν)) (hg : Tendsto g F (𝓝 γ))
    (clock : ℕ) :
    Tendsto (fun x => nextBufferDirection (9 / 10) (98 / 100) (1 / 100000000)
      (m x) (v x) (g x) clock) F
      (𝓝 (nextBufferDirection (9 / 10) (98 / 100) (1 / 100000000) μ ν γ clock)) := by
  let β₁ : ℝ := 9 / 10
  let β₂ : ℝ := 98 / 100
  have hm' := (hm.const_mul β₁).add (hg.const_mul (1 - β₁))
  have hv' := (hv.const_mul β₂).add ((hg.pow 2).const_mul (1 - β₂))
  unfold nextBufferDirection
  refine (hm'.div_const _).div ((hv'.div_const _).sqrt.add tendsto_const_nhds) ?_
  exact (add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) (by norm_num)).ne'

theorem continuousWithinAt_divisionBufferDirection {m v g : ℝ → ℝ} {s : Set ℝ}
    (hm : ContinuousWithinAt m s 0) (hv : ContinuousWithinAt v s 0)
    (hg : ContinuousWithinAt g s 0) (clock : ℕ) :
    ContinuousWithinAt (fun x => nextBufferDirection (9 / 10) (98 / 100) (1 / 100000000)
      (m x) (v x) (g x) clock) s 0 :=
  tendsto_divisionBufferDirection hm.tendsto hv.tendsto hg.tendsto clock

theorem continuousAt_divisionBufferDirection {m v g : ℝ → ℝ}
    (hm : ContinuousAt m 0) (hv : ContinuousAt v 0) (hg : ContinuousAt g 0) (clock : ℕ) :
    ContinuousAt (fun x => nextBufferDirection (9 / 10) (98 / 100) (1 / 100000000)
      (m x) (v x) (g x) clock) 0 :=
  (continuousWithinAt_univ _ _).1 (continuousWithinAt_divisionBufferDirection
    hm.continuousWithinAt hv.continuousWithinAt hg.continuousWithinAt clock)

/-- The retained split, sampler and optimizer clock are independent of
the supplied continuation rates. -/
theorem divisionAdamWContinuation_data_eq {seed : UInt32} {rates : ℝ → ℕ → ℝ}
    {path : ℝ → ℕ → DivisionAdamWState}
    (hpath : ∀ x t, divisionAdamWContinuation (rates x) t seed = some (path x t))
    (x : ℝ) (n : ℕ) :
    (path x n).table = (path 0 n).table ∧ (path x n).sampler = (path 0 n).sampler ∧
      ∀ i, ((path x n).optimizer i).clock = ((path 0 n).optimizer i).clock := by
  induction n with
  | zero =>
    have h : path x 0 = path 0 0 := Option.some.inj ((hpath x 0).symm.trans (hpath 0 0))
    rw [h]
    exact ⟨rfl, rfl, fun _ => rfl⟩
  | succ n ih =>
    obtain ⟨⟨sampler, batch⟩, hb⟩ := CapriMini.scheduledBatch_total CapriMini.fullTraining
      (2000 + n) (path 0 n).table (path 0 n).sampler
    have hbx : CapriMini.scheduledBatch CapriMini.fullTraining (2000 + n)
        (path x n).table (path x n).sampler = some (sampler, batch) := by
      rw [ih.1, ih.2.1]
      exact hb
    have h₀ := Option.some.inj ((divisionAdamWContinuation_step (hpath 0) n).symm.trans
      (divisionAdamWStep_eq_some_of_batch _ _ _ _ _ hb))
    have hx := Option.some.inj ((divisionAdamWContinuation_step (hpath x) n).symm.trans
      (divisionAdamWStep_eq_some_of_batch _ _ _ _ _ hbx))
    rw [h₀, hx]
    exact ⟨ih.1, rfl, fun i => congrArg (· + 1) (ih.2.2 i)⟩

/-- In the native AdamW continuation from *Minibatch AdamW on the same split*
in `review/flat_spectrum.md`, perturbations after a fixed checkpoint require
gradient continuity only at the later reference states. -/
theorem divisionAdamW_continuation_continuousAt_after {seed : UInt32} {rates : ℝ → ℕ → ℝ}
    {state : ℝ → ℕ → DivisionAdamWState}
    (hstate : ∀ x t, divisionAdamWContinuation (rates x) t seed = some (state x t))
    (anchor : ℕ) (hfixed : ∀ x t, t < anchor → rates x t = rates 0 t)
    (n : ℕ) (hrate : ∀ t < n, ContinuousAt (fun x => rates x t) 0)
    (hgrad : ∀ t < n, anchor < t → ∀ sampler batch,
      CapriMini.scheduledBatch CapriMini.fullTraining (2000 + t) (state 0 t).table (state 0 t).sampler =
        some (sampler, batch) →
      ContinuousAt (fun w => divisionBatchGradient CapriMini.epsilon w batch) (state 0 t).weights) :
    (∀ x, (state x n).table = (state 0 n).table ∧ (state x n).sampler = (state 0 n).sampler ∧
      ∀ i, ((state x n).optimizer i).clock = ((state 0 n).optimizer i).clock) ∧
    ContinuousAt (fun x => (state x n).weights) 0 ∧
    (∀ i, ContinuousAt (fun x => ((state x n).optimizer i).moment) 0) ∧
    (∀ i, ContinuousAt (fun x => ((state x n).optimizer i).variance) 0) := by
  refine ⟨fun x => divisionAdamWContinuation_data_eq hstate x n, ?_⟩
  suffices ∀ t ≤ n, ContinuousAt (fun x => (state x t).weights) 0 ∧
      (∀ i, ContinuousAt (fun x => ((state x t).optimizer i).moment) 0) ∧
      (∀ i, ContinuousAt (fun x => ((state x t).optimizer i).variance) 0) from this n le_rfl
  intro t ht
  induction t with
  | zero =>
    have hzero (x : ℝ) : state x 0 = state 0 0 :=
      Option.some.inj ((hstate x 0).symm.trans (hstate 0 0))
    refine ⟨?_, fun i => ?_, fun i => ?_⟩ <;> simp only [hzero, continuousAt_const]
  | succ t ih =>
    obtain ⟨hw, hm, hv⟩ := ih (Nat.le_of_succ_le ht)
    have hdata (x : ℝ) := divisionAdamWContinuation_data_eq hstate x t
    have hlt : t < n := ht
    obtain ⟨⟨sampler, batch⟩, hb⟩ := CapriMini.scheduledBatch_total CapriMini.fullTraining
      (2000 + t) (state 0 t).table (state 0 t).sampler
    let grad (x : ℝ) := divisionBatchGradient CapriMini.epsilon (state x t).weights batch
    let optimizer (x : ℝ) i := scalarNativeStep (9 / 10) (98 / 100) (1 / 100000000) (1 / 100)
      (rates x t) ((state x t).optimizer i) (grad x i)
    have hnext (x : ℝ) : state x (t + 1) = {state x t with sampler, optimizer := optimizer x} := by
      have hb' : CapriMini.scheduledBatch CapriMini.fullTraining (2000 + t)
          (state x t).table (state x t).sampler = some (sampler, batch) := by
        rw [(hdata x).1, (hdata x).2.1]
        exact hb
      exact Option.some.inj (((divisionAdamWContinuation_step (hstate x) t).symm).trans
        (divisionAdamWStep_eq_some_of_batch _ _ _ _ _ hb'))
    have hgradPath : ContinuousAt grad 0 := by
      by_cases hanchor : t ≤ anchor
      · have hsame (x : ℝ) : state x t = state 0 t :=
          Option.some.inj ((hstate x t).symm.trans
            ((divisionAdamWContinuation_eq_of_rates t
              (fun k hk => hfixed x k (hk.trans_le hanchor)) seed).trans (hstate 0 t)))
        simpa only [grad, hsame] using (continuousAt_const (x := (0 : ℝ))
          (y := divisionBatchGradient CapriMini.epsilon (state 0 t).weights batch))
      · exact (hgrad t hlt (Nat.lt_of_not_ge hanchor) sampler batch hb).comp
          (f := fun x : ℝ => (state x t).weights) hw
    have hg (i : Coordinate 8 16 4) : ContinuousAt (fun x => grad x i) 0 :=
      continuousAt_pi.mp hgradPath i
    simp only [hnext, optimizer]
    refine ⟨continuousAt_pi.mpr fun i => ?_, fun i => ?_, fun i => ?_⟩
    · have hq := hrate t hlt
      have hp := continuousAt_pi.mp hw i
      have hd := continuousAt_divisionBufferDirection (hm i) (hv i) (hg i) ((state 0 t).optimizer i).clock
      simp only [DivisionAdamWState.weights, scalarNativeStep, fun x => (hdata x).2.2 i]
      exact (((continuousAt_const (y := (1 : ℝ))).sub (hq.mul_const (1 / 100))).mul hp).sub (hq.mul hd)
    · exact ((hm i).const_mul (9 / 10)).add ((hg i).const_mul (1 - 9 / 10))
    · exact ((hv i).const_mul (98 / 100)).add (((hg i).pow 2).const_mul (1 - 98 / 100))

/-- Continuous dependence in *Minibatch AdamW on the same split* of
`review/flat_spectrum.md`, starting at the fixed state reached at update 2,000. -/
theorem divisionAdamW_continuation_continuousAt {seed : UInt32} {rates : ℝ → ℕ → ℝ}
    {state : ℝ → ℕ → DivisionAdamWState}
    (hstate : ∀ x t, divisionAdamWContinuation (rates x) t seed = some (state x t))
    (n : ℕ) (hrate : ∀ t < n, ContinuousAt (fun x => rates x t) 0)
    (hgrad : ∀ t < n, 0 < t → ∀ sampler batch,
      CapriMini.scheduledBatch CapriMini.fullTraining (2000 + t) (state 0 t).table (state 0 t).sampler =
        some (sampler, batch) →
      ContinuousAt (fun w => divisionBatchGradient CapriMini.epsilon w batch) (state 0 t).weights) :
    (∀ x, (state x n).table = (state 0 n).table ∧ (state x n).sampler = (state 0 n).sampler ∧
      ∀ i, ((state x n).optimizer i).clock = ((state 0 n).optimizer i).clock) ∧
    ContinuousAt (fun x => (state x n).weights) 0 ∧
    (∀ i, ContinuousAt (fun x => ((state x n).optimizer i).moment) 0) ∧
    (∀ i, ContinuousAt (fun x => ((state x n).optimizer i).variance) 0) :=
  divisionAdamW_continuation_continuousAt_after hstate 0 (fun _ _ ht => (Nat.not_lt_zero _ ht).elim)
    n hrate hgrad

/-- The fixed-prefix continuity statement applies to rate families that
first vary at the last step of a finite run. -/
example (seed : UInt32) (anchor : ℕ) (old : ℕ → ℝ) :
    ∃ state : ℝ → ℕ → DivisionAdamWState,
      (∀ x t, divisionAdamWContinuation (fun k => if k < anchor then old k else x) t seed =
        some (state x t)) ∧ ContinuousAt (fun x => (state x (anchor + 1)).weights) 0 := by
  choose state hstate using fun x t =>
    divisionAdamWContinuation_total (fun k => if k < anchor then old k else x) t seed
  refine ⟨state, hstate, (divisionAdamW_continuation_continuousAt_after hstate anchor
    (fun x k hk => by simp only [ite_eq_left hk]) (anchor + 1) (fun k _ => ?_)
    (fun t ht ha => (by omega : False).elim)).2.1⟩
  by_cases hk : k < anchor
  · simp only [ite_eq_left hk, continuousAt_const]
  · simp only [ite_eq_right hk]
    exact continuousAt_id

/-- A finite nonnegative-rate prefix whose weights land inside an open
region can be replaced by a positive-rate prefix landing in the same region.
The required gradient continuity is local to the scheduled reference batches. -/
theorem divisionAdamW_positive_prefix_of_nonneg {S : Set (Weights 8 16 4)} (hS : IsOpen S)
    (rates : ℕ → ℝ) (n : ℕ) (state : ℕ → DivisionAdamWState)
    (hstate : ∀ t, divisionAdamWContinuation rates t = some (state t))
    (hrate : ∀ t < n, 0 ≤ rates t) (hmem : (state n).weights ∈ S)
    (hgrad : ∀ t < n, ∀ sampler batch,
      CapriMini.scheduledBatch CapriMini.fullTraining (2000 + t) (state t).table (state t).sampler =
        some (sampler, batch) →
      ContinuousAt (fun w => divisionBatchGradient CapriMini.epsilon w batch) (state t).weights) :
    ∃ δ > 0, ∃ next : DivisionAdamWState,
      (∀ t < n, 0 < rates t + δ) ∧
      divisionAdamWContinuation (fun t => rates t + δ) n = some next ∧ next.weights ∈ S := by
  let perturbed (δ : ℝ) (t : ℕ) := rates t + δ
  choose path hpath using fun x t => divisionAdamWContinuation_total (perturbed x) t
  have hzero (t : ℕ) : path 0 t = state t := by
    apply Option.some.inj
    rw [← hpath 0 t, show perturbed 0 = rates from funext fun k => add_zero (rates k), hstate t]
  have hcont := (divisionAdamW_continuation_continuousAt hpath n
    (fun t _ => continuousAt_const.add continuousAt_id)
    (fun t ht _ => by rw [hzero]; exact hgrad t ht)).2.1
  have he : ∀ᶠ x in 𝓝 (0 : ℝ), (path x n).weights ∈ S :=
    hcont.eventually_mem (hS.mem_nhds (by rw [hzero]; exact hmem))
  obtain ⟨radius, hpos, hneighborhood⟩ := Metric.eventually_nhds_iff.mp he
  refine ⟨radius / 2, by positivity, path (radius / 2) n, fun t ht => by linarith [hrate t ht],
    hpath (radius / 2) n, hneighborhood ?_⟩
  rw [Real.dist_eq, sub_zero, abs_of_pos (by positivity)]
  linarith

example (n : ℕ) :
    ∃ state : ℕ → DivisionAdamWState,
      (∀ t, divisionAdamWContinuation (fun _ => 0) t = some (state t)) ∧
      divisionAdamWStepWithRate 0 (2000 + n) (state n) = some (state (n + 1)) := by
  choose state hstate using divisionAdamWContinuation_total (fun _ => 0)
  exact ⟨state, hstate, divisionAdamWContinuation_step hstate n⟩

example : ∃ δ > 0, ∃ next, divisionAdamWContinuation (fun _ => δ) 0 = some next := by
  choose state hstate using divisionAdamWContinuation_total (fun _ => 0)
  obtain ⟨δ, hδ, next, _, hnext, _⟩ := divisionAdamW_positive_prefix_of_nonneg isOpen_univ
    (fun _ => 0) 0 state hstate (fun _ h => (Nat.not_lt_zero _ h).elim) (mem_univ _)
    (fun _ h => (Nat.not_lt_zero _ h).elim)
  exact ⟨δ, hδ, next, by simpa only [zero_add] using hnext⟩

end Transformer.Rotate90.CapriMicro
