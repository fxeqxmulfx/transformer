module

public import Transformer.Rotate90.CapriMicro.DivisionCyclePhaseHull
public import Mathlib.Topology.Order.Compact

/-!
# Compact descent along the native sampler phases

Source: `review/flat_spectrum.md`, *Descent of the worst violation*.
The closure of the finite frozen-phase paths is stable under further
paths in the regular region. On a compact sublevel, strict descent
outside the target then forces a point of the reachable closure into
the target. Openness and the native realization give one finite
positive-rate prefix and a convergent positive-rate tail.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Set
open scoped Topology

/-- A further finite frozen-phase path from a limit of reachable
weights stays in the reachable closure, provided its steps start in
the open region of continuous gradients. -/
theorem DivisionFrozenPhasePath.mem_closure_of_mem_closure
    {R : Set (Weights 8 16 4)} (hR : IsOpen R) {p : ℕ} {batch : ℕ → List (Fin 9312)}
    (hgrad : ∀ w ∈ R, ∀ b : List (Fin 9312), ContinuousAt
      (fun v => divisionBatchGradient CapriMini.epsilon v b) w)
    {start w target : Weights 8 16 4} (hpath : DivisionFrozenPhasePath R p batch w target)
    (hw : w ∈ closure {v | DivisionFrozenPhasePath R p batch start v}) :
    target ∈ closure {v | DivisionFrozenPhasePath R p batch start v} := by
  induction hpath with
  | refl => exact hw
  | @step v _ hv phase jump hjump ih =>
    let next := fun x => divisionFrozenPhaseStep x p batch phase jump
    have hc : ContinuousAt next v :=
      continuousAt_divisionFrozenPhaseStep v p batch phase jump (fun t => hgrad v hv (batch t))
    apply mem_closure_iff_nhds.mpr
    intro T hT
    have hnear : next ⁻¹' T ∩ R ∈ 𝓝 v :=
      inter_mem (hc.preimage_mem_nhds hT) (hR.mem_nhds hv)
    obtain ⟨x, hx, hxPath⟩ := mem_closure_iff_nhds.mp ih _ hnear
    refine ⟨next x, hx.1, ?_⟩
    change DivisionFrozenPhasePath R p batch start (next x)
    exact .step hxPath hx.2 phase hjump

/-- A compact reference region suffices if each descending phase
path can end in it. The reachable closure itself may be unbounded. -/
theorem divisionFrozenPhasePath_exists_of_compact_descent_within
    {R : Set (Weights 8 16 4)} (hR : IsOpen R) {p : ℕ} {batch : ℕ → List (Fin 9312)}
    (hgrad : ∀ w ∈ R, ∀ b : List (Fin 9312), ContinuousAt
      (fun v => divisionBatchGradient CapriMini.epsilon v b) w)
    (start : Weights 8 16 4) (defect : Weights 8 16 4 → ℝ) (hdefect : Continuous defect)
    {domain : Set (Weights 8 16 4)} (hstart : start ∈ domain)
    (hcompact : IsCompact (domain ∩ {w | defect w ≤ defect start}))
    (hdescent : ∀ w ∈ closure {v | DivisionFrozenPhasePath R p batch start v},
      w ∈ domain → 0 ≤ defect w → defect w ≤ defect start →
      ∃ v, DivisionFrozenPhasePath R p batch w v ∧ v ∈ domain ∧ defect v < defect w) :
    ∃ v, DivisionFrozenPhasePath R p batch start v ∧ defect v < 0 := by
  let paths := {v | DivisionFrozenPhasePath R p batch start v}
  let K := (domain ∩ {w | defect w ≤ defect start}) ∩ closure paths
  have hstart : start ∈ K := by
    refine ⟨⟨hstart, ?_⟩, subset_closure (DivisionFrozenPhasePath.refl start)⟩
    change defect start ≤ defect start
    exact le_rfl
  have hK : IsCompact K := hcompact.inter_right isClosed_closure
  obtain ⟨w, hw, hmin⟩ := hK.exists_isMinOn ⟨start, hstart⟩ hdefect.continuousOn
  have hneg : defect w < 0 := by
    by_contra! hn
    obtain ⟨v, hv, hdom, hlt⟩ := hdescent w hw.2 hw.1.1 hn hw.1.2
    have hvK : v ∈ K := ⟨⟨hdom, hlt.le.trans hw.1.2⟩, hv.mem_closure_of_mem_closure hR hgrad hw.2⟩
    exact not_lt_of_ge (hmin hvK) hlt
  have hnear : {v | defect v < 0} ∈ 𝓝 w :=
    hdefect.continuousAt.preimage_mem_nhds (Iio_mem_nhds hneg)
  obtain ⟨v, hv, hpath⟩ := mem_closure_iff_nhds.mp hw.2 _ hnear
  exact ⟨v, hpath, hv⟩

/-- If the points with nonnegative defect in the reachable closure
and compact starting sublevel have strictly descending phase paths,
a finite phase path from the start attains negative defect. -/
theorem divisionFrozenPhasePath_exists_of_compact_descent
    {R : Set (Weights 8 16 4)} (hR : IsOpen R) {p : ℕ} {batch : ℕ → List (Fin 9312)}
    (hgrad : ∀ w ∈ R, ∀ b : List (Fin 9312), ContinuousAt
      (fun v => divisionBatchGradient CapriMini.epsilon v b) w)
    (start : Weights 8 16 4) (defect : Weights 8 16 4 → ℝ) (hdefect : Continuous defect)
    (hcompact : IsCompact {w | defect w ≤ defect start})
    (hdescent : ∀ w ∈ closure {v | DivisionFrozenPhasePath R p batch start v},
      0 ≤ defect w → defect w ≤ defect start →
      ∃ v, DivisionFrozenPhasePath R p batch w v ∧ defect v < defect w) :
    ∃ v, DivisionFrozenPhasePath R p batch start v ∧ defect v < 0 := by
  refine divisionFrozenPhasePath_exists_of_compact_descent_within hR hgrad start defect hdefect
    (mem_univ start) (by simpa only [univ_inter] using hcompact) ?_
  intro w hw _ hbad hlevel
  obtain ⟨v, hv, hlt⟩ := hdescent w hw hbad hlevel
  exact ⟨v, hv, mem_univ v, hlt⟩

/-- Compact defect descent from a reached seed state gives one positive
native continuation into the negative-defect region. -/
theorem divisionContinuation_limit_mem_of_compact_descent {seed : UInt32}
    {oldRate : ℕ → ℝ} {old : ℕ → DivisionAdamWState}
    (hold : ∀ t, divisionAdamWContinuation oldRate t seed = some (old t))
    {anchor : ℕ} (hpositive : ∀ t < anchor, 0 < oldRate t)
    {p : ℕ} (hp : 0 < p) {batch : ℕ → List (Fin 9312)}
    (hperiod : Function.Periodic batch p)
    (hbatch : (fun t => (divisionContinuationSample (old t) t).2) =ᶠ[atTop] batch)
    {R : Set (Weights 8 16 4)} (hR : IsOpen R)
    (hgrad : ∀ w ∈ R, ∀ b : List (Fin 9312), ContinuousAt
      (fun v => divisionBatchGradient CapriMini.epsilon v b) w)
    (defect : Weights 8 16 4 → ℝ) (hdefect : Continuous defect)
    (hcompact : IsCompact {w | defect w ≤ defect (old anchor).weights})
    (hdescent : ∀ w ∈ closure {v | DivisionFrozenPhasePath R p batch (old anchor).weights v},
      0 ≤ defect w → defect w ≤ defect (old anchor).weights →
      ∃ v, DivisionFrozenPhasePath R p batch w v ∧ defect v < defect w) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4),
      (∀ t < anchor, rate t = oldRate t) ∧ (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      (∀ t, (state t).table = (old anchor).table) ∧ defect w < 0 := by
  obtain ⟨v, hv, hneg⟩ :=
    divisionFrozenPhasePath_exists_of_compact_descent hR hgrad _ defect hdefect hcompact hdescent
  exact divisionContinuation_limit_mem_of_frozen_phase_path hold hpositive hp hperiod hbatch
    hR hgrad hv (isOpen_lt hdefect continuous_const) hneg

end Transformer.Rotate90.CapriMicro
