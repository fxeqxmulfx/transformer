module

public import Transformer.Rotate90.CapriMicro.BlockAdjoint
public import Transformer.Rotate90.CapriMicro.Continuity

/-!
# Local continuity of the mask-675 block pullback

Source: the reverse pass of mask 675 in `CapriMicro.BlockAdjoint` and
step 12 of “Normalization order and residual scaling matter”.
The RMS pullbacks have strictly positive divisors. A zero ReLU
preactivation permits continuity when the incoming cotangent is zero
or when the gate stays closed in a neighborhood.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.CapriNorm

open Filter Set Landscape.Neural Scale
open CapriMini (epsilon)
open CapriMini.Paired (denseAdjoint reluTangent rmsTangent)
open scoped Topology

/-- A dense transpose applied to a cotangent is continuous in the two inputs. -/
theorem continuousWithinAt_denseAdjoint {α C H : Type*} [TopologicalSpace α] [Fintype H]
    {A : α → C → H → ℝ} {u : α → H → ℝ} {p : α} {s : Set α}
    (hA : Continuous A) (hu : ContinuousWithinAt u s p) :
    ContinuousWithinAt (fun x => denseAdjoint (A x) (u x)) s p := by
  apply continuousWithinAt_pi.mpr
  intro i
  unfold denseAdjoint
  exact tendsto_finsetSum Finset.univ fun j _ =>
    (((continuous_apply j).comp ((continuous_apply i).comp hA)).continuousWithinAt).mul
      (continuousWithinAt_pi.mp hu j)

/-- The native RMS pullback is continuous with the positive fixed epsilon. -/
theorem continuousWithinAt_rmsTangent {α I : Type*} [TopologicalSpace α] [Fintype I]
    {x u : α → I → ℝ} {p : α} {s : Set α} (hx : Continuous x) (hu : ContinuousWithinAt u s p) :
    ContinuousWithinAt (fun z => rmsTangent (x z) (u z)) s p := by
  let y (s : α) := rmsNorm epsilon (x s)
  have hy : Continuous y := (continuous_rmsNorm epsilon_pos).comp hx
  have hdot : ContinuousWithinAt (fun z => ∑ j, y z j * u z j) s p :=
    tendsto_finsetSum Finset.univ fun j _ =>
      (((continuous_apply j).comp hy).continuousWithinAt).mul (continuousWithinAt_pi.mp hu j)
  have hmean : Continuous fun s => meanSquare (x s) := by
    unfold meanSquare
    exact (continuous_finsetSum _ fun j _ => ((continuous_apply j).comp hx).pow 2).div_const _
  have hden : Continuous fun s => Real.sqrt (epsilon + meanSquare (x s)) :=
    (continuous_const.add hmean).sqrt
  apply continuousWithinAt_pi.mpr
  intro i
  unfold rmsTangent
  exact ((continuousWithinAt_pi.mp hu i).sub
    ((((continuous_apply i).comp hy).continuousWithinAt).mul (hdot.div_const _))).div
      hden.continuousWithinAt (rmsDivisor_pos (x p)).ne'

theorem continuousAt_denseAdjoint {α C H : Type*} [TopologicalSpace α] [Fintype H]
    {A : α → C → H → ℝ} {u : α → H → ℝ} {p : α}
    (hA : Continuous A) (hu : ContinuousAt u p) :
    ContinuousAt (fun x => denseAdjoint (A x) (u x)) p :=
  (continuousWithinAt_univ _ _).1 (continuousWithinAt_denseAdjoint hA hu.continuousWithinAt)

theorem continuousAt_rmsTangent {α I : Type*} [TopologicalSpace α] [Fintype I]
    {x u : α → I → ℝ} {p : α} (hx : Continuous x) (hu : ContinuousAt u p) :
    ContinuousAt (fun s => rmsTangent (x s) (u s)) p :=
  (continuousWithinAt_univ _ _).1 (continuousWithinAt_rmsTangent hx hu.continuousWithinAt)

/-- Both branches tend to zero when the supplied cotangent tends to zero. -/
theorem continuousWithinAt_reluTangent_of_cotangent_zero {α : Type*} [TopologicalSpace α]
    {f u : α → ℝ} {p : α} {s : Set α} (hu : ContinuousWithinAt u s p) (hz : u p = 0) :
    ContinuousWithinAt (fun z => reluTangent (f z) (u z)) s p := by
  change Tendsto (fun z => reluTangent (f z) (u z)) (𝓝[s] p) (𝓝 (reluTangent (f p) (u p)))
  rw [show reluTangent (f p) (u p) = 0 by simp [reluTangent, hz]]
  apply squeeze_zero_norm _ (by simpa only [hz, norm_zero] using hu.norm.tendsto)
  intro s
  unfold reluTangent
  split_ifs <;> simp only [le_rfl, norm_zero, norm_nonneg]

/-- With continuous inputs, the only discontinuous case is a tied gate
that opens arbitrarily nearby while carrying a nonzero cotangent. -/
theorem continuousWithinAt_reluTangent_iff {α : Type*} [TopologicalSpace α]
    {f u : α → ℝ} {p : α} {s : Set α}
    (hf : ContinuousWithinAt f s p) (hu : ContinuousWithinAt u s p) :
    ContinuousWithinAt (fun z => reluTangent (f z) (u z)) s p ↔
      f p ≠ 0 ∨ u p = 0 ∨ ∀ᶠ z in 𝓝[s] p, f z ≤ 0 := by
  constructor
  · intro h
    by_cases hf₀ : f p = 0
    · by_cases hu₀ : u p = 0
      · exact Or.inr (Or.inl hu₀)
      · refine Or.inr (Or.inr ?_)
        have hd := (h.sub hu).tendsto.eventually_ne (b₂ := (0 : ℝ)) (by
          change reluTangent (f p) (u p) - u p ≠ 0
          simpa only [reluTangent, hf₀, lt_irrefl, ite_false, zero_sub, neg_ne_zero] using hu₀)
        filter_upwards [hd] with s hs
        by_contra! hp
        apply hs
        change reluTangent (f s) (u s) - u s = 0
        simp only [reluTangent, ite_eq_left hp, sub_self]
    · exact Or.inl hf₀
  · intro h
    have hclosed (hp : f p ≤ 0) (he : ∀ᶠ z in 𝓝[s] p, f z ≤ 0) :
        ContinuousWithinAt (fun z => reluTangent (f z) (u z)) s p := by
      refine (continuousWithinAt_const (b := (0 : ℝ))).congr_of_eventuallyEq ?_ ?_
      · filter_upwards [he] with z hz
        simp only [reluTangent, ite_eq_right (not_lt.mpr hz)]
      · simp only [reluTangent, ite_eq_right (not_lt.mpr hp)]
    by_cases hp : f p = 0
    · rcases h with hn | hz | he
      · exact (hn hp).elim
      · exact continuousWithinAt_reluTangent_of_cotangent_zero hu hz
      · exact hclosed hp.le he
    · rcases lt_or_gt_of_ne hp with hn | hpos
      · exact hclosed hn.le ((hf.tendsto.eventually_lt_const hn).mono fun _ hz => hz.le)
      · refine hu.congr_of_eventuallyEq ?_ (by simp only [reluTangent, ite_eq_left hpos])
        filter_upwards [hf.tendsto.eventually_const_lt hpos] with z hz
        simp only [reluTangent, ite_eq_left hz]

theorem continuousAt_reluTangent_of_cotangent_zero {α : Type*} [TopologicalSpace α]
    {f u : α → ℝ} {p : α} (hu : ContinuousAt u p) (hz : u p = 0) :
    ContinuousAt (fun s => reluTangent (f s) (u s)) p :=
  (continuousWithinAt_univ _ _).1 (continuousWithinAt_reluTangent_of_cotangent_zero hu.continuousWithinAt hz)

theorem continuousAt_reluTangent_iff {α : Type*} [TopologicalSpace α] {f u : α → ℝ} {p : α}
    (hf : ContinuousAt f p) (hu : ContinuousAt u p) :
    ContinuousAt (fun s => reluTangent (f s) (u s)) p ↔
      f p ≠ 0 ∨ u p = 0 ∨ ∀ᶠ s in 𝓝 p, f s ≤ 0 := by
  simpa only [continuousWithinAt_univ, nhdsWithin_univ] using
    (continuousWithinAt_reluTangent_iff (s := univ) hf.continuousWithinAt hu.continuousWithinAt)

/-- Nonzero preactivations suffice for local ReLU pullback continuity. -/
theorem continuousAt_reluTangent {α : Type*} [TopologicalSpace α] {f u : α → ℝ} {p : α}
    (hf : ContinuousAt f p) (hu : ContinuousAt u p) (hn : f p ≠ 0) :
    ContinuousAt (fun s => reluTangent (f s) (u s)) p :=
  (continuousAt_reluTangent_iff hf hu).2 (Or.inl hn)

/-- Continuous block pullbacks allow tied gates with zero incoming
cotangent or gates that remain closed nearby. -/
theorem continuousWithinAt_blockPullback_of_stable_relu
    {α C H : Type*} [TopologicalSpace α] [Fintype C] [Fintype H]
    {w : α → ProjectedLayer C H} {x u : α → C → ℝ} {p : α} {s : Set α} (gain : ℝ)
    (hup : Continuous fun s => (w s).up) (hdown : Continuous fun s => (w s).down)
    (hx : Continuous x) (hu : ContinuousWithinAt u s p)
    (hgate : ∀ j, dense (w p).up (x p) j ≠ 0 ∨ reluIncomingCotangent gain (w p) (x p) (u p) j = 0 ∨
      ∀ᶠ z in 𝓝[s] p, dense (w z).up (x z) j ≤ 0) :
    ContinuousWithinAt (fun z => (blockPullback gain (w z) (x z) (u z)).input) s p ∧
      ContinuousWithinAt (fun z => (blockPullback gain (w z) (x z) (u z)).up) s p ∧
      ContinuousWithinAt (fun z => (blockPullback gain (w z) (x z) (u z)).down) s p := by
  have hpre := continuous_dense hup hx
  have hrect : Continuous (fun s => rectified (w s) (x s)) :=
    continuous_pi fun j => continuous_const.max ((continuous_apply j).comp hpre)
  have hnorm : Continuous (fun s => downInput (w s) (x s)) :=
    (continuous_rmsNorm epsilon_pos).comp hrect
  have hgain : ContinuousWithinAt (fun z i => gain * u z i) s p :=
    continuousWithinAt_pi.mpr fun i => (continuousWithinAt_pi.mp hu i).const_mul gain
  have hgdown : ContinuousWithinAt (fun z => downCotangent gain (w z) (x z) (u z)) s p :=
    continuousWithinAt_rmsTangent (continuous_dense hdown hnorm) hgain
  have hbefore : ContinuousWithinAt (fun z => reluIncomingCotangent gain (w z) (x z) (u z)) s p :=
    continuousWithinAt_rmsTangent hrect (continuousWithinAt_denseAdjoint hdown hgdown)
  have hgup : ContinuousWithinAt (fun z => upCotangent gain (w z) (x z) (u z)) s p := by
    apply continuousWithinAt_pi.mpr
    intro j
    exact (continuousWithinAt_reluTangent_iff
      (((continuous_apply j).comp hpre).continuousWithinAt) (continuousWithinAt_pi.mp hbefore j)).2 (hgate j)
  refine ⟨?_, ?_, ?_⟩
  · exact hu.add (continuousWithinAt_denseAdjoint hup hgup)
  · exact continuousWithinAt_pi.mpr fun i => continuousWithinAt_pi.mpr fun j =>
      (((continuous_apply i).comp hx).continuousWithinAt).mul (continuousWithinAt_pi.mp hgup j)
  · exact continuousWithinAt_pi.mpr fun j => continuousWithinAt_pi.mpr fun i =>
      (((continuous_apply j).comp hnorm).continuousWithinAt).mul (continuousWithinAt_pi.mp hgdown i)

theorem continuousAt_blockPullback_of_stable_relu
    {α C H : Type*} [TopologicalSpace α] [Fintype C] [Fintype H]
    {w : α → ProjectedLayer C H} {x u : α → C → ℝ} {p : α} (gain : ℝ)
    (hup : Continuous fun s => (w s).up) (hdown : Continuous fun s => (w s).down)
    (hx : Continuous x) (hu : ContinuousAt u p)
    (hgate : ∀ j, dense (w p).up (x p) j ≠ 0 ∨ reluIncomingCotangent gain (w p) (x p) (u p) j = 0 ∨
      ∀ᶠ s in 𝓝 p, dense (w s).up (x s) j ≤ 0) :
    ContinuousAt (fun s => (blockPullback gain (w s) (x s) (u s)).input) p ∧
      ContinuousAt (fun s => (blockPullback gain (w s) (x s) (u s)).up) p ∧
      ContinuousAt (fun s => (blockPullback gain (w s) (x s) (u s)).down) p := by
  simpa only [continuousWithinAt_univ] using
    (continuousWithinAt_blockPullback_of_stable_relu (s := univ) gain hup hdown hx hu.continuousWithinAt
      (by simpa only [nhdsWithin_univ] using hgate))

/-- Nonzero preactivations are one sufficient condition for continuity
of each of the block's three pullbacks. -/
theorem continuousAt_blockPullback {α C H : Type*} [TopologicalSpace α] [Fintype C] [Fintype H]
    {w : α → ProjectedLayer C H} {x u : α → C → ℝ} {p : α} (gain : ℝ)
    (hup : Continuous fun s => (w s).up) (hdown : Continuous fun s => (w s).down)
    (hx : Continuous x) (hu : ContinuousAt u p) (hgate : ∀ j, dense (w p).up (x p) j ≠ 0) :
    ContinuousAt (fun s => (blockPullback gain (w s) (x s) (u s)).input) p ∧
      ContinuousAt (fun s => (blockPullback gain (w s) (x s) (u s)).up) p ∧
      ContinuousAt (fun s => (blockPullback gain (w s) (x s) (u s)).down) p :=
  continuousAt_blockPullback_of_stable_relu gain hup hdown hx hu fun j => Or.inl (hgate j)

example : ContinuousAt (fun t : ℝ => reluTangent (1 + t) (t ^ 2)) 0 :=
  continuousAt_reluTangent (continuousAt_const.add continuousAt_id) (continuousAt_id.pow 2)
    (by norm_num)

example : ContinuousAt (fun t : ℝ => reluTangent t t) 0 :=
  continuousAt_reluTangent_of_cotangent_zero continuousAt_id rfl

example : ContinuousAt (fun t : ℝ => reluTangent (-t ^ 2) 1) 0 :=
  (continuousAt_reluTangent_iff ((continuousAt_id.pow 2).neg) continuousAt_const).2
    (Or.inr (Or.inr (Eventually.of_forall fun t => neg_nonpos.mpr (sq_nonneg t))))

example : ContinuousWithinAt (fun t : ℝ => reluTangent t 1) (Iio 0) 0 := by
  have h : ∀ᶠ t in 𝓝[Iio 0] (0 : ℝ), t < 0 := self_mem_nhdsWithin
  exact (continuousWithinAt_reluTangent_iff continuous_id.continuousWithinAt continuousWithinAt_const).2
    (Or.inr (Or.inr (h.mono fun _ ht => ht.le)))

example : ¬ ContinuousAt (fun t : ℝ => reluTangent t 1) 0 := by
  intro h
  have hclosed : ∀ᶠ t : ℝ in 𝓝 0, t ≤ 0 := by
    simpa only [ne_eq, not_true_eq_false, one_ne_zero, false_or] using
      (continuousAt_reluTangent_iff (f := fun t : ℝ => t) (u := fun _ => 1)
        continuousAt_id continuousAt_const).1 h
  have hpos : ∀ᶠ t in 𝓝[Set.Ioi 0] (0 : ℝ), 0 < t := self_mem_nhdsWithin
  let _ : (𝓝[Set.Ioi 0] (0 : ℝ)).NeBot := nhdsWithin_Ioi_neBot le_rfl
  obtain ⟨t, hle, ht⟩ := ((hclosed.filter_mono nhdsWithin_le_nhds).and hpos).exists
  exact (not_lt_of_ge hle) ht

example := continuousAt_denseAdjoint (α := ℝ) (C := Fin 1) (H := Fin 1)
  (A := fun _ _ _ => 1) (u := fun t _ => t) (p := 0)
  continuous_const ((continuous_pi fun _ => continuous_id).continuousAt)

example := continuousAt_rmsTangent (α := ℝ) (I := Fin 1)
  (x := fun _ _ => 0) (u := fun t _ => t) (p := 0)
  continuous_const ((continuous_pi fun _ => continuous_id).continuousAt)

example := continuousAt_blockPullback (α := ℝ) (C := Fin 1) (H := Fin 1)
  (w := fun _ => ⟨fun _ _ => 1, fun _ _ => 1⟩) (x := fun _ _ => 1) (u := fun t _ => t)
  (p := 0) 1 continuous_const continuous_const continuous_const
  ((continuous_pi fun _ => continuous_id).continuousAt) (by intro j; norm_num [dense])

end Transformer.Rotate90.CapriMicro.CapriNorm
