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

open Filter Landscape.Neural Scale
open CapriMini (epsilon)
open CapriMini.Paired (denseAdjoint reluTangent rmsTangent)
open scoped Topology

/-- A dense transpose applied to a cotangent is continuous in the two inputs. -/
theorem continuousAt_denseAdjoint {α C H : Type*} [TopologicalSpace α] [Fintype H]
    {A : α → C → H → ℝ} {u : α → H → ℝ} {p : α}
    (hA : Continuous A) (hu : ContinuousAt u p) :
    ContinuousAt (fun x => denseAdjoint (A x) (u x)) p := by
  apply continuousAt_pi.mpr
  intro i
  unfold denseAdjoint
  exact tendsto_finsetSum Finset.univ fun j _ =>
    (((continuous_apply j).comp ((continuous_apply i).comp hA)).continuousAt).mul
      (continuousAt_pi.mp hu j)

/-- The native RMS pullback is continuous with the positive fixed epsilon. -/
theorem continuousAt_rmsTangent {α I : Type*} [TopologicalSpace α] [Fintype I]
    {x u : α → I → ℝ} {p : α} (hx : Continuous x) (hu : ContinuousAt u p) :
    ContinuousAt (fun s => rmsTangent (x s) (u s)) p := by
  let y (s : α) := rmsNorm epsilon (x s)
  have hy : Continuous y := (continuous_rmsNorm epsilon_pos).comp hx
  have hdot : ContinuousAt (fun s => ∑ j, y s j * u s j) p :=
    tendsto_finsetSum Finset.univ fun j _ =>
      (((continuous_apply j).comp hy).continuousAt).mul (continuousAt_pi.mp hu j)
  have hmean : Continuous fun s => meanSquare (x s) := by
    unfold meanSquare
    exact (continuous_finsetSum _ fun j _ => ((continuous_apply j).comp hx).pow 2).div_const _
  have hden : Continuous fun s => Real.sqrt (epsilon + meanSquare (x s)) :=
    (continuous_const.add hmean).sqrt
  apply continuousAt_pi.mpr
  intro i
  unfold rmsTangent
  exact ((continuousAt_pi.mp hu i).sub
    ((((continuous_apply i).comp hy).continuousAt).mul (hdot.div_const _))).div
      hden.continuousAt (rmsDivisor_pos (x p)).ne'

/-- A native ReLU pullback is continuous at a nonzero preactivation. -/
theorem continuousAt_reluTangent {α : Type*} [TopologicalSpace α] {f u : α → ℝ} {p : α}
    (hf : ContinuousAt f p) (hu : ContinuousAt u p) (hn : f p ≠ 0) :
    ContinuousAt (fun s => reluTangent (f s) (u s)) p := by
  rcases lt_or_gt_of_ne hn with h | h
  · have he := hf.eventually_lt (continuousAt_const (y := (0 : ℝ))) h
    apply (continuousAt_const (y := (0 : ℝ))).congr
    filter_upwards [he] with s hs
    simp [reluTangent, not_lt.mpr hs.le]
  · have he := (continuousAt_const (y := (0 : ℝ))).eventually_lt hf h
    apply hu.congr
    filter_upwards [he] with s hs
    simp [reluTangent, hs]

/-- Both branches tend to zero when the supplied cotangent tends to zero. -/
theorem continuousAt_reluTangent_of_cotangent_zero {α : Type*} [TopologicalSpace α]
    {f u : α → ℝ} {p : α} (hu : ContinuousAt u p) (hz : u p = 0) :
    ContinuousAt (fun s => reluTangent (f s) (u s)) p := by
  change Tendsto (fun s => reluTangent (f s) (u s)) (𝓝 p) (𝓝 (reluTangent (f p) (u p)))
  rw [show reluTangent (f p) (u p) = 0 by simp [reluTangent, hz]]
  apply squeeze_zero_norm _ (by simpa only [hz, norm_zero] using hu.norm.tendsto)
  intro s
  unfold reluTangent
  split_ifs <;> simp only [le_rfl, norm_zero, norm_nonneg]

/-- With continuous inputs, the only discontinuous case is a tied gate
that opens arbitrarily nearby while carrying a nonzero cotangent. -/
theorem continuousAt_reluTangent_iff {α : Type*} [TopologicalSpace α] {f u : α → ℝ} {p : α}
    (hf : ContinuousAt f p) (hu : ContinuousAt u p) :
    ContinuousAt (fun s => reluTangent (f s) (u s)) p ↔
      f p ≠ 0 ∨ u p = 0 ∨ ∀ᶠ s in 𝓝 p, f s ≤ 0 := by
  constructor
  · intro h
    by_cases hf₀ : f p = 0
    · by_cases hu₀ : u p = 0
      · exact Or.inr (Or.inl hu₀)
      · refine Or.inr (Or.inr ?_)
        have hd := (h.sub hu).eventually_ne (y := (0 : ℝ)) (by
          change reluTangent (f p) (u p) - u p ≠ 0
          simpa only [reluTangent, hf₀, lt_irrefl, ite_false, zero_sub, neg_ne_zero] using hu₀)
        filter_upwards [hd] with s hs
        by_contra! hp
        apply hs
        change reluTangent (f s) (u s) - u s = 0
        simp only [reluTangent, ite_eq_left hp, sub_self]
    · exact Or.inl hf₀
  · rintro (hn | hz | he)
    · exact continuousAt_reluTangent hf hu hn
    · exact continuousAt_reluTangent_of_cotangent_zero hu hz
    · apply (continuousAt_const (y := (0 : ℝ))).congr
      filter_upwards [he] with s hs
      simp only [reluTangent, ite_eq_right (not_lt.mpr hs)]

/-- Continuous block pullbacks allow tied gates with zero incoming
cotangent or gates that remain closed nearby. -/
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
  have hpre := continuous_dense hup hx
  have hrect : Continuous (fun s => rectified (w s) (x s)) :=
    continuous_pi fun j => continuous_const.max ((continuous_apply j).comp hpre)
  have hnorm : Continuous (fun s => downInput (w s) (x s)) :=
    (continuous_rmsNorm epsilon_pos).comp hrect
  have hgain : ContinuousAt (fun s i => gain * u s i) p :=
    continuousAt_pi.mpr fun i => (continuousAt_pi.mp hu i).const_mul gain
  have hgdown : ContinuousAt (fun s => downCotangent gain (w s) (x s) (u s)) p :=
    continuousAt_rmsTangent (continuous_dense hdown hnorm) hgain
  have hbefore : ContinuousAt (fun s => reluIncomingCotangent gain (w s) (x s) (u s)) p :=
    continuousAt_rmsTangent hrect (continuousAt_denseAdjoint hdown hgdown)
  have hgup : ContinuousAt (fun s => upCotangent gain (w s) (x s) (u s)) p := by
    apply continuousAt_pi.mpr
    intro j
    exact (continuousAt_reluTangent_iff
      (((continuous_apply j).comp hpre).continuousAt) (continuousAt_pi.mp hbefore j)).2 (hgate j)
  refine ⟨?_, ?_, ?_⟩
  · exact hu.add (continuousAt_denseAdjoint hup hgup)
  · exact continuousAt_pi.mpr fun i => continuousAt_pi.mpr fun j =>
      (((continuous_apply i).comp hx).continuousAt).mul (continuousAt_pi.mp hgup j)
  · exact continuousAt_pi.mpr fun j => continuousAt_pi.mpr fun i =>
      (((continuous_apply j).comp hnorm).continuousAt).mul (continuousAt_pi.mp hgdown i)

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
