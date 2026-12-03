module

public import Transformer.Rotate90.CapriMicro.ZeroEpsilonPullbackBounds
public import Transformer.Rotate90.CapriMicro.BlockAdjointContinuity

/-!
# Continuity of the zero-epsilon block pullback at strict gates

Source: `review/flat_spectrum.md`, *Forward regularity for the large-weight windows*.
Active blocks need positive RMS denominators and stable ReLU gates.
Strictly inactive blocks pass the skip cotangent through unchanged.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Landscape.Neural Scale
open CapriMini.Paired (denseAdjoint reluTangent)
open scoped Topology

variable {α : Type*} [TopologicalSpace α] {p : α}

theorem continuousAt_denseAdjoint_varying {C H : Type*} [Fintype H]
    {A : α → C → H → ℝ} {u : α → H → ℝ} (hA : ContinuousAt A p) (hu : ContinuousAt u p) :
    ContinuousAt (fun t => denseAdjoint (A t) (u t)) p := by
  apply continuousAt_pi.mpr
  intro i
  exact tendsto_finsetSum Finset.univ fun j _ =>
    (continuousAt_pi.mp (continuousAt_pi.mp hA i) j).mul (continuousAt_pi.mp hu j)

/-- The native RMS pullback is continuous in both vectors and RMS epsilon
where the normalization denominator is positive. -/
theorem continuousAt_rmsTangent_varying {I : Type*} [Fintype I]
    {eps : α → ℝ} {x u : α → I → ℝ} (heps : ContinuousAt eps p) (hx : ContinuousAt x p)
    (hu : ContinuousAt u p) (hpos : 0 < eps p + meanSquare (x p)) :
    ContinuousAt (fun t => CapriNorm.WithEpsilon.rmsTangent (eps t) (x t) (u t)) p := by
  let y (t : α) := rmsNorm (eps t) (x t)
  have hy : ContinuousAt y p := continuousAt_rmsNorm_varying heps hx hpos
  have hdot : ContinuousAt (fun t => (∑ j, y t j * u t j) / (Fintype.card I : ℝ)) p :=
    (tendsto_finsetSum Finset.univ fun j _ => (continuousAt_pi.mp hy j).mul
      (continuousAt_pi.mp hu j)).div_const _
  have hmean : Continuous (meanSquare : (I → ℝ) → ℝ) := by
    unfold meanSquare
    exact (continuous_finsetSum _ fun j _ => (continuous_apply j).pow 2).div_const _
  apply continuousAt_pi.mpr
  intro i
  exact ((continuousAt_pi.mp hu i).sub ((continuousAt_pi.mp hy i).mul hdot)).div
    (heps.add (hmean.continuousAt.comp hx)).sqrt (Real.sqrt_pos.2 hpos).ne'

variable {pairs ffnWidth : ℕ+}

/-- With every Up preactivation nonzero, regular zero-epsilon forward
states have continuous native input and matrix pullbacks. -/
theorem continuousAt_zeroEpsilonBlockPullback {eps : α → ℝ}
    {up : α → Channel pairs → Inner ffnWidth → ℝ}
    {down : α → Inner ffnWidth → Channel pairs → ℝ}
    {x u : α → Channel pairs → ℝ}
    (heps : ContinuousAt eps p) (hzero : eps p = 0)
    (hup : ContinuousAt up p) (hdown : ContinuousAt down p) (hx : ContinuousAt x p)
    (hu : ContinuousAt u p) (hreg : ZeroEpsilonBlockRegular ⟨up p, down p⟩ (x p))
    (hgate : ∀ i, dense (up p) (x p) i ≠ 0) (gain : ℝ) :
    let pullback t := CapriNorm.WithEpsilon.blockPullback (eps t) gain ⟨up t, down t⟩ (x t) (u t)
    ContinuousAt (fun t => (pullback t).input) p ∧
    ContinuousAt (fun t => (pullback t).up) p ∧ ContinuousAt (fun t => (pullback t).down) p := by
  let block (t : α) : ProjectedLayer (Channel pairs) (Inner ffnWidth) := ⟨up t, down t⟩
  let pre (t : α) := dense (up t) (x t)
  have hpre : ContinuousAt pre p := continuousAt_dense hup hx
  rcases hreg with hinactive | ⟨hact, houtput⟩
  · have hnear : ∀ᶠ t in 𝓝 p, ∀ j, pre t j < 0 :=
      eventually_all.mpr fun j => (continuousAt_pi.mp hpre j).eventually_lt_const (hinactive j)
    have hskip : ∀ᶠ t in 𝓝 p, CapriNorm.WithEpsilon.blockPullback (eps t) gain (block t)
        (x t) (u t) = ⟨u t, 0, 0⟩ :=
      hnear.mono fun t h => blockPullback_of_strictly_inactive (eps t) gain (block t) (x t) (u t) h
    exact ⟨hu.congr (hskip.mono fun _ h => (congrArg (fun pull => pull.input) h).symm),
      continuousAt_const.congr (hskip.mono fun _ h => (congrArg (fun pull => pull.up) h).symm),
      continuousAt_const.congr (hskip.mono fun _ h => (congrArg (fun pull => pull.down) h).symm)⟩
  · let act (t : α) := CapriNorm.rectified (block t) (x t)
    have ha : ContinuousAt act p := continuousAt_pi.mpr fun j =>
      continuousAt_const.max (continuousAt_pi.mp hpre j)
    have haPos : 0 < eps p + meanSquare (act p) := by rw [hzero, zero_add]; exact hact
    have hn := continuousAt_rmsNorm_varying heps ha haPos
    have ho := continuousAt_dense hdown hn
    have hoPos : 0 < eps p + meanSquare (dense (down p) (rmsNorm (eps p) (act p))) := by
      rw [hzero, zero_add]
      exact houtput
    have hgdown : ContinuousAt (fun t => CapriNorm.WithEpsilon.downCotangent
        (eps t) gain (block t) (x t) (u t)) p :=
      continuousAt_rmsTangent_varying heps ho
        (continuousAt_pi.mpr fun i => (continuousAt_pi.mp hu i).const_mul gain) hoPos
    have hgateIn := continuousAt_rmsTangent_varying heps ha
      (continuousAt_denseAdjoint_varying hdown hgdown) haPos
    have hgup : ContinuousAt (fun t => CapriNorm.WithEpsilon.upCotangent
        (eps t) gain (block t) (x t) (u t)) p :=
      continuousAt_pi.mpr fun j => CapriNorm.continuousAt_reluTangent
        (continuousAt_pi.mp hpre j) (continuousAt_pi.mp hgateIn j) (hgate j)
    exact ⟨hu.add (continuousAt_denseAdjoint_varying hup hgup),
      continuousAt_pi.mpr fun i => continuousAt_pi.mpr fun j =>
        (continuousAt_pi.mp hx i).mul (continuousAt_pi.mp hgup j),
      continuousAt_pi.mpr fun j => continuousAt_pi.mpr fun i =>
        (continuousAt_pi.mp hn j).mul (continuousAt_pi.mp hgdown i)⟩

example : ContinuousAt (fun e : ℝ => CapriNorm.WithEpsilon.rmsTangent e
    (fun _ : Fin 1 => 1) (fun _ => 1)) 0 :=
  continuousAt_rmsTangent_varying continuousAt_id continuousAt_const continuousAt_const (by norm_num [meanSquare])

end Transformer.Rotate90.CapriMicro
