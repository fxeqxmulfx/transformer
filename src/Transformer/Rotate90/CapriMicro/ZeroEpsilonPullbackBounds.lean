module

public import Transformer.Rotate90.CapriMicro.ZeroEpsilonContinuity
public import Mathlib.Analysis.Asymptotics.Lemmas
public import Mathlib.Analysis.Asymptotics.Ring

/-!
# Bounds on a block pullback near zero RMS epsilon

Source: `review/flat_spectrum.md`, *A large rate followed by near-cancellation
of decay*. Positive RMS radicands give bounded pullbacks at active blocks.
Strictly inactive blocks pass the incoming cotangent through the skip.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Asymptotics Landscape.Neural Scale
open CapriMini.Paired (denseAdjoint reluTangent)
open scoped Topology

variable {α : Type*} [TopologicalSpace α] {p : α}

local notation "BoundedNear" f:arg => (f =O[𝓝 p] (fun _ : α => (1 : ℝ)))

theorem boundedNear_mul {f g : α → ℝ} (hf : BoundedNear f) (hg : BoundedNear g) :
    BoundedNear (fun t => f t * g t) := by
  simpa only [mul_one] using hf.mul hg

theorem boundedNear_finsetSum {J : Type*} (s : Finset J) {f : J → α → ℝ}
    (hf : ∀ j ∈ s, BoundedNear (f j)) : BoundedNear (fun t => ∑ j ∈ s, f j t) := by
  exact (IsBigO.sum hf).congr_left (fun t => Finset.sum_apply t s f)

theorem boundedNear_denseAdjoint {C H : Type*} [Fintype H] {A : α → C → H → ℝ}
    {u : α → H → ℝ} (hA : ContinuousAt A p) (hu : ∀ j, BoundedNear (fun t => u t j))
    (i : C) : BoundedNear (fun t => denseAdjoint (A t) (u t) i) := by
  unfold denseAdjoint
  apply boundedNear_finsetSum
  intro j _
  exact boundedNear_mul ((continuousAt_pi.mp (continuousAt_pi.mp hA i) j).tendsto.isBigO_one ℝ) (hu j)

theorem boundedNear_rmsTangent {I : Type*} [Fintype I]
    {eps : α → ℝ} {x u : α → I → ℝ} (heps : ContinuousAt eps p) (hx : ContinuousAt x p)
    (hpos : 0 < eps p + meanSquare (x p))
    (hu : ∀ j, BoundedNear (fun a => u a j)) (i : I) :
    BoundedNear (fun a => CapriNorm.WithEpsilon.rmsTangent (eps a) (x a) (u a) i) := by
  let y (a : α) := rmsNorm (eps a) (x a)
  have hy : ContinuousAt y p := continuousAt_rmsNorm_varying heps hx hpos
  have hyb (j : I) : BoundedNear (fun a => y a j) := (continuousAt_pi.mp hy j).tendsto.isBigO_one ℝ
  have hdot : BoundedNear (fun a => ∑ j, y a j * u a j) :=
    boundedNear_finsetSum _ fun j _ => boundedNear_mul (hyb j) (hu j)
  have hmean : Continuous (meanSquare : (I → ℝ) → ℝ) :=
    (continuous_finsetSum _ fun j _ => (continuous_apply j).pow 2).div_const _
  have hdivisor := (heps.add (hmean.continuousAt.comp hx)).sqrt.inv₀ (Real.sqrt_pos.2 hpos).ne'
  have hinv : BoundedNear (fun a => (Real.sqrt (eps a + meanSquare (x a)))⁻¹) :=
    hdivisor.tendsto.isBigO_one ℝ
  unfold CapriNorm.WithEpsilon.rmsTangent
  simp only [div_eq_mul_inv]
  exact boundedNear_mul ((hu i).sub (boundedNear_mul (hyb i)
    (boundedNear_mul hdot (isBigO_const_one ℝ _ _)))) hinv

private theorem boundedNear_reluTangent {v u : α → ℝ} (hu : BoundedNear u) :
    BoundedNear (fun a => reluTangent (v a) (u a)) := by
  apply IsBigO.trans _ hu
  apply isBigO_of_le
  intro a
  unfold reluTangent
  split_ifs <;> simp only [le_rfl, norm_zero, norm_nonneg]

/-- A strictly inactive ReLU block passes its input cotangent unchanged and
has zero matrix cotangents, including at zero RMS epsilon. -/
theorem blockPullback_of_strictly_inactive {C H : Type*} [Fintype C] [Fintype H]
    (eps gain : ℝ) (block : ProjectedLayer C H) (x u : C → ℝ)
    (h : ∀ j, dense block.up x j < 0) :
    CapriNorm.WithEpsilon.blockPullback eps gain block x u = ⟨u, 0, 0⟩ := by
  have hrect : CapriNorm.rectified block x = 0 := funext fun j => max_eq_left (h j).le
  have hinput : CapriNorm.WithEpsilon.downInput eps block x = 0 := by
    unfold CapriNorm.WithEpsilon.downInput
    rw [hrect]
    funext i
    simp [rmsNorm]
  have hup : CapriNorm.WithEpsilon.upCotangent eps gain block x u = 0 := by
    funext j
    simp only [CapriNorm.WithEpsilon.upCotangent, reluTangent, not_lt.mpr (h j).le, ite_false,
      Pi.zero_apply]
  simp only [CapriNorm.WithEpsilon.blockPullback, hup, hinput, denseAdjoint, Pi.zero_apply,
    mul_zero, Finset.sum_const_zero, add_zero, zero_mul]
  rfl

variable {pairs ffnWidth : ℕ+}

/-- All packed block cotangents stay bounded at a regular zero-epsilon
forward state, even when individual ReLU gates can open or close nearby. -/
theorem boundedNear_zeroEpsilonBlockPullback {eps : α → ℝ}
    {up : α → Channel pairs → Inner ffnWidth → ℝ}
    {down : α → Inner ffnWidth → Channel pairs → ℝ}
    {x u : α → Channel pairs → ℝ}
    (heps : ContinuousAt eps p) (hzero : eps p = 0)
    (hup : ContinuousAt up p) (hdown : ContinuousAt down p) (hx : ContinuousAt x p)
    (hu : ∀ i, BoundedNear (fun a => u a i))
    (hreg : ZeroEpsilonBlockRegular ⟨up p, down p⟩ (x p)) (gain : ℝ) :
    let pullback a := CapriNorm.WithEpsilon.blockPullback (eps a) gain ⟨up a, down a⟩ (x a) (u a)
    (∀ i, BoundedNear (fun a => (pullback a).input i)) ∧
    (∀ i j, BoundedNear (fun a => (pullback a).up i j)) ∧
    (∀ j i, BoundedNear (fun a => (pullback a).down j i)) := by
  let block (a : α) : ProjectedLayer (Channel pairs) (Inner ffnWidth) := ⟨up a, down a⟩
  let pre a := dense (up a) (x a)
  have hpre : ContinuousAt pre p := continuousAt_dense hup hx
  rcases hreg with hinactive | ⟨hact, houtput⟩
  · have hnear : ∀ᶠ a in 𝓝 p, ∀ j, pre a j < 0 :=
      eventually_all.mpr fun j => (continuousAt_pi.mp hpre j).eventually_lt_const (hinactive j)
    have hskip : ∀ᶠ a in 𝓝 p, CapriNorm.WithEpsilon.blockPullback (eps a) gain (block a)
        (x a) (u a) = ⟨u a, 0, 0⟩ :=
      hnear.mono fun a h => blockPullback_of_strictly_inactive _ _ _ _ _ h
    refine ⟨fun i => (hu i).congr' ?_ EventuallyEq.rfl,
      fun i j => (isBigO_const_one ℝ (0 : ℝ) (𝓝 p)).congr' ?_ EventuallyEq.rfl,
      fun j i => (isBigO_const_one ℝ (0 : ℝ) (𝓝 p)).congr' ?_ EventuallyEq.rfl⟩
    · exact hskip.mono fun _ h => (congrArg (fun b => b.input i) h).symm
    · exact hskip.mono fun _ h => (congrArg (fun b => b.up i j) h).symm
    · exact hskip.mono fun _ h => (congrArg (fun b => b.down j i) h).symm
  · let act (a : α) := CapriNorm.rectified (block a) (x a)
    have ha : ContinuousAt act p :=
      continuousAt_pi.mpr fun j => continuousAt_const.max (continuousAt_pi.mp hpre j)
    have haPos : 0 < eps p + meanSquare (act p) := by rw [hzero, zero_add]; exact hact
    have hrows : ContinuousAt (fun a => rmsNorm (eps a) (act a)) p :=
      continuousAt_rmsNorm_varying heps ha haPos
    have ho := continuousAt_dense hdown hrows
    have hoPos : 0 < eps p + meanSquare (dense (down p) (rmsNorm (eps p) (act p))) := by
      rw [hzero, zero_add]
      exact houtput
    let gDown a := CapriNorm.WithEpsilon.downCotangent (eps a) gain (block a) (x a) (u a)
    let gUp a := CapriNorm.WithEpsilon.upCotangent (eps a) gain (block a) (x a) (u a)
    have hgDown (i : Channel pairs) : BoundedNear (fun a => gDown a i) :=
      boundedNear_rmsTangent heps ho hoPos (fun k => boundedNear_mul (isBigO_const_one ℝ gain _) (hu k)) i
    have hgUp (j : Inner ffnWidth) : BoundedNear (fun a => gUp a j) :=
      boundedNear_reluTangent (boundedNear_rmsTangent heps ha haPos
        (boundedNear_denseAdjoint hdown hgDown) j)
    exact ⟨fun i => (hu i).add (boundedNear_denseAdjoint hup hgUp i),
      fun i j => boundedNear_mul ((continuousAt_pi.mp hx i).tendsto.isBigO_one ℝ) (hgUp j),
      fun j i => boundedNear_mul ((continuousAt_pi.mp hrows j).tendsto.isBigO_one ℝ) (hgDown i)⟩

example : (fun t : ℝ => reluTangent t 1) =O[𝓝 (0 : ℝ)] (fun _ => (1 : ℝ)) :=
  boundedNear_reluTangent (isBigO_const_one ℝ 1 _)

end Transformer.Rotate90.CapriMicro
