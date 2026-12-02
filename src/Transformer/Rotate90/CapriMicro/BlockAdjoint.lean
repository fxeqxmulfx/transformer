module

public import Transformer.Rotate90.CapriMicro.ForwardBounds

/-!
# Backward bounds for a capri-norm block

Source: mask 675 in `projected_backward`, `write_adjoint` and
`pointwise_adjoint` in `experiments/rotate90_analytic/src/stacks/program.rs`.
The real-arithmetic reverse pass crosses the Down RMSNorm and the post-ReLU
RMSNorm in that order. Each matrix cotangent is an outer product.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.CapriNorm

open Landscape.Neural Scale
open CapriMini.Paired (denseAdjoint reluTangent rmsTangent)

variable {C H : Type*} [Fintype C] [Fintype H]

/-- Cotangents immediately after the two dense maps, before transposing them. -/
noncomputable def downCotangent (gain : ℝ) (w : ProjectedLayer C H) (x u : C → ℝ) : C → ℝ :=
  rmsTangent (dense w.down (downInput w x)) (fun i => gain * u i)

/-- Cotangent arriving at ReLU before the strict-positive mask is applied. -/
noncomputable def reluIncomingCotangent (gain : ℝ) (w : ProjectedLayer C H) (x u : C → ℝ) : H → ℝ :=
  rmsTangent (rectified w x) (denseAdjoint w.down (downCotangent gain w x u))

noncomputable def upCotangent (gain : ℝ) (w : ProjectedLayer C H) (x u : C → ℝ) : H → ℝ :=
  fun j => reluTangent (dense w.up x j) (reluIncomingCotangent gain w x u j)

/-- At a tied ReLU, the coordinate of its rectified vector is zero.
The RMS pullback's coupling term then vanishes at that coordinate. -/
theorem reluIncomingCotangent_eq_of_tie (gain : ℝ) (w : ProjectedLayer C H)
    (x u : C → ℝ) (j : H) (htie : dense w.up x j = 0) :
    reluIncomingCotangent gain w x u j =
      denseAdjoint w.down (downCotangent gain w x u) j / rmsDivisor (rectified w x) := by
  have hzero : rectified w x j = 0 := by
    simp only [rectified, htie, max_self]
  simp only [reluIncomingCotangent, rmsTangent, rmsNorm, rmsDivisor, hzero, zero_div, zero_mul, sub_zero]

/-- At a tie the exact zero-cotangent test is orthogonality of the
outgoing Down row to the cotangent of the Down map. -/
theorem reluIncomingCotangent_zero_iff_of_tie (gain : ℝ) (w : ProjectedLayer C H)
    (x u : C → ℝ) (j : H) (htie : dense w.up x j = 0) :
    reluIncomingCotangent gain w x u j = 0 ↔
      denseAdjoint w.down (downCotangent gain w x u) j = 0 := by
  rw [reluIncomingCotangent_eq_of_tie gain w x u j htie, div_eq_zero_iff]
  simp only [(rmsDivisor_pos _).ne', or_false]

/-- A tied gate with a zero outgoing Down row has zero incoming cotangent
for every cotangent supplied by the remaining stack. -/
theorem reluIncomingCotangent_eq_zero_of_tie_of_down_zero (gain : ℝ) (w : ProjectedLayer C H)
    (x u : C → ℝ) (j : H) (htie : dense w.up x j = 0) (hdown : ∀ i, w.down j i = 0) :
    reluIncomingCotangent gain w x u j = 0 := by
  rw [reluIncomingCotangent_zero_iff_of_tie gain w x u j htie]
  simp only [denseAdjoint, hdown, zero_mul, Finset.sum_const_zero]

/-- The reverse update on the skip state and both trainable matrices. -/
structure BlockPullback (C H : Type*) where
  input : C → ℝ
  up : C → H → ℝ
  down : H → C → ℝ

/-- Assemble the three cotangents from the value passed by the ReLU mask. -/
noncomputable def blockPullbackFromUp (gain : ℝ) (w : ProjectedLayer C H)
    (x u : C → ℝ) (gUp : H → ℝ) : BlockPullback C H :=
  let gDown := downCotangent gain w x u
  ⟨fun i => u i + denseAdjoint w.up gUp i,
    fun i j => x i * gUp j,
    fun j i => downInput w x j * gDown i⟩

noncomputable def blockPullback (gain : ℝ) (w : ProjectedLayer C H) (x u : C → ℝ) :
    BlockPullback C H :=
  blockPullbackFromUp gain w x u (upCotangent gain w x u)

/-- Bounds per unit of incoming cotangent, using the two realized divisors. -/
noncomputable def downFactor (gain : ℝ) (w : ProjectedLayer C H) (x : C → ℝ) : ℝ :=
  |gain| / rmsDivisor (dense w.down (downInput w x))

noncomputable def upFactor (gain : ℝ) (w : ProjectedLayer C H) (x : C → ℝ) : ℝ :=
  frobenius w.down * downFactor gain w x / rmsDivisor (rectified w x)

noncomputable def blockAmplification (gain : ℝ) (w : ProjectedLayer C H) (x : C → ℝ) : ℝ :=
  1 + frobenius w.up * upFactor gain w x

theorem downFactor_nonneg (gain : ℝ) (w : ProjectedLayer C H) (x : C → ℝ) :
    0 ≤ downFactor gain w x :=
  div_nonneg (abs_nonneg _) (rmsDivisor_pos _).le

theorem upFactor_nonneg (gain : ℝ) (w : ProjectedLayer C H) (x : C → ℝ) :
    0 ≤ upFactor gain w x :=
  div_nonneg (mul_nonneg (frobenius_nonneg _) (downFactor_nonneg _ _ _)) (rmsDivisor_pos _).le

theorem blockAmplification_nonneg (gain : ℝ) (w : ProjectedLayer C H) (x : C → ℝ) :
    0 ≤ blockAmplification gain w x :=
  add_nonneg zero_le_one (mul_nonneg (frobenius_nonneg _) (upFactor_nonneg _ _ _))

variable [Nonempty C] [Nonempty H]

omit [Nonempty H] in
private theorem downCotangent_bound (gain : ℝ) (w : ProjectedLayer C H) (x u : C → ℝ) :
    l2 (downCotangent gain w x u) ≤ downFactor gain w x * l2 u := by
  unfold downCotangent downFactor
  have h := rmsTangent_l2_le (dense w.down (downInput w x)) (fun i => gain * u i)
  rwa [l2_scale, ← div_mul_eq_mul_div] at h

private theorem upCotangent_bound (gain : ℝ) (w : ProjectedLayer C H) (x u : C → ℝ) :
    l2 (upCotangent gain w x u) ≤ upFactor gain w x * l2 u := by
  let g := downCotangent gain w x u
  let v := denseAdjoint w.down g
  calc
    l2 (upCotangent gain w x u) ≤ l2 (rmsTangent (rectified w x) v) :=
      reluTangent_l2_le _ _
    _ ≤ l2 v / rmsDivisor (rectified w x) := rmsTangent_l2_le _ _
    _ ≤ (frobenius w.down * (downFactor gain w x * l2 u)) / rmsDivisor (rectified w x) :=
      div_le_div_of_nonneg_right ((l2_denseAdjoint_le _ _).trans
        (mul_le_mul_of_nonneg_left (downCotangent_bound gain w x u) (frobenius_nonneg _)))
        (rmsDivisor_pos _).le
    _ = upFactor gain w x * l2 u := by
      rw [upFactor, div_mul_eq_mul_div, mul_assoc]

/-- Bounds on the state cotangent and the Up and Down matrix gradients
for a single projected backward step of mask 675. -/
theorem blockPullback_bounds (gain : ℝ) (w : ProjectedLayer C H) (x u : C → ℝ) :
    let g := blockPullback gain w x u
    l2 g.input ≤ blockAmplification gain w x * l2 u ∧
      frobenius g.up ≤ l2 x * upFactor gain w x * l2 u ∧
      frobenius g.down ≤ l2 (downInput w x) * downFactor gain w x * l2 u := by
  let gUp := upCotangent gain w x u
  let gDown := downCotangent gain w x u
  have hUp := upCotangent_bound gain w x u
  have hDown := downCotangent_bound gain w x u
  constructor
  · change l2 (fun i => u i + denseAdjoint w.up gUp i) ≤ _
    calc
      _ ≤ l2 u + l2 (denseAdjoint w.up gUp) := l2_add_le _ _
      _ ≤ l2 u + frobenius w.up * (upFactor gain w x * l2 u) :=
        add_le_add le_rfl ((l2_denseAdjoint_le _ _).trans
          (mul_le_mul_of_nonneg_left hUp (frobenius_nonneg _)))
      _ = _ := by rw [blockAmplification, add_mul, one_mul, mul_assoc]
  · change frobenius (fun i j => x i * gUp j) ≤ _ ∧
      frobenius (fun j i => downInput w x j * gDown i) ≤ _
    rw [frobenius_outer, frobenius_outer, mul_assoc, mul_assoc]
    exact ⟨mul_le_mul_of_nonneg_left hUp (l2_nonneg _),
      mul_le_mul_of_nonneg_left hDown (l2_nonneg _)⟩

example (gain : ℝ) (w : ProjectedLayer (Fin 32) (Fin 64)) (x u : Fin 32 → ℝ) :
    l2 (blockPullback gain w x u).input ≤ blockAmplification gain w x * l2 u :=
  (blockPullback_bounds gain w x u).1

example (x u : Fin 1 → ℝ) : reluIncomingCotangent 1
    (⟨fun _ _ => 0, fun _ _ => 0⟩ : ProjectedLayer (Fin 1) (Fin 1)) x u 0 = 0 :=
  reluIncomingCotangent_eq_zero_of_tie_of_down_zero 1 _ x u 0 (by simp [dense]) (fun _ => rfl)

end Transformer.Rotate90.CapriMicro.CapriNorm
