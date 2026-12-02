module

public import Transformer.Rotate90.CapriMicro.FiniteEpsilonScale
public import Transformer.Rotate90.CapriMicro.BlockAdjoint

/-!
# Scaling the native mask-675 block pullback

Source: “Can we drop the √2 from Capri-Norm’s embeddings?” and the
mask-675 reverse pass of `CapriMicro.BlockAdjoint`. At a scaled weight
matrix, the input cotangent is unchanged and each matrix cotangent is
divided by the scale. The comparison divides the RMS epsilon by the
square of the scale and preserves the native ReLU rule at zero.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.CapriNorm.WithEpsilon

open Landscape.Neural Scale
open CapriMini.Paired (denseAdjoint reluTangent)

/-- The native RMS pullback with an explicit RMS epsilon. -/
noncomputable def rmsTangent {I : Type*} [Fintype I] (eps : ℝ) (x u : I → ℝ) : I → ℝ :=
  let y := rmsNorm eps x
  let coupling := (∑ i, y i * u i) / Fintype.card I
  fun i => (u i - y i * coupling) / Real.sqrt (eps + meanSquare x)

theorem rmsTangent_default {I : Type*} [Fintype I] (x u : I → ℝ) :
    rmsTangent CapriMini.epsilon x u = CapriMini.Paired.rmsTangent x u := rfl

/-- Positive rescaling divides the cotangent at an RMSNorm input by the scale. -/
theorem rmsTangent_uniformScale {I : Type*} [Fintype I] {c : ℝ} (hc : 0 < c)
    (eps : ℝ) (x u : I → ℝ) :
    rmsTangent eps (fun i => c * x i) u =
      fun i => rmsTangent (eps / c ^ 2) x u i / c := by
  have hm : meanSquare (fun i => c * x i) = c ^ 2 * meanSquare x := by
    simp only [meanSquare, mul_pow, ← Finset.mul_sum, mul_div_assoc]
  have hroot : Real.sqrt (eps + c ^ 2 * meanSquare x) =
      c * Real.sqrt (eps / c ^ 2 + meanSquare x) := by
    rw [show eps + c ^ 2 * meanSquare x = c ^ 2 * (eps / c ^ 2 + meanSquare x) by
      field_simp [hc.ne'], Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq hc.le]
  funext i
  simp only [rmsTangent, rmsNorm_mul hc, hm, hroot, div_div]
  rw [mul_comm c]

example (x u : Fin 2 → ℝ) := rmsTangent_uniformScale two_pos (1 / 100000) x u

variable {C H : Type*} [Fintype C] [Fintype H]

noncomputable def downInput (eps : ℝ) (w : ProjectedLayer C H) (x : C → ℝ) : H → ℝ :=
  rmsNorm eps (rectified w x)

noncomputable def downCotangent (eps gain : ℝ) (w : ProjectedLayer C H) (x u : C → ℝ) : C → ℝ :=
  rmsTangent eps (dense w.down (downInput eps w x)) (fun i => gain * u i)

noncomputable def upCotangent (eps gain : ℝ) (w : ProjectedLayer C H) (x u : C → ℝ) : H → ℝ :=
  let v := rmsTangent eps (rectified w x) (denseAdjoint w.down (downCotangent eps gain w x u))
  fun j => reluTangent (dense w.up x j) (v j)

/-- The native block pullback with the given epsilon at both FFN norms. -/
noncomputable def blockPullback (eps gain : ℝ) (w : ProjectedLayer C H) (x u : C → ℝ) :
    BlockPullback C H :=
  let gUp := upCotangent eps gain w x u
  let gDown := downCotangent eps gain w x u
  ⟨fun i => u i + denseAdjoint w.up gUp i,
    fun i j => x i * gUp j,
    fun j i => downInput eps w x j * gDown i⟩

theorem blockPullback_default (gain : ℝ) (w : ProjectedLayer C H) (x u : C → ℝ) :
    blockPullback CapriMini.epsilon gain w x u = CapriNorm.blockPullback gain w x u := rfl

omit [Fintype C] in
private theorem denseAdjoint_uniformScale {c : ℝ} (hc : 0 < c) (A : C → H → ℝ) (v : H → ℝ) :
    denseAdjoint (fun i j => c * A i j) (fun j => v j / c) = denseAdjoint A v := by
  funext i
  unfold denseAdjoint
  apply Finset.sum_congr rfl
  intro j _
  field_simp [hc.ne']

omit [Fintype H] in
private theorem rectified_uniformScale {c : ℝ} (hc : 0 < c) (w : ProjectedLayer C H) (x : C → ℝ) :
    rectified (scaleLayer c c w) x = fun j => c * rectified w x j := by
  unfold rectified
  change (fun j => max 0 (dense (fun i j => c * w.up i j) x j)) =
    fun j => c * max 0 (dense w.up x j)
  rw [dense_const_mul, relu_const_mul hc.le]

private theorem downInput_uniformScale {c : ℝ} (hc : 0 < c) (eps : ℝ)
    (w : ProjectedLayer C H) (x : C → ℝ) :
    downInput eps (scaleLayer c c w) x = downInput (eps / c ^ 2) w x := by
  rw [downInput, downInput, rectified_uniformScale hc, rmsNorm_mul hc]

private theorem downCotangent_uniformScale {c : ℝ} (hc : 0 < c) (eps gain : ℝ)
    (w : ProjectedLayer C H) (x u : C → ℝ) :
    downCotangent eps gain (scaleLayer c c w) x u =
      fun i => downCotangent (eps / c ^ 2) gain w x u i / c := by
  simp only [downCotangent, downInput_uniformScale hc]
  simp only [scaleLayer, dense_const_mul, rmsTangent_uniformScale hc]

private theorem upCotangent_uniformScale {c : ℝ} (hc : 0 < c) (eps gain : ℝ)
    (w : ProjectedLayer C H) (x u : C → ℝ) :
    upCotangent eps gain (scaleLayer c c w) x u =
      fun j => upCotangent (eps / c ^ 2) gain w x u j / c := by
  simp only [upCotangent, rectified_uniformScale hc, downCotangent_uniformScale hc]
  simp only [scaleLayer,
    denseAdjoint_uniformScale hc, rmsTangent_uniformScale hc, dense_const_mul]
  funext j
  by_cases hj : 0 < dense w.up x j
  · simp only [reluTangent, mul_pos hc hj, hj, ite_true]
  · simp only [reluTangent, mul_pos_iff_of_pos_left hc, hj, ite_false, zero_div]

/-- The actual input and weight cotangents transform at finite epsilon,
including at the zero boundary of the native ReLU. -/
theorem blockPullback_uniformScale {c : ℝ} (hc : 0 < c) (eps gain : ℝ)
    (w : ProjectedLayer C H) (x u : C → ℝ) :
    let original := blockPullback (eps / c ^ 2) gain w x u
    blockPullback eps gain (scaleLayer c c w) x u =
      ⟨original.input, fun i j => original.up i j / c, fun j i => original.down j i / c⟩ := by
  simp only [blockPullback, upCotangent_uniformScale hc, downCotangent_uniformScale hc,
    downInput_uniformScale hc]
  simp only [scaleLayer, denseAdjoint_uniformScale hc, mul_div_assoc]

example (w : ProjectedLayer (Fin 2) (Fin 3)) (x u : Fin 2 → ℝ) :=
  blockPullback_uniformScale two_pos (1 / 100000) 1 w x u

end Transformer.Rotate90.CapriMicro.CapriNorm.WithEpsilon
