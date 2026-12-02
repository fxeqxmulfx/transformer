module

public import Transformer.Rotate90.CapriMicro.BlockRightTangent

/-!
# Coordinate error bounds for the mask-675 block tangent

Sources: the native twelve-step block and `review/flat_spectrum.md`,
*Minibatch AdamW on the same split*. Propagate coordinate errors through
the absolute coefficients of each dense map and of the RMSNorm
Jacobian. The ReLU right tangent is nonexpansive in its direction and
ignores all errors at a strictly negative gate.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.CapriNorm

open Finset Landscape.Neural Scale
open CapriMini (epsilon)
open CapriMini.Paired (rmsTangent)

private theorem abs_weighted_sum_sub_le {I : Type*} [Fintype I]
    (c u v e : I → ℝ) (he : ∀ k, |u k - v k| ≤ e k) :
    |(∑ k, c k * u k) - (∑ k, c k * v k)| ≤ ∑ k, |c k| * e k := by
  rw [← sum_sub_distrib]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun k _ => ?_)
  rw [← mul_sub, abs_mul]
  exact mul_le_mul_of_nonneg_left (he k) (abs_nonneg _)

theorem abs_add_sub_add_le (a b c d : ℝ) : |(a + b) - (c + d)| ≤ |a - c| + |b - d| := by
  rw [show (a + b) - (c + d) = (a - c) + (b - d) by ring]
  exact abs_add_le _ _

/-- Coordinate bound for the two contributions to the tangent of a dense map. -/
noncomputable def denseTangentError {C H : Type*} [Fintype C]
    (A eA : C → H → ℝ) (x ex : C → ℝ) (j : H) : ℝ :=
  (∑ i, |A i j| * ex i) + ∑ i, |x i| * eA i j

theorem abs_denseTangent_sub_le {C H : Type*} [Fintype C]
    (A uA vA eA : C → H → ℝ) (x u v e : C → ℝ)
    (hA : ∀ i j, |uA i j - vA i j| ≤ eA i j) (hx : ∀ i, |u i - v i| ≤ e i) (j : H) :
    |(dense A u j + dense uA x j) - (dense A v j + dense vA x j)| ≤
      denseTangentError A eA x e j := by
  refine (abs_add_sub_add_le ..).trans (add_le_add ?_ ?_)
  · simpa only [dense, mul_comm] using abs_weighted_sum_sub_le (fun i => A i j) u v e hx
  · exact abs_weighted_sum_sub_le x (fun i => uA i j) (fun i => vA i j) (fun i => eA i j) (fun i => hA i j)

/-- Numerator of an entry of the RMSNorm Jacobian. -/
noncomputable def rmsTangentNumerator {I : Type*} [Fintype I] (x : I → ℝ)
    (i j : I) : ℝ := by
  classical
  exact (if j = i then 1 else 0) - rmsNorm epsilon x i * rmsNorm epsilon x j / Fintype.card I

private theorem rmsTangent_eq_weighted_sum {I : Type*} [Fintype I] (x u : I → ℝ) (i : I) :
    rmsTangent x u i =
      (∑ j, rmsTangentNumerator x i j * u j) / √(epsilon + meanSquare x) := by
  classical
  unfold rmsTangent rmsTangentNumerator
  simp only [sub_mul, sum_sub_distrib, ite_mul, one_mul, zero_mul, sum_ite_eq', mem_univ, ite_true]
  congr 2
  calc
    _ = (∑ j, rmsNorm epsilon x i * (rmsNorm epsilon x j * u j)) / Fintype.card I := by
      rw [← mul_sum, mul_div_assoc]
    _ = _ := by
      rw [sum_div]
      exact sum_congr rfl fun j _ => by ring

/-- Use the absolute Jacobian of the actual RMS normalization at the
base input. Each source coordinate has its own supplied error. -/
noncomputable def rmsTangentError {I : Type*} [Fintype I] (x e : I → ℝ) (i : I) : ℝ :=
  (∑ j, |rmsTangentNumerator x i j| * e j) / √(epsilon + meanSquare x)

theorem abs_rmsTangent_sub_le {I : Type*} [Fintype I] (x u v e : I → ℝ)
    (h : ∀ i, |u i - v i| ≤ e i) (i : I) :
    |rmsTangent x u i - rmsTangent x v i| ≤ rmsTangentError x e i := by
  rw [rmsTangent_eq_weighted_sum, rmsTangent_eq_weighted_sum, ← sub_div, abs_div,
    abs_of_nonneg (Real.sqrt_nonneg _)]
  exact div_le_div_of_nonneg_right (abs_weighted_sum_sub_le (rmsTangentNumerator x i) u v e h)
    (Real.sqrt_nonneg _)

/-- Strictly inactive gates kill the error. Tied gates can pass it. -/
noncomputable def reluRightTangentError (x e : ℝ) : ℝ := if x < 0 then 0 else e

theorem abs_reluRightTangent_sub_le (x u v e : ℝ) (h : |u - v| ≤ e) :
    |reluRightTangent x u - reluRightTangent x v| ≤ reluRightTangentError x e := by
  by_cases hp : 0 < x
  · rwa [reluRightTangent, reluRightTangent, ite_eq_left hp, ite_eq_left hp,
      reluRightTangentError, ite_eq_right hp.not_gt]
  · by_cases hn : x < 0
    · simp only [reluRightTangent, reluRightTangentError, ite_eq_right hp, ite_eq_left hn, sub_self, abs_zero, le_rfl]
    · simp only [reluRightTangent, reluRightTangentError, ite_eq_right hp, ite_eq_right hn]
      exact (by simpa only [max_comm 0 u, max_comm 0 v] using abs_max_sub_max_le_abs u v 0 :
        |max 0 u - max 0 v| ≤ |u - v|).trans h

variable {C H : Type*} [Fintype C] [Fintype H]

/-- Coordinate errors propagated through one native residual block. -/
noncomputable def blockRightTangentError (gain : ℝ) (w ew : ProjectedLayer C H)
    (x ex : C → ℝ) : C → ℝ :=
  let pre := dense w.up x
  let epre := denseTangentError w.up ew.up x ex
  let act := fun j => max 0 (pre j)
  let eact := fun j => reluRightTangentError (pre j) (epre j)
  let normed := rmsNorm epsilon act
  let enormed := rmsTangentError act eact
  let down := dense w.down normed
  let edown := denseTangentError w.down ew.down normed enormed
  fun i => ex i + |gain| * rmsTangentError down edown i

/-- A coordinate error stays within the propagated bound for all base
preactivations, including zeros. -/
theorem abs_blockRightTangent_sub_le (gain : ℝ) (w u v ew : ProjectedLayer C H)
    (x dx dy ex : C → ℝ)
    (hu : ∀ i j, |u.up i j - v.up i j| ≤ ew.up i j)
    (hd : ∀ j i, |u.down j i - v.down j i| ≤ ew.down j i)
    (hx : ∀ i, |dx i - dy i| ≤ ex i) (i : C) :
    |blockRightTangent gain w u x dx i - blockRightTangent gain w v x dy i| ≤
      blockRightTangentError gain w ew x ex i := by
  let pre := dense w.up x
  let act := fun j => max 0 (pre j)
  let normed := rmsNorm epsilon act
  let dact (dw : ProjectedLayer C H) (z : C → ℝ) j :=
    reluRightTangent (pre j) (dense w.up z j + dense dw.up x j)
  let eact j := reluRightTangentError (pre j) (denseTangentError w.up ew.up x ex j)
  have ha (j : H) : |dact u dx j - dact v dy j| ≤ eact j :=
    abs_reluRightTangent_sub_le _ _ _ _ (abs_denseTangent_sub_le w.up u.up v.up ew.up x dx dy ex hu hx j)
  let dn (dw : ProjectedLayer C H) (z : C → ℝ) :=
    fun i => dense w.down (rmsTangent act (dact dw z)) i + dense dw.down normed i
  let en := denseTangentError w.down ew.down normed (rmsTangentError act eact)
  let base := dense w.down normed
  have hb (i : C) : |dn u dx i - dn v dy i| ≤ en i :=
    abs_denseTangent_sub_le w.down u.down v.down ew.down normed _ _ _ hd
      (abs_rmsTangent_sub_le act _ _ _ ha) i
  change |(dx i + gain * rmsTangent base (dn u dx) i) -
    (dy i + gain * rmsTangent base (dn v dy) i)| ≤ ex i + |gain| * rmsTangentError base en i
  refine (abs_add_sub_add_le ..).trans (add_le_add (hx i) ?_)
  rw [← mul_sub, abs_mul]
  exact mul_le_mul_of_nonneg_left (abs_rmsTangent_sub_le base _ _ _ hb i) (abs_nonneg _)

example : |reluRightTangent 0 2 - reluRightTangent 0 (-1)| ≤ reluRightTangentError 0 3 :=
  abs_reluRightTangent_sub_le 0 2 (-1) 3 (by norm_num)

example := abs_blockRightTangent_sub_le (C := Fin 1) (H := Fin 1) 1
  ⟨fun _ _ => 1, fun _ _ => 1⟩ ⟨fun _ _ => 1, fun _ _ => 0⟩ ⟨fun _ _ => 0, fun _ _ => 2⟩
  ⟨fun _ _ => 1, fun _ _ => 2⟩ (fun _ => 1) (fun _ => 1) (fun _ => 0) (fun _ => 1)
  (fun _ _ => by norm_num) (fun _ _ => by norm_num) (fun _ => by norm_num) 0

end Transformer.Rotate90.CapriMicro.CapriNorm
