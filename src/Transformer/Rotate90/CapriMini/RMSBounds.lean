module

public import Transformer.Rotate90.CapriMini.Gradient
public import Mathlib.Algebra.BigOperators.Field

/-!
# Correlated normalization formulas for capri-mini

Source: the mask-92 forward and backward normalization equations in
`experiments/rotate90_analytic/src/stacks/program.rs` and their real
versions in `CapriMini.Gradient`. These identities expose a shared
coordinate in both the norm and the normalized vector. In the
interval replay they give a centered forward formula and a split
adjoint formula, with the self term combined before enclosing it.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMini

open Landscape.Neural
open Paired (rmsTangent)

variable {C : Type*} [Fintype C]

/-- The exact normalized activation written as the activation at a
chosen center plus a correction. The component's own perturbation
is collected into one term. -/
theorem rmsNorm_centered {eps : ℝ} (he : 0 < eps) (x c : C → ℝ) (i : C)
    [DecidableEq C] :
    let r := Real.sqrt (eps + meanSquare x)
    let r₀ := Real.sqrt (eps + meanSquare c)
    let gain := fun j => (x j + c j) / ((Fintype.card C : ℝ) * (r + r₀))
    let center := rmsNorm eps c i
    rmsNorm eps x i = center +
      ((1 - center * gain i) * (x i - c i) -
        center * ∑ j ∈ Finset.univ.erase i, gain j * (x j - c j)) / r := by
  dsimp only
  let r := Real.sqrt (eps + meanSquare x)
  let r₀ := Real.sqrt (eps + meanSquare c)
  let gain := fun j => (x j + c j) / ((Fintype.card C : ℝ) * (r + r₀))
  let center := rmsNorm eps c i
  have hx := rmsNorm_radicand_pos he x
  have hc := rmsNorm_radicand_pos he c
  have hr : 0 < r := Real.sqrt_pos.2 hx
  have hr₀ : 0 < r₀ := Real.sqrt_pos.2 hc
  have hsq : (r - r₀) * (r + r₀) = meanSquare x - meanSquare c := by
    nlinarith only [Real.sq_sqrt hx.le, Real.sq_sqrt hc.le]
  have hsum : (∑ j, gain j * (x j - c j)) = r - r₀ := by
    unfold gain
    simp_rw [div_mul_eq_mul_div]
    rw [← Finset.sum_div, ← div_div]
    have hterm (j : C) : (x j + c j) * (x j - c j) = (x j)^2 - (c j)^2 := by ring
    simp_rw [hterm]
    rw [Finset.sum_sub_distrib, ← div_sub_div_same]
    change (meanSquare x - meanSquare c) / (r + r₀) = r - r₀
    exact (div_eq_iff (add_pos hr hr₀).ne').2 hsq.symm
  have hsplit := (Finset.sum_erase_add Finset.univ (fun j => gain j * (x j - c j))
    (Finset.mem_univ i)).trans hsum
  have hmul := congrArg (fun a : ℝ => center * a) hsplit
  have hcenter : center * r₀ = c i := div_mul_cancel₀ _ hr₀.ne'
  change x i / r = center +
    ((1 - center * gain i) * (x i - c i) -
      center * ∑ j ∈ Finset.univ.erase i, gain j * (x j - c j)) / r
  apply mul_right_cancel₀ hr.ne'
  rw [div_mul_cancel₀ _ hr.ne', add_mul, div_mul_cancel₀ _ hr.ne']
  nlinarith only [hmul, hcenter]

example : 0 < (1 / 100000 : ℝ) := by norm_num

/-- The symmetric RMS tangent used in the backward pass, with the
coefficient of the differentiated coordinate collected into a single
term. The off-diagonal sum excludes that coordinate. -/
theorem rmsTangent_split (x dx : C → ℝ) (i : C) [DecidableEq C] :
    let y := rmsNorm epsilon x
    let n : ℝ := Fintype.card C
    rmsTangent x dx i =
      ((1 - (y i)^2 / n) * dx i -
        y i / n * (∑ j ∈ Finset.univ.erase i, y j * dx j)) /
          Real.sqrt (epsilon + meanSquare x) := by
  dsimp only [rmsTangent]
  rw [← Finset.sum_erase_add Finset.univ
    (fun j => rmsNorm epsilon x j * dx j) (Finset.mem_univ i)]
  ring

/-- The RMS tangent is self-adjoint for the channel dot product.
This identifies the adjoint evaluated in the numerical backward pass
with the tangent in the formal gradient. -/
theorem rmsTangent_selfAdjoint (x u v : C → ℝ) :
    (∑ i, rmsTangent x u i * v i) = ∑ i, u i * rmsTangent x v i := by
  let y := rmsNorm epsilon x
  let r := Real.sqrt (epsilon + meanSquare x)
  let dot := fun (a b : C → ℝ) => ∑ i, a i * b i
  have commute (a b : C → ℝ) : dot a b = dot b a := by
    unfold dot
    exact Finset.sum_congr rfl fun i _ => mul_comm (a i) (b i)
  have form (a b : C → ℝ) :
      (∑ i, rmsTangent x a i * b i) =
        (dot a b - dot y a * dot y b / Fintype.card C) / r := by
    change (∑ i, ((a i - y i * (dot y a / Fintype.card C)) / r) * b i) = _
    simp_rw [div_mul_eq_mul_div, sub_mul]
    rw [← Finset.sum_div, Finset.sum_sub_distrib]
    have h : (∑ i, (y i * (dot y a / Fintype.card C)) * b i) =
        dot y a * dot y b / Fintype.card C := by
      calc
        _ = ∑ i, (y i * b i) * (dot y a / Fintype.card C) :=
          Finset.sum_congr rfl fun i _ => by ring
        _ = _ := by rw [← Finset.sum_mul]; change dot y b * _ = _; ring
    rw [h]
  calc
    _ = (dot u v - dot y u * dot y v / Fintype.card C) / r := form u v
    _ = (dot v u - dot y v * dot y u / Fintype.card C) / r := by
      rw [commute u v, mul_comm (dot y u)]
    _ = ∑ i, rmsTangent x v i * u i := (form v u).symm
    _ = _ := Finset.sum_congr rfl fun i _ => mul_comm _ _

end Transformer.Rotate90.CapriMini
