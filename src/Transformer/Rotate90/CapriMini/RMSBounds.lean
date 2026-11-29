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

/-- The exact normalized activation at a chosen center plus a correction,
including a change to the positive offset in the RMS radicand. The
component's own perturbation is collected into one term. -/
theorem rmsNorm_variable_centered {eps eps₀ : ℝ} (he : 0 < eps) (he₀ : 0 < eps₀)
    (x c : C → ℝ) (i : C) [DecidableEq C] :
    let r := Real.sqrt (eps + meanSquare x)
    let r₀ := Real.sqrt (eps₀ + meanSquare c)
    let gain := fun j => (x j + c j) / ((Fintype.card C : ℝ) * (r + r₀))
    let center := rmsNorm eps₀ c i
    rmsNorm eps x i = center +
      ((1 - center * gain i) * (x i - c i) -
        center * ((eps - eps₀) / (r + r₀) +
          ∑ j ∈ Finset.univ.erase i, gain j * (x j - c j))) / r := by
  dsimp only
  let r := Real.sqrt (eps + meanSquare x)
  let r₀ := Real.sqrt (eps₀ + meanSquare c)
  let gain := fun j => (x j + c j) / ((Fintype.card C : ℝ) * (r + r₀))
  let center := rmsNorm eps₀ c i
  have hx := rmsNorm_radicand_pos he x
  have hc := rmsNorm_radicand_pos he₀ c
  have hr : 0 < r := Real.sqrt_pos.2 hx
  have hr₀ : 0 < r₀ := Real.sqrt_pos.2 hc
  have hsq : (r - r₀) * (r + r₀) = (eps - eps₀) + (meanSquare x - meanSquare c) := by
    nlinarith only [Real.sq_sqrt hx.le, Real.sq_sqrt hc.le]
  have hsum : (∑ j, gain j * (x j - c j)) = (meanSquare x - meanSquare c) / (r + r₀) := by
    unfold gain
    simp_rw [div_mul_eq_mul_div]
    rw [← Finset.sum_div, ← div_div]
    have hterm (j : C) : (x j + c j) * (x j - c j) = (x j)^2 - (c j)^2 := by ring
    simp_rw [hterm]
    rw [Finset.sum_sub_distrib, ← div_sub_div_same]
    rfl
  have hdiff : (eps - eps₀) / (r + r₀) + (∑ j, gain j * (x j - c j)) = r - r₀ := by
    rw [hsum, ← add_div]
    exact (div_eq_iff (add_pos hr hr₀).ne').2 hsq.symm
  rw [← Finset.sum_erase_add Finset.univ (fun j => gain j * (x j - c j))
    (Finset.mem_univ i)] at hdiff
  have hmul := congrArg (fun a : ℝ => center * a) hdiff
  have hcenter : center * r₀ = c i := div_mul_cancel₀ _ hr₀.ne'
  change x i / r = center +
    ((1 - center * gain i) * (x i - c i) -
      center * ((eps - eps₀) / (r + r₀) + ∑ j ∈ Finset.univ.erase i, gain j * (x j - c j))) / r
  apply mul_right_cancel₀ hr.ne'
  rw [div_mul_cancel₀ _ hr.ne', add_mul, div_mul_cancel₀ _ hr.ne']
  nlinarith only [hmul, hcenter]

/-- The centered normalization formula with the same offset at both inputs. -/
theorem rmsNorm_centered {eps : ℝ} (he : 0 < eps) (x c : C → ℝ) (i : C)
    [DecidableEq C] :
    let r := Real.sqrt (eps + meanSquare x)
    let r₀ := Real.sqrt (eps + meanSquare c)
    let gain := fun j => (x j + c j) / ((Fintype.card C : ℝ) * (r + r₀))
    let center := rmsNorm eps c i
    rmsNorm eps x i = center +
      ((1 - center * gain i) * (x i - c i) -
        center * ∑ j ∈ Finset.univ.erase i, gain j * (x j - c j)) / r := by
  simpa only [sub_self, zero_div, zero_add] using rmsNorm_variable_centered he he x c i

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

namespace Paired

variable {pairs : ℕ+}

/-- The mask-92 branch from the capri-mini experiment can use the raw
dense product and share the first RMS across both normalizations. -/
theorem branchNormalization_shared (A : Channel pairs → Channel pairs → ℝ)
    (x : Channel pairs → ℝ) :
    let raw := dense A x
    let pre := dense A (rmsNorm epsilon x)
    let r := Real.sqrt (epsilon + meanSquare x)
    let q := Real.sqrt (epsilon * (epsilon + meanSquare x) + meanSquare raw)
    (∀ j, rmsNorm epsilon pre j = raw j / q) ∧
      (Real.sqrt (epsilon + meanSquare pre))⁻¹ = r / q := by
  let raw := dense A x
  let pre := dense A (rmsNorm epsilon x)
  let r := Real.sqrt (epsilon + meanSquare x)
  let d := epsilon * (epsilon + meanSquare x) + meanSquare raw
  let q := Real.sqrt d
  have he : 0 < epsilon := by norm_num [epsilon]
  have hr2 := rmsNorm_radicand_pos he x
  have hr : 0 < r := Real.sqrt_pos.2 hr2
  have hd : 0 < d := add_pos_of_pos_of_nonneg (mul_pos he hr2) (meanSquare_nonneg raw)
  have hq : 0 < q := Real.sqrt_pos.2 hd
  have hpre : pre = fun j => raw j / r := by
    funext j
    simp only [pre, raw, dense, rmsNorm, r, div_mul_eq_mul_div, Finset.sum_div]
  have hMean : meanSquare pre = meanSquare raw / r ^ 2 := by
    rw [hpre]
    simp only [meanSquare, div_pow, ← Finset.sum_div]
    ring
  have hRad : epsilon + meanSquare pre = d / r ^ 2 := by
    rw [hMean, show r ^ 2 = epsilon + meanSquare x from Real.sq_sqrt hr2.le]
    dsimp only [d]
    field_simp [hr2.ne']
  have hRoot : Real.sqrt (epsilon + meanSquare pre) = q / r := by
    rw [hRad, Real.sqrt_div hd.le, Real.sqrt_sq_eq_abs, abs_of_pos hr]
  constructor
  · intro j
    change pre j / Real.sqrt (epsilon + meanSquare pre) = raw j / q
    rw [hRoot, congrFun hpre j]
    field_simp [hr.ne', hq.ne']
  · rw [hRoot, inv_div]

end Paired

end Transformer.Rotate90.CapriMini
