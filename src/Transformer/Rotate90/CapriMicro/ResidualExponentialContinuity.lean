module

public import Transformer.Rotate90.CapriMicro.ResidualExponentialBounds

/-!
# Continuity of the residual odds bounds

Source: `review/flat_spectrum.md`, *Testing the training budget from
relative odds*. For fixed nonnegative weights, the tilted mass is
positive whenever any weight is positive. When every weight vanishes
the lower bound is identically zero.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset CapriNorm
open scoped Topology

variable {A Q I : Type*} [TopologicalSpace A] [Fintype I] {point : A}

private theorem continuousAt_l2 {v : A → I → ℝ} (hv : ContinuousAt v point) :
    ContinuousAt (fun x => l2 (v x)) point := by
  simp only [l2_eq]
  exact (tendsto_finsetSum univ fun i _ => (continuousAt_pi.mp hv i).pow 2).sqrt

/-- Varying the center exponents and the readout directions continuously
varies the Jensen lower bound. -/
theorem continuousAt_residualExponentialLower (s : Finset Q) (weight : Q → ℝ) (radius : ℝ)
    {center : A → Q → ℝ} {direction : A → Q → I → ℝ}
    (hw : ∀ q ∈ s, 0 ≤ weight q)
    (hc : ∀ q ∈ s, ContinuousAt (fun x => center x q) point)
    (hd : ∀ q ∈ s, ContinuousAt (fun x => direction x q) point) :
    ContinuousAt (fun x => residualExponentialLower s weight (center x) (direction x) radius) point := by
  let tilted (x : A) (q : Q) := weight q * Real.exp (center x q)
  let mass (x : A) := ∑ q ∈ s, tilted x q
  let mean (x : A) (i : I) := (∑ q ∈ s, tilted x q * direction x q i) / mass x
  by_cases hs : ∃ q ∈ s, 0 < weight q
  · obtain ⟨q, hqs, hq⟩ := hs
    have hpos : 0 < mass point :=
      (mul_pos hq (Real.exp_pos _)).trans_le
        (single_le_sum (fun j hj => mul_nonneg (hw j hj) (Real.exp_pos _).le) hqs)
    have htilted (j : Q) (hj : j ∈ s) : ContinuousAt (fun x => tilted x j) point :=
      continuousAt_const.mul (Real.continuous_exp.continuousAt.comp (hc j hj))
    have hmass : ContinuousAt mass point := tendsto_finsetSum s htilted
    have hmean : ContinuousAt mean point := continuousAt_pi.mpr fun i =>
      (tendsto_finsetSum s fun j hj => (htilted j hj).mul (continuousAt_pi.mp (hd j hj) i)).div
        hmass hpos.ne'
    have hn : ContinuousAt (fun x => -(radius * l2 (mean x))) point :=
      (continuousAt_const.mul (continuousAt_l2 hmean)).neg
    exact hmass.mul (Real.continuous_exp.continuousAt.comp hn)
  · have hz (q : Q) (hq : q ∈ s) : weight q = 0 :=
      le_antisymm (not_lt.mp (fun h => hs ⟨q, hq, h⟩)) (hw q hq)
    have heq : (fun x => residualExponentialLower s weight (center x) (direction x) radius) =
        fun _ => 0 := by
      funext x
      have hmass : mass x = 0 := sum_eq_zero fun q hq => by simp [tilted, hz q hq]
      change mass x * Real.exp (-(radius * l2 (mean x))) = 0
      rw [hmass, zero_mul]
    rw [heq]
    exact continuousAt_const

/-- The termwise upper bound is continuous in the center exponents
and the readout directions. -/
theorem continuousAt_residualExponentialUpper (s : Finset Q) (weight : Q → ℝ) (radius : ℝ)
    {center : A → Q → ℝ} {direction : A → Q → I → ℝ}
    (hc : ∀ q ∈ s, ContinuousAt (fun x => center x q) point)
    (hd : ∀ q ∈ s, ContinuousAt (fun x => direction x q) point) :
    ContinuousAt (fun x => residualExponentialUpper s weight (center x) (direction x) radius) point := by
  unfold residualExponentialUpper
  refine tendsto_finsetSum s fun q hq => ?_
  have h : ContinuousAt (fun x => center x q + radius * l2 (direction x q)) point :=
    (hc q hq).add (continuousAt_const.mul (continuousAt_l2 (hd q hq)))
  exact continuousAt_const.mul (Real.continuous_exp.continuousAt.comp h)

end Transformer.Rotate90.CapriMicro
