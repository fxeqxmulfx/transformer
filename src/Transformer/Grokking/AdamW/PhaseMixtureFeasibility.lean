module

public import Mathlib.Analysis.LocallyConvex.Separation
public import Mathlib.LinearAlgebra.Matrix.ToLin

/-!
# Gordan's alternative for phase slopes

Source: `review/flat_spectrum.md`, *Testing feasibility of a phase
mixture*. A finite matrix of slopes admits a nonnegative phase mixture
that improves all scores strictly if and only if each nonzero
nonnegative weighting of the scores is improved by some phase.
-/

@[expose] public section

namespace Transformer.Grokking.AdamW

open Finset Filter Matrix Set
open scoped Topology

/-- A linear score on packed coordinates is the sum of its responses to
the individual coordinate perturbations. -/
theorem continuousLinearMap_apply_as_sum {I : Type*} [Fintype I] [DecidableEq I]
    (f : (I → ℝ) →L[ℝ] ℝ) (x : I → ℝ) :
    f x = ∑ i, x i * f (Pi.single i (1 : ℝ)) := by
  classical
  have hx : (∑ i, x i • Pi.single i (1 : ℝ)) = x := by
    funext j
    simp [Pi.single_apply, mul_ite]
  conv_lhs => rw [← hx, map_sum]
  simp only [map_smul, smul_eq_mul]

/-- A nonnegative mixture with all scores strictly improving exists
exactly when every nonzero weighting of the scores has an improving phase. -/
theorem exists_positive_phase_mixture_iff {I J : Type*} [Fintype I] [Fintype J]
    (A : Matrix I J ℝ) :
    (∃ a : J → ℝ, (∀ j, 0 ≤ a j) ∧ ∀ i, 0 < ∑ j, a j * A i j) ↔
    ∀ dual : I → ℝ, (∀ i, 0 ≤ dual i) → 0 < ∑ i, dual i → ∃ j, 0 < ∑ i, dual i * A i j := by
  classical
  constructor
  · rintro ⟨a, ha, hpos⟩ dual hdual hmass
    by_contra! hnone
    have hpartial : 0 < ∑ i, dual i * ∑ j, a j * A i j := by
      obtain ⟨i, hi⟩ : ∃ i, 0 < dual i := by
        by_contra! h
        exact (not_lt_of_ge (sum_nonpos fun i _ => h i)) hmass
      exact sum_pos' (fun i _ => mul_nonneg (hdual i) (hpos i).le)
        ⟨i, mem_univ i, mul_pos hi (hpos i)⟩
    have hswap : (∑ i, dual i * ∑ j, a j * A i j) = ∑ j, a j * ∑ i, dual i * A i j := by
      simp only [mul_sum]
      rw [sum_comm]
      exact sum_congr rfl fun j _ => sum_congr rfl fun i _ => by ring
    rw [hswap] at hpartial
    exact not_lt_of_ge (sum_nonpos fun j _ => mul_nonpos_of_nonneg_of_nonpos (ha j) (hnone j)) hpartial
  · intro hdual
    by_contra! hnone
    let P : Set (I → ℝ) := univ.pi (fun _ => Ioi 0)
    let N : Set (J → ℝ) := univ.pi (fun _ => Ici 0)
    let C := A.mulVecLin '' N
    have hP : Convex ℝ P := convex_pi fun _ _ => convex_Ioi _
    have hC : Convex ℝ C := (convex_pi fun _ _ => convex_Ici _).linear_image _
    have hopen : IsOpen P := by
      have he : P = ⋂ i : I, {x | (0 : ℝ) < x i} := by
        ext x
        simp [P]
      rw [he]
      exact isOpen_iInter_of_finite fun i => isOpen_lt continuous_const (continuous_apply i)
    have hdis : Disjoint P C := by
      refine disjoint_left.mpr ?_
      intro x hx hy
      obtain ⟨a, ha, rfl⟩ := hy
      have hnn (j : J) : 0 ≤ a j := ha j (mem_univ j)
      obtain ⟨i, hi⟩ := hnone a hnn
      have hpi : 0 < (A.mulVecLin a) i := hx i (mem_univ i)
      exact not_lt_of_ge hi (by simpa only [mulVecLin_apply, mulVec, dotProduct, mul_comm] using hpi)
    obtain ⟨f, k, hleft, hright⟩ := geometric_hahn_banach_open hP hopen hC hdis
    have hz : (0 : I → ℝ) ∈ C :=
      ⟨0, fun _ _ => le_rfl, map_zero A.mulVecLin⟩
    have hk₀ : k ≤ 0 := by simpa using hright 0 hz
    have hbelow (x : I → ℝ) (hx : ∀ i, 0 ≤ x i) : f x ≤ k := by
      let g (t : ℝ) : I → ℝ := fun i => x i + t
      have hg : Continuous g := continuous_pi fun _ => continuous_const.add continuous_id
      have ht : Tendsto (fun t => f (g t)) (𝓝[>] (0 : ℝ)) (𝓝 (f x)) := by
        have h₀ : g 0 = x := by ext i; simp [g]
        exact h₀ ▸ ((f.continuous.comp hg).continuousAt.tendsto.mono_left nhdsWithin_le_nhds)
      let _ : (𝓝[>] (0 : ℝ)).NeBot := nhdsWithin_Ioi_neBot le_rfl
      apply le_of_tendsto ht
      filter_upwards [self_mem_nhdsWithin (s := Ioi (0 : ℝ)) (a := (0 : ℝ))] with t ht
      exact (hleft (g t) (fun i _ => add_pos_of_nonneg_of_pos (hx i) ht)).le
    have hk : k = 0 := le_antisymm hk₀ (by simpa using hbelow 0 (fun _ => le_rfl))
    let dual i := -f (Pi.single i (1 : ℝ))
    have hnn (i : I) : 0 ≤ dual i := neg_nonneg.mpr
      ((hbelow _ (fun j => by simp [Pi.single_apply]; positivity)).trans hk₀)
    have hmass : 0 < ∑ i, dual i := by
      have hone := hleft (fun _ => 1) (fun _ _ => zero_lt_one)
      rw [continuousLinearMap_apply_as_sum, hk] at hone
      simp only [one_mul] at hone
      simpa only [dual, sum_neg_distrib] using neg_pos.mpr hone
    obtain ⟨j, hj⟩ := hdual dual hnn hmass
    have hcol : A.col j ∈ C := by
      refine ⟨Pi.single j 1, fun i _ => ?_, ?_⟩
      · simp [Pi.single_apply]
        positivity
      · rw [mulVecLin_apply, mulVec_single]
        simp
    have hre := hright _ hcol
    rw [hk, continuousLinearMap_apply_as_sum] at hre
    have hs : (∑ i, dual i * A i j) = -(∑ i, A i j * f (Pi.single i (1 : ℝ))) := by
      rw [← sum_neg_distrib]
      exact sum_congr rfl fun i _ => by dsimp [dual]; ring
    rw [hs] at hj
    exact (not_lt_of_ge hre) (neg_pos.mp hj)

example :
    ∀ dual : Fin 2 → ℝ, (∀ i, 0 ≤ dual i) → 0 < ∑ i, dual i →
      ∃ j, 0 < ∑ i, dual i * (!![2, -1; -1, 2] : Matrix (Fin 2) (Fin 2) ℝ) i j := by
  apply (exists_positive_phase_mixture_iff _).mp
  refine ⟨fun _ => 1, fun _ => zero_le_one, fun i => ?_⟩
  fin_cases i <;> norm_num [Fin.sum_univ_two]

example : ¬ ∃ a : Fin 2 → ℝ, (∀ j, 0 ≤ a j) ∧
    ∀ i, 0 < ∑ j, a j * (!![1, -1; -1, 1] : Matrix (Fin 2) (Fin 2) ℝ) i j := by
  intro h
  obtain ⟨j, hj⟩ := (exists_positive_phase_mixture_iff _).mp h (fun _ => 1)
    (fun _ => zero_le_one) (by norm_num)
  fin_cases j <;> norm_num [Fin.sum_univ_two] at hj

end Transformer.Grokking.AdamW
