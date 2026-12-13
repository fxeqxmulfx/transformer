module

public import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-!
# The held-out certificate

Source: Field Notes, *Capri-Micro divides with Dirichlet clocks*, § *Does the answer stay right?*
(`experiments/rotate90_analytic/blog/src/dirichlet-clocks.ts`): "Suppose one hidden cell is
wrong, so some rival scores at least as high as the answer. Softmax then gives the rival at least
as much probability as the answer, so the answer gets at most 1/2, and that cell alone has a loss
of at least ln 2. Every other loss is positive. So the average over the 4,656 hidden cells is at
least ln 2 / 4,656 ≈ 1.49 × 10⁻⁴. Turned around: whenever the held-out loss is below
ln 2 / 4,656, every hidden answer is right."

The cross-entropy of scores `z` at the label `y` is `log Σ_q exp z_q − z_y`
(`crossEntropy`), the `−log` of the softmax probability of `y`
(`crossEntropy_eq_neg_log`). It is nonnegative (`crossEntropy_nonneg`), and at least `log 2` when
some other class scores at least as high as `y` (`log_two_le_crossEntropy`). So a mean loss below
`log 2 / N` over `N` cells leaves every cell with its label strictly ahead
(`forall_correct_of_mean_lt`); ties count as wrong. Nothing about the network enters.
-/

@[expose] public section

namespace Transformer.DirichletClocks

open Finset

variable {ι : Type*} [Fintype ι]

/-- The cross-entropy of the scores `z` at the label `y`: `log Σ_q exp z_q − z_y`. -/
noncomputable def crossEntropy (z : ι → ℝ) (y : ι) : ℝ :=
  Real.log (∑ q, Real.exp (z q)) - z y

lemma sum_exp_pos (z : ι → ℝ) (y : ι) : 0 < ∑ q, Real.exp (z q) :=
  Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨y, Finset.mem_univ y⟩

/-- The cross-entropy is `−log` of the softmax probability of the label. -/
theorem crossEntropy_eq_neg_log (z : ι → ℝ) (y : ι) :
    crossEntropy z y = -Real.log (Real.exp (z y) / ∑ q, Real.exp (z q)) := by
  rw [Real.log_div (Real.exp_pos _).ne' (sum_exp_pos z y).ne', Real.log_exp, crossEntropy]
  ring

lemma exp_le_sum_exp (z : ι → ℝ) (y : ι) : Real.exp (z y) ≤ ∑ q, Real.exp (z q) :=
  Finset.single_le_sum (fun q _ => (Real.exp_pos (z q)).le) (Finset.mem_univ y)

/-- The cross-entropy is nonnegative. -/
theorem crossEntropy_nonneg (z : ι → ℝ) (y : ι) : 0 ≤ crossEntropy z y := by
  rw [crossEntropy, sub_nonneg, ← Real.log_exp (z y)]
  exact Real.log_le_log (Real.exp_pos _) (exp_le_sum_exp z y)

/-- **A wrong cell costs at least `log 2`**: if a class `q ≠ y` scores at least as high as the label
`y`, the label's softmax probability is at most `1/2`. -/
theorem log_two_le_crossEntropy {z : ι → ℝ} {y q : ι} (hq : q ≠ y) (h : z y ≤ z q) :
    Real.log 2 ≤ crossEntropy z y := by
  classical
  have htwo : 2 * Real.exp (z y) ≤ ∑ r, Real.exp (z r) := by
    have hpair : Real.exp (z y) + Real.exp (z q) ≤ ∑ r, Real.exp (z r) := by
      rw [← Finset.sum_pair (f := fun r => Real.exp (z r)) hq.symm]
      exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _)
        (fun r _ _ => (Real.exp_pos (z r)).le)
    linarith [Real.exp_le_exp.mpr h]
  rw [crossEntropy, le_sub_iff_add_le, ← Real.log_exp (z y), ← Real.log_mul two_ne_zero
    (Real.exp_pos _).ne']
  exact Real.log_le_log (by positivity) htwo

example : Real.log 2 ≤ crossEntropy ![(0 : ℝ), 0] 0 :=
  log_two_le_crossEntropy (q := 1) (by decide) le_rfl

/-- **The held-out certificate**: if the mean cross-entropy over the cells `S` is below
`log 2 / |S|`, every cell of `S` scores its label strictly above every other class. -/
theorem forall_correct_of_mean_lt {κ : Type*} (S : Finset κ) (z : κ → ι → ℝ) (y : κ → ι)
    (h : (∑ c ∈ S, crossEntropy (z c) (y c)) / S.card < Real.log 2 / S.card) :
    ∀ c ∈ S, ∀ q, q ≠ y c → z c q < z c (y c) := by
  intro c hc q hq
  by_contra hle
  have hcard : (0 : ℝ) < S.card := by exact_mod_cast Finset.card_pos.mpr ⟨c, hc⟩
  have hsum : ∑ c ∈ S, crossEntropy (z c) (y c) < Real.log 2 :=
    (div_lt_div_iff_of_pos_right hcard).mp h
  have hone : crossEntropy (z c) (y c) ≤ ∑ c ∈ S, crossEntropy (z c) (y c) :=
    Finset.single_le_sum (fun c _ => crossEntropy_nonneg (z c) (y c)) hc
  have := log_two_le_crossEntropy hq (not_lt.mp hle)
  linarith

/-- The certificate on one cell whose label leads by 10: its loss `log (1 + e⁻¹⁰)` is below
`log 2`. -/
example : ∀ c ∈ ({()} : Finset Unit), ∀ q, q ≠ (0 : Fin 2) →
    (fun _ : Unit => ![(0 : ℝ), -10]) c q < (fun _ : Unit => ![(0 : ℝ), -10]) c 0 := by
  apply forall_correct_of_mean_lt
  simp only [Finset.sum_singleton, Finset.card_singleton, Nat.cast_one, div_one, crossEntropy,
    Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one, Real.exp_zero, sub_zero]
  exact Real.log_lt_log (by positivity) (by linarith [Real.exp_lt_one_iff.mpr (by norm_num : (-10 : ℝ) < 0)])

end Transformer.DirichletClocks
