import CapriNanoGrid.Discovery
import Mathlib.FieldTheory.Finite.Basic
import Transformer.Clusters.Section7_OnlyOneSpread

/-!
# Softmax damping of quotient residuals

Use the log-sum-exp monotonicity estimate from arXiv:2305.05465v6 §7 on
row-centered scores. Lift it to the part of the aligned logits orthogonal
to the common quotient profile, then bound the residual of a finite update.
-/

namespace Transformer.Grokking.FiniteRecovery.CapriNano

open Transformer.Rotate90.CapriMini
open scoped BigOperators

noncomputable section

variable {X C : Type*} [Fintype X] [Fintype C]

/-- The average inner product of the aligned residual with an update. -/
def residualPair (z d : X → C → ℝ) : ℝ :=
  (∑ x : X, ∑ c : C, (z x c - quotientMean z c) * d x c) / Fintype.card X

omit [Fintype C] in
private theorem sum_residual [Nonempty X] (z : X → C → ℝ) (c : C) :
    (∑ x : X, (z x c - quotientMean z c)) = 0 := by
  have hn : (Fintype.card X : ℝ) ≠ 0 := by
    exact_mod_cast (ne_of_gt (Fintype.card_pos (α := X)))
  rw [Finset.sum_sub_distrib]
  simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, quotientMean]
  field_simp
  ring

private theorem sum_residual_pair_column [Nonempty X] (z : X → C → ℝ) (a : C → ℝ) :
    (∑ x : X, ∑ c : C, (z x c - quotientMean z c) * a c) = 0 := by
  rw [Finset.sum_comm]
  simp_rw [← Finset.sum_mul, sum_residual, zero_mul, Finset.sum_const_zero]

/-- Only the residual increment contributes to the quadratic part. -/
theorem residualEnergy_step_eq [Nonempty X] (z d : X → C → ℝ) :
    residualEnergy (fun x c => z x c + d x c) =
      residualEnergy z + 2 * residualPair z d + residualEnergy d := by
  have hmean (c : C) : quotientMean (fun x c => z x c + d x c) c =
      quotientMean z c + quotientMean d c := by
    simp only [quotientMean, Finset.sum_add_distrib, add_div]
  have hcross :
      (∑ x : X, ∑ c : C, (z x c - quotientMean z c) *
        (d x c - quotientMean d c)) =
      ∑ x : X, ∑ c : C, (z x c - quotientMean z c) * d x c := by
    simp_rw [mul_sub, Finset.sum_sub_distrib]
    rw [sum_residual_pair_column, sub_zero]
  unfold residualEnergy residualPair
  simp_rw [hmean]
  have hsquare (x : X) (c : C) :
      (z x c + d x c - (quotientMean z c + quotientMean d c)) ^ 2 =
        (z x c - quotientMean z c) ^ 2 +
          2 * ((z x c - quotientMean z c) * (d x c - quotientMean d c)) +
          (d x c - quotientMean d c) ^ 2 := by ring
  simp_rw [hsquare, Finset.sum_add_distrib, ← Finset.mul_sum, hcross, add_div]
  ring

example := residualEnergy_step_eq (fun x c : Fin 2 => ((x.val + c.val) : ℝ))
  (fun x c : Fin 2 => ((x.val * c.val) : ℝ))

private theorem centered_softmax_pair_ge {n : ℕ} (a b : Fin (n + 1) → ℝ) {K : ℝ}
    (ha : ∀ i, |a i| ≤ K) (hb : ∀ i, |b i| ≤ K)
    (hcenter : (∑ i, (a i - b i)) = 0) :
    Real.exp (-(2 * K)) / ((n : ℝ) + 1) * (∑ i, (a i - b i) ^ 2) ≤
      ∑ i, (Perspective.softmaxWeight a i - Perspective.softmaxWeight b i) * (a i - b i) := by
  let w := Real.exp (-(2 * K)) / ((n : ℝ) + 1)
  let partition (v : Fin (n + 1) → ℝ) := ∑ i, Real.exp (v i)
  let shift := Real.log (partition a) - Real.log (partition b)
  have hp (v : Fin (n + 1) → ℝ) (i : Fin (n + 1)) :
      Real.exp (v i - Real.log (partition v)) = Perspective.softmaxWeight v i := by
    rw [Real.exp_sub, Real.exp_log (Perspective.softmaxPartition_pos (Nat.succ_pos n) v)]
    rfl
  have hpoint (i : Fin (n + 1)) :
      w * (a i - b i - shift) ^ 2 ≤
        (Perspective.softmaxWeight a i - Perspective.softmaxWeight b i) * (a i - b i - shift) := by
    have hmin : w ≤ min (Perspective.softmaxWeight a i) (Perspective.softmaxWeight b i) :=
      le_min (Clusters.exp_div_le_softmaxWeight a ha i) (Clusters.exp_div_le_softmaxWeight b hb i)
    have h := Clusters.min_exp_mul_sq_le
      (a i - Real.log (partition a)) (b i - Real.log (partition b))
    rw [hp, hp] at h
    have hshift : a i - Real.log (partition a) -
        (b i - Real.log (partition b)) = a i - b i - shift := by
      dsimp [shift]
      ring
    rw [hshift] at h
    exact (mul_le_mul_of_nonneg_right hmin (sq_nonneg _)).trans h
  have hsum := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => hpoint i
  rw [← Finset.mul_sum] at hsum
  have hprob : (∑ i, (Perspective.softmaxWeight a i - Perspective.softmaxWeight b i)) = 0 := by
    rw [Finset.sum_sub_distrib, Perspective.sum_softmaxWeight (Nat.succ_pos n),
      Perspective.sum_softmaxWeight (Nat.succ_pos n), sub_self]
  have hpair :
      (∑ i, (Perspective.softmaxWeight a i - Perspective.softmaxWeight b i) * (a i - b i - shift)) =
        ∑ i, (Perspective.softmaxWeight a i - Perspective.softmaxWeight b i) * (a i - b i) := by
    simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hprob, zero_mul, sub_zero]
  rw [hpair] at hsum
  have hsquare (i : Fin (n + 1)) : (a i - b i - shift) ^ 2 =
      (a i - b i) ^ 2 - (a i - b i) * (2 * shift) + shift ^ 2 := by ring
  simp_rw [hsquare, Finset.sum_add_distrib, Finset.sum_sub_distrib,
    ← Finset.sum_mul, hcenter, zero_mul, sub_zero] at hsum
  exact le_trans (mul_le_mul_of_nonneg_left
    (le_add_of_nonneg_right (Finset.sum_nonneg fun _ _ => sq_nonneg _)) (by positivity)) hsum

/-- Direct descent against the conditional softmax damps the centered
row-to-row quotient residual. The zero class is omitted from this softmax. -/
theorem conditional_softmax_damping [Nonempty X] {n : ℕ} (z : X → Fin (n + 1) → ℝ) {K : ℝ}
    (hbounded : ∀ x c, |z x c| ≤ K) (hcenter : ∀ x, (∑ c, z x c) = 0) :
    Real.exp (-(2 * K)) / ((n : ℝ) + 1) * residualEnergy z ≤
      residualPair z (fun x => Perspective.softmaxWeight (z x)) := by
  have hn : (0 : ℝ) < Fintype.card X := by exact_mod_cast (Fintype.card_pos (α := X))
  have hm (c : Fin (n + 1)) : |quotientMean z c| ≤ K := by
    unfold quotientMean
    rw [abs_div, abs_of_pos hn, div_le_iff₀ hn]
    calc
      _ ≤ ∑ x : X, |z x c| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _x : X, K := Finset.sum_le_sum fun x _ => hbounded x c
      _ = _ := by simp [mul_comm]
  have hmc : (∑ c, quotientMean z c) = 0 := by
    unfold quotientMean
    rw [← Finset.sum_div, Finset.sum_comm]
    simp_rw [hcenter, Finset.sum_const_zero, zero_div]
  have hrows := Finset.sum_le_sum fun x (_ : x ∈ Finset.univ) =>
    centered_softmax_pair_ge (z x) (quotientMean z) (hbounded x) hm
      (by rw [Finset.sum_sub_distrib, hcenter, hmc, sub_self])
  simp_rw [sub_mul, Finset.sum_sub_distrib] at hrows
  have hcol :
      (∑ x : X, ∑ c, Perspective.softmaxWeight (quotientMean z) c *
        (z x c - quotientMean z c)) = 0 := by
    simp_rw [mul_comm (Perspective.softmaxWeight _ _)]
    exact sum_residual_pair_column z _
  rw [← Finset.mul_sum, hcol, sub_zero] at hrows
  unfold residualEnergy residualPair
  rw [← mul_div_assoc]
  simp_rw [mul_comm (z _ _ - quotientMean _ _)]
  exact div_le_div_of_nonneg_right hrows hn.le

example : Real.exp 0 / ((1 : ℝ) + 1) * residualEnergy (fun _ _ : Fin 2 => (0 : ℝ)) ≤
    residualPair (fun _ _ : Fin 2 => (0 : ℝ))
      (fun _ => Perspective.softmaxWeight (fun _ : Fin 2 => 0)) := by
  simpa using conditional_softmax_damping (K := 0) (n := 1) (fun _ _ : Fin 2 => (0 : ℝ))
    (by simp) (by simp)

local instance : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- Enumerate the 96 nonzero relative classes for the conditional softmax. -/
def relativeLogits (s : RunState config) (ab : Units97 × Units97) (c : Fin 96) : ℝ :=
  alignedLogits s ab ((Fintype.equivFinOfCardEq (ZMod.card_units 97)).symm c)

/-- The permutation by the correct quotient preserves the class sum. -/
theorem relativeLogits_centered (s : RunState config) (ab : Units97 × Units97) :
    (∑ c, relativeLogits s ab c) = 0 := by
  let index : Units97 ≃ Fin 96 := Fintype.equivFinOfCardEq (ZMod.card_units 97)
  have hsum := index.symm.sum_comp (alignedLogits s ab)
  change (∑ c, alignedLogits s ab (index.symm c)) = 0
  rw [hsum]
  let token (u : Units97) : Fin 97 := ⟨(u : ZMod 97).val, ZMod.val_lt _⟩
  let logits (c : Units97) := Paired.logit s.weights (token ab.1) (token ab.2) (token c)
  change (∑ c : Units97, (logits ((ab.1 / ab.2) * c) - (∑ j, logits j) / 96)) = 0
  have hperm := Equiv.sum_comp (Equiv.mulLeft (ab.1 / ab.2)) logits
  change (∑ c : Units97, logits ((ab.1 / ab.2) * c)) = ∑ c, logits c at hperm
  rw [Finset.sum_sub_distrib, hperm]
  simp only [Finset.sum_const, Finset.card_univ, ZMod.card_units, nsmul_eq_mul]
  generalize (∑ j, logits j) = total
  norm_num
  ring

/-- The actual model's centered nonzero logits have the direct damping bound. -/
theorem capri_conditional_softmax_damping (s : RunState config) {K : ℝ}
    (hbounded : ∀ x c, |relativeLogits s x c| ≤ K) :
    Real.exp (-(2 * K)) / 96 * residualEnergy (relativeLogits s) ≤
      residualPair (relativeLogits s) (fun x => Perspective.softmaxWeight (relativeLogits s x)) := by
  have h := conditional_softmax_damping (n := 95) (relativeLogits s) hbounded (relativeLogits_centered s)
  have hcard : ((95 : ℕ) : ℝ) + 1 = 96 := by norm_num
  rwa [hcard] at h

example (s : RunState config) : ∃ μ : ℝ, 0 < μ ∧
    μ * residualEnergy (relativeLogits s) ≤
      residualPair (relativeLogits s) (fun x => Perspective.softmaxWeight (relativeLogits s x)) := by
  have bounded {A B : Type} [Fintype A] [Fintype B] (f : A → B → ℝ) (x : A) (c : B) :
      |f x c| ≤ ∑ y, ∑ j, |f y j| :=
    (Finset.single_le_sum (fun j _ => abs_nonneg (f x j)) (Finset.mem_univ c)).trans
      (Finset.single_le_sum (fun y _ => Finset.sum_nonneg fun j _ => abs_nonneg (f y j))
        (Finset.mem_univ x))
  exact ⟨_, by positivity, capri_conditional_softmax_damping s (bounded (relativeLogits s))⟩

/-- Transfer a logit-space damping estimate to an actual finite increment
using budgets for the signed transport error and quadratic residual. -/
theorem residualEnergy_step_of_damping [Nonempty X] (z d p : X → C → ℝ)
    {η μ β γ : ℝ} (hη : 0 ≤ η)
    (hdamp : μ * residualEnergy z ≤ residualPair z p)
    (htransport : residualPair z d + η * residualPair z p ≤ β * residualEnergy z)
    (hquadratic : residualEnergy d ≤ γ * residualEnergy z) :
    residualEnergy (fun x c => z x c + d x c) ≤
      (1 - 2 * η * μ + 2 * β + γ) * residualEnergy z := by
  rw [residualEnergy_step_eq]
  nlinarith only [mul_le_mul_of_nonneg_left hdamp hη, htransport, hquadratic]

example :
    let z : Fin 2 → Fin 1 → ℝ := fun x _ => if x = 0 then 1 else -1
    residualEnergy (fun x c => z x c + -(z x c) / 2) ≤
      (1 - 2 * (1 / 2 : ℝ) * 1 + 2 * 0 + 1 / 4) * residualEnergy z := by
  intro z
  apply residualEnergy_step_of_damping z (fun x c => -(z x c) / 2) z (by norm_num)
  all_goals norm_num [z, residualEnergy, residualPair, quotientMean, Fin.sum_univ_two]

end

end Transformer.Grokking.FiniteRecovery.CapriNano
