module

public import Transformer.Grokking.AdamW.PeriodicMean
public import Mathlib.Dynamics.PeriodicPts.Lemmas
public import Mathlib.GroupTheory.OrderOfElement

/-!
# Short orbit formulas for the batch input moments

Source: `review/flat_spectrum.md`, *Moment means from permutation orbits*.
One batch mean is a sum of row gradient evaluations. Its square is a
sum over pairs. Each term can average over its own orbit instead of
waiting for the return permutation of the entire order to repeat.
-/

@[expose] public section

namespace Transformer.Rotate90.Reference

open Finset Function Grokking.AdamW

/-- Mean of a function along one orbit of a position map. -/
noncomputable def shuffleOrbitMean {α : Type*} (step : α → α) (g : α → ℝ) (a : α) : ℝ :=
  cycleMean (minimalPeriod step a) (fun k => g (step^[k] a))

private theorem shuffleOrbitMean_eq_of_return {α : Type*} (step : α → α)
    (g : α → ℝ) (a : α) {n : ℕ} (hn : 0 < n) (hreturn : IsPeriodicPt step n a) :
    cycleMean n (fun k => g (step^[k] a)) = shuffleOrbitMean step g a :=
  cycleMean_eq_of_period_dvd (fun k => congrArg g (iterate_add_minimalPeriod_eq (n := k)))
    hreturn.minimalPeriod_dvd hn

private theorem iterate_prodMap_same {α : Type*} (step : α → α) (a b : α) (k : ℕ) :
    (Prod.map step step)^[k] (a, b) = (step^[k] a, step^[k] b) := by
  induction k with
  | zero => rfl
  | succ k ih => simp only [iterate_succ_apply', ih, Prod.map_apply]

private theorem perm_pow_apply {α : Type*} (σ : Equiv.Perm α) (k : ℕ) (a : α) :
    (σ ^ k) a = (⇑σ)^[k] a := by
  induction k with
  | zero => simp only [pow_zero, Equiv.Perm.one_apply, iterate_zero, id_eq]
  | succ k ih => rw [pow_succ', Equiv.Perm.mul_apply, ih, iterate_succ_apply']

private theorem perm_returns {α : Type*} [Finite α] (σ : Equiv.Perm α) (a : α) :
    IsPeriodicPt σ (orderOf σ) a := by
  change (⇑σ)^[orderOf σ] a = a
  rw [← perm_pow_apply, pow_orderOf_eq_one, Equiv.Perm.one_apply]

/-- The mean frozen gradient of one batch template averaged over an
order cycle uses individual position orbits. -/
theorem cycleMean_batch_permutation {α ι : Type*} [Finite α] [Fintype ι]
    (σ : Equiv.Perm α) (g : α → ℝ) (position : ι → α) :
    cycleMean (orderOf σ) (fun k => (∑ a, g ((σ ^ k) (position a))) / Fintype.card ι) =
      (∑ a, shuffleOrbitMean σ g (position a)) / Fintype.card ι := by
  simp_rw [perm_pow_apply]
  have h (a : ι) := shuffleOrbitMean_eq_of_return σ g (position a)
    (orderOf_pos σ) (perm_returns σ (position a))
  simp only [cycleMean] at h ⊢
  rw [← sum_div, div_div, sum_comm, mul_comm (Fintype.card ι : ℝ), ← div_div]
  congr 1
  rw [sum_div]
  simp only [h]

/-- The mean squared frozen batch gradient uses only orbits of pairs
of positions. Its cross terms retain the common permutation phase. -/
theorem cycleMean_batch_permutation_sq {α ι : Type*} [Finite α] [Fintype ι]
    (σ : Equiv.Perm α) (g : α → ℝ) (position : ι → α) :
    cycleMean (orderOf σ) (fun k => ((∑ a, g ((σ ^ k) (position a))) / Fintype.card ι) ^ 2) =
      (∑ a, ∑ b, shuffleOrbitMean (Prod.map σ σ) (fun x => g x.1 * g x.2)
        (position a, position b)) / (Fintype.card ι : ℝ) ^ 2 := by
  simp_rw [perm_pow_apply]
  have h (a b : ι) := shuffleOrbitMean_eq_of_return (Prod.map σ σ) (fun x => g x.1 * g x.2)
    (position a, position b) (orderOf_pos σ) (by
      change (Prod.map σ σ)^[orderOf σ] (position a, position b) = _
      rw [iterate_prodMap_same]
      exact Prod.ext (perm_returns σ (position a)) (perm_returns σ (position b)))
  simp only [iterate_prodMap_same] at h
  let f (k : ℕ) (a : ι) := g ((⇑σ)^[k] (position a))
  have he (k : ℕ) :
      ((∑ a, f k a) / Fintype.card ι) ^ 2 =
        (∑ a, ∑ b, f k a * f k b) / (Fintype.card ι : ℝ) ^ 2 := by
    rw [div_pow, pow_two (∑ a, f k a), sum_mul]
    simp only [mul_sum]
  change cycleMean (orderOf σ) (fun k => ((∑ a, f k a) / Fintype.card ι) ^ 2) = _
  simp only [cycleMean, he]
  rw [← sum_div, div_div, sum_comm, mul_comm ((Fintype.card ι : ℝ) ^ 2), ← div_div]
  congr 1
  rw [sum_div]
  refine sum_congr rfl fun a _ => ?_
  rw [sum_comm, sum_div]
  exact sum_congr rfl fun b _ => h a b

example := cycleMean_batch_permutation (1 : Equiv.Perm (Fin 2)) (fun _ => 1) (id : Fin 2 → Fin 2)

example := cycleMean_batch_permutation_sq (1 : Equiv.Perm (Fin 2)) (fun _ => 1) (id : Fin 2 → Fin 2)

end Transformer.Rotate90.Reference
