module

public import Transformer.Grokking.AdamW.PeriodicMean
public import Mathlib.Dynamics.PeriodicPts.Lemmas
public import Mathlib.GroupTheory.OrderOfElement
public import Mathlib.Data.Fintype.Prod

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

/-- The product of two batch means at the same permutation repeat
uses only pairs, including when the two templates differ. -/
theorem cycleMean_batch_permutation_product {α ι κ : Type*}
    [Finite α] [Fintype ι] [Fintype κ] (σ : Equiv.Perm α) (g : α → ℝ)
    (left : ι → α) (right : κ → α) :
    cycleMean (orderOf σ) (fun k =>
      ((∑ a, g ((σ ^ k) (left a))) / Fintype.card ι) *
        ((∑ b, g ((σ ^ k) (right b))) / Fintype.card κ)) =
      (∑ a, ∑ b, shuffleOrbitMean (Prod.map σ σ) (fun x => g x.1 * g x.2) (left a, right b)) /
        (Fintype.card ι * (Fintype.card κ : ℝ)) := by
  let l (k : ℕ) (a : ι) := g ((σ ^ k) (left a))
  let r (k : ℕ) (b : κ) := g ((σ ^ k) (right b))
  let C := Fintype.card ι * (Fintype.card κ : ℝ)
  have he (k : ℕ) : ((∑ a, l k a) / Fintype.card ι) * ((∑ b, r k b) / Fintype.card κ) =
      (∑ a, ∑ b, l k a * r k b) / C := by
    rw [div_mul_div_comm, sum_mul]
    simp only [mul_sum, C]
  change cycleMean (orderOf σ) (fun k =>
    ((∑ a, l k a) / Fintype.card ι) * ((∑ b, r k b) / Fintype.card κ)) = _
  simp only [he, cycleMean]
  rw [← sum_div, div_div, sum_comm, mul_comm C, ← div_div, sum_div]
  congr 1
  refine sum_congr rfl fun a _ => ?_
  rw [sum_comm, sum_div]
  refine sum_congr rfl fun b _ => ?_
  simp only [l, r, perm_pow_apply]
  have hreturn : IsPeriodicPt (Prod.map σ σ) (orderOf σ) (left a, right b) := by
    change (Prod.map σ σ)^[orderOf σ] (left a, right b) = _
    rw [iterate_prodMap_same]
    exact Prod.ext (perm_returns σ (left a)) (perm_returns σ (right b))
  simpa only [cycleMean, iterate_prodMap_same] using shuffleOrbitMean_eq_of_return (Prod.map σ σ)
    (fun x => g x.1 * g x.2) (left a, right b) (orderOf_pos σ) hreturn

/-- Lagged products of squared batch means use orbits of fours of
positions. Both batches see the same repeat of the order permutation. -/
theorem cycleMean_batch_permutation_square_product {α ι κ : Type*}
    [Finite α] [Fintype ι] [Fintype κ] (σ : Equiv.Perm α) (g : α → ℝ)
    (left : ι → α) (right : κ → α) :
    let step := Prod.map (Prod.map σ σ) (Prod.map σ σ)
    let score (x : (α × α) × (α × α)) := (g x.1.1 * g x.1.2) * (g x.2.1 * g x.2.2)
    cycleMean (orderOf σ) (fun k =>
      ((∑ a, g ((σ ^ k) (left a))) / Fintype.card ι) ^ 2 *
        ((∑ b, g ((σ ^ k) (right b))) / Fintype.card κ) ^ 2) =
      (∑ x : (ι × ι) × (κ × κ),
        shuffleOrbitMean step score ((left x.1.1, left x.1.2), (right x.2.1, right x.2.2))) /
        ((Fintype.card ι : ℝ) ^ 2 * (Fintype.card κ : ℝ) ^ 2) := by
  let step := Prod.map (Prod.map σ σ) (Prod.map σ σ)
  let score (x : (α × α) × (α × α)) := (g x.1.1 * g x.1.2) * (g x.2.1 * g x.2.2)
  let lift (x : (ι × ι) × (κ × κ)) : (α × α) × (α × α) :=
    ((left x.1.1, left x.1.2), (right x.2.1, right x.2.2))
  let C := (Fintype.card ι : ℝ) ^ 2 * (Fintype.card κ : ℝ) ^ 2
  have hreturn (x : (ι × ι) × (κ × κ)) : IsPeriodicPt step (orderOf σ) (lift x) := by
    change step^[orderOf σ] (lift x) = lift x
    simp only [step, lift, iterate_prodMap_same, ← perm_pow_apply, pow_orderOf_eq_one, Equiv.Perm.one_apply]
  have hs (k : ℕ) :
      ((∑ a, g ((σ ^ k) (left a))) / Fintype.card ι) ^ 2 *
        ((∑ b, g ((σ ^ k) (right b))) / Fintype.card κ) ^ 2 =
      (∑ x : (ι × ι) × (κ × κ), score (step^[k] (lift x))) / C := by
    let l (a : ι) := g ((σ ^ k) (left a))
    let r (a : κ) := g ((σ ^ k) (right a))
    have hleft : (∑ a, l a) ^ 2 = ∑ x : ι × ι, l x.1 * l x.2 := by
      rw [pow_two, sum_mul, ← univ_product_univ, sum_product]
      simp only [mul_sum]
    have hright : (∑ a, r a) ^ 2 = ∑ x : κ × κ, r x.1 * r x.2 := by
      rw [pow_two, sum_mul, ← univ_product_univ, sum_product]
      simp only [mul_sum]
    change ((∑ a, l a) / Fintype.card ι) ^ 2 * ((∑ a, r a) / Fintype.card κ) ^ 2 = _
    rw [div_pow, div_pow, div_mul_div_comm, hleft, hright, sum_mul]
    simp only [mul_sum, ← univ_product_univ (α := ι × ι) (β := κ × κ), sum_product,
      step, lift, score, iterate_prodMap_same, ← perm_pow_apply, l, r, C]
  change _ = (∑ x, shuffleOrbitMean step score (lift x)) / C
  simp only [hs, cycleMean]
  rw [← sum_div, div_div, sum_comm, mul_comm C, ← div_div, sum_div]
  congr 1
  exact sum_congr rfl fun x _ =>
    shuffleOrbitMean_eq_of_return step score (lift x) (orderOf_pos σ) (hreturn x)

example := cycleMean_batch_permutation (1 : Equiv.Perm (Fin 2)) (fun _ => 1) (id : Fin 2 → Fin 2)

example := cycleMean_batch_permutation_sq (1 : Equiv.Perm (Fin 2)) (fun _ => 1) (id : Fin 2 → Fin 2)

example := cycleMean_batch_permutation_product (1 : Equiv.Perm (Fin 2)) (fun _ => 1)
  (id : Fin 2 → Fin 2) (fun _ : Fin 1 => 0)

example := cycleMean_batch_permutation_square_product (1 : Equiv.Perm (Fin 2)) (fun _ => 1)
  (id : Fin 2 → Fin 2) (fun _ : Fin 1 => 0)

end Transformer.Rotate90.Reference
