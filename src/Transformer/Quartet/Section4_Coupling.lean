module

public import Transformer.Quartet.Section4_Regrouping
public import Mathlib.Algebra.BigOperators.Expect
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic

/-!
# Coupling the groups of a backward operand

Quartet II (arXiv:2601.22813v2), §3.3, Algorithm 1, and §4. Fix the inputs,
rotation, and group layout. The alternative encoder draws a pool of legal
words for each group. It permutes the slots separately for every group,
then draws one uniform slot per operand row. This preserves the individual
word laws while permitting cancellation across the contraction dimension.

Both pools may influence the matchings. Conditional on the pools, independent
row slots give the product of pool means. The two pools were generated
independently, and averaging them recovers the input product. A minimum-cost
matching can only decrease the average squared loss relative to assigning
the next group's slot independently.
-/

@[expose] public section

namespace Transformer.Quartet.Coupling

open scoped BigOperators
open MeasureTheory

variable {I J A B D : Type*} [Fintype I] [Fintype J] [Fintype A] [Fintype B] [Fintype D]

/-- The implementation draws one uniform jitter per group and samples the
original inverse CDF at `(u + j)/n`. Averaging any interval-integrable
observable of these slots gives exactly its original expectation on [0,1].
This only uses the marginal distribution of the jitter within one group. -/
theorem stratified_mean (n : ℕ) (hn : 0 < n) (f : ℝ → ℝ)
    (hf : IntervalIntegrable f volume 0 1) :
    (∑ j ∈ Finset.range n, ∫ u in (0:ℝ)..1, f ((u+j)/n)) / n = ∫ u in (0:ℝ)..1, f u := by
  have pos : 0 < (n : ℝ) := by exact_mod_cast hn
  let edge (j : ℕ) := (j : ℝ) / n
  have inside (j : ℕ) (hj : j ≤ n) : edge j ∈ Set.Icc 0 1 := by
    exact ⟨div_nonneg (by positivity) pos.le, (div_le_iff₀ pos).2 (by simpa using
      (show (j : ℝ) ≤ n by exact_mod_cast hj))⟩
  have piece (j : ℕ) : (∫ u in (0:ℝ)..1, f ((u+j)/n)) / n =
      ∫ u in edge j..edge (j+1), f u := by
    simp_rw [add_div]
    rw [div_eq_inv_mul, ← smul_eq_mul, intervalIntegral.inv_smul_integral_comp_div_add]
    congr 1 <;> simp [edge, add_div, add_comm]
  rw [Finset.sum_div]
  simp_rw [piece]
  have join := intervalIntegral.sum_integral_adjacent_intervals (a := edge) (n := n)
    (fun j hj => hf.mono_set (by
      rw [Set.uIcc_of_le zero_le_one]
      exact Set.uIcc_subset_Icc (inside j hj.le) (inside (j+1) hj)))
  simpa [edge, ne_of_gt pos] using join

example : 0 < (8 : ℕ) ∧ IntervalIntegrable (fun _ => (1 : ℝ)) volume 0 1 :=
  ⟨by decide, intervalIntegrable_const⟩

/-- A uniform slot sees exactly the same §3.1 word law after relabeling.
Taking the observable to be a coordinate, its squared error, or a word
indicator preserves its mean, MSE, or probability respectively. -/
theorem slot_observable {W : Type*} (σ : Equiv.Perm I) (v : I → W) (f : W → ℝ) :
    (𝔼 i, f (v (σ i))) = 𝔼 i, f (v i) :=
  Fintype.expect_equiv σ _ _ fun _ => rfl

/-- Summed coordinate MSE is invariant. In particular, a product against
an exactly encoded identity matrix cannot gain from coordinating slots. -/
theorem coordinate_loss (e : D → I → ℝ) (σ : D → Equiv.Perm I) :
    (𝔼 i, ∑ d, (e d (σ d i))^2) = ∑ d, 𝔼 i, (e d i)^2 := by
  rw [Finset.expect_sum_comm]
  exact Finset.sum_congr rfl fun d _ => slot_observable (σ d) (e d) (fun x => x^2)

/-- For fixed pools, the independent §4 operand slots give the product of
coordinate means under any choice of matching on either side. -/
theorem slot_product (σ : Equiv.Perm I) (τ : Equiv.Perm J) (x : I → ℝ) (z : J → ℝ) :
    (𝔼 i, 𝔼 j, x (σ i) * z (τ j)) = (𝔼 i, x i) * (𝔼 j, z j) := by
  rw [← Fintype.expect_mul_expect]
  exact congrArg₂ (· * ·) (slot_observable σ x id) (slot_observable τ z id)

/-- Even when the two matchings use *both* pools, averaging independent pool
draws (weights `p a * q b`) and independent final slots gives the product
of the original marginal means. This applies separately to every coordinate. -/
theorem pool_product (p : A → ℝ) (q : B → ℝ) (v : A → I → ℝ) (w : B → J → ℝ)
    (σ : A → B → Equiv.Perm I) (τ : A → B → Equiv.Perm J) :
    (∑ a, ∑ b, (p a * q b) * (𝔼 i, 𝔼 j, v a (σ a b i) * w b (τ a b j))) =
      (∑ a, p a * (𝔼 i, v a i)) * (∑ b, q b * (𝔼 j, w b j)) := by
  simp_rw [slot_product]
  rw [Finset.sum_mul_sum]
  exact Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => by ring

/-- A whole §4 matrix entry contracts its true input coordinates when
the marginal pools recover each input. Columns in the same group can use
the same slot relabeling. Apply to every row pair after the common RHT and
regrouping, whose exact contraction is `Regrouping.regroup_dot`. -/
theorem backward_entry (x z : D → ℝ) (p : A → ℝ) (q : B → ℝ)
    (v : D → A → I → ℝ) (w : D → B → J → ℝ)
    (σ : D → A → B → Equiv.Perm I) (τ : D → A → B → Equiv.Perm J)
    (hx : ∀ d, ∑ a, p a * (𝔼 i, v d a i) = x d)
    (hz : ∀ d, ∑ b, q b * (𝔼 j, w d b j) = z d) :
    (∑ d, ∑ a, ∑ b, (p a * q b) *
      (𝔼 i, 𝔼 j, v d a (σ d a b i) * w d b (τ d a b j))) = ∑ d, x d * z d := by
  exact Finset.sum_congr rfl fun d _ => by
    rw [pool_product, hx, hz]

/-- Constant one-word pools realize both marginal-mean hypotheses. -/
example (x : D → ℝ) : ∀ d, ∑ _a : Fin 1, (1 : ℝ) * (𝔼 _i : Fin 1, x d) = x d := by
  simp

/-- A best bijection costs at most independent uniform indices. Averaging
the cost over all cyclic shifts visits every possible partner for each
slot. This applies to any real assignment cost, including the projected
squared error after adjoining another NVFP4 group. -/
theorem best_matching [AddGroup I] (c : I → I → ℝ) :
    ∃ σ : Equiv.Perm I, (∀ τ : Equiv.Perm I, (𝔼 i, c i (σ i)) ≤ 𝔼 i, c i (τ i)) ∧
      (𝔼 i, c i (σ i)) ≤ 𝔼 i, 𝔼 j, c i j := by
  classical
  let cost (σ : Equiv.Perm I) := 𝔼 i, c i (σ i)
  obtain ⟨σ, -, hσ⟩ := Finset.exists_min_image Finset.univ cost Finset.univ_nonempty
  refine ⟨σ, fun τ => hσ τ (Finset.mem_univ _), ?_⟩
  have shifts : (𝔼 s, 𝔼 i, c i (i+s)) = 𝔼 i, 𝔼 j, c i j := by
    rw [Finset.expect_comm]
    exact Finset.expect_congr rfl fun i _ =>
      Fintype.expect_equiv (Equiv.addLeft i) _ _ fun _ => rfl
  rw [← shifts]
  exact Finset.le_expect Finset.univ_nonempty fun s _ => hσ (Equiv.addRight s) (Finset.mem_univ _)

/-- With the other groups fixed, a squared contraction residual has one
matching-dependent term, twice the inner product of the accumulated residual
and the new block contribution. The other two terms depend only on the two
marginals. This is the cost used by the finite assignment solver. -/
theorem matching_loss (r w : I → D → ℝ) (σ : Equiv.Perm I) :
    (∑ i, ∑ d, (r i d + w (σ i) d)^2) =
      (∑ i, ∑ d, (r i d)^2) + (∑ i, ∑ d, (w i d)^2) + 2 * ∑ i, ∑ d, r i d * w (σ i) d := by
  have expand (i : I) (d : D) : (r i d + w (σ i) d)^2 =
      (r i d)^2 + (w (σ i) d)^2 + 2 * (r i d * w (σ i) d) := by ring
  simp_rw [expand, Finset.sum_add_distrib, ← Finset.mul_sum]
  rw [Equiv.sum_comp σ (fun i => ∑ d, (w i d)^2)]

/-- A group with one nonzero lane can round 3/4 to 1/2 or 1 at scale one.
A pair of such groups against an exact unit operand has squared-error
expectation 1/8 with independent slots and zero with opposite slots. -/
theorem two_group_witness :
    let v : Bool → ℝ := fun b => if b then 1 else 1/2
    (∀ b, v b ∈ fp4) ∧ (𝔼 i, v i) = 3/4 ∧
    (𝔼 i, 𝔼 j, (v i + v j - 3/2)^2) = 1/8 ∧ (𝔼 i, (v i + v (!i) - 3/2)^2) = 0 := by
  dsimp only
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro b
    cases b <;> norm_num [fp4]
  all_goals norm_num [Finset.expect_eq_sum_div_card, Fintype.sum_bool]

end Transformer.Quartet.Coupling
