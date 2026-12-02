module

public import Transformer.Rotate90.CapriMicro.DivisionSeedMatchingFamily
public import Transformer.Rotate90.CapriMicro.DivisionMatchingLoss
public import Mathlib.Algebra.Order.Chebyshev

/-!
# Nuclear excess from six disjoint observed matchings

Source: `review/flat_spectrum.md`, *Disjoint matchings on the two division splits*.
One of the six matchings carries at most one sixth of the observed squared
row loss. Its phases therefore bound the best completion with a smaller
error term. The bound holds for every set of weights on either fixed split.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Filter
open scoped Topology

private theorem exists_matching_sq_le {observed : Finset (Token × Fin 96)}
    {r : Fin 6 → (Fin 96 ↪ Token)} (hseen : ∀ i b, (r i b, b) ∈ observed)
    (hdis : ∀ b, Function.Injective (fun i => r i b)) (f : Token × Fin 96 → ℝ) :
    ∃ i : Fin 6, (∑ b, f (r i b, b) ^ 2) ≤ (∑ c ∈ observed, f c ^ 2) / 6 := by
  let e : (Fin 6 × Fin 96) ↪ (Token × Fin 96) :=
    ⟨fun ib => (r ib.1 ib.2, ib.2), by
      rintro ⟨i, b⟩ ⟨j, c⟩ h
      have hbc : b = c := congrArg Prod.snd h
      subst c
      exact Prod.ext (hdis b (congrArg Prod.fst h)) rfl⟩
  have hsub : (univ : Finset (Fin 6 × Fin 96)).map e ⊆ observed := by
    intro c hc
    obtain ⟨⟨i, b⟩, _, rfl⟩ := mem_map.mp hc
    exact hseen i b
  have hsum : (∑ i : Fin 6, ∑ b : Fin 96, f (r i b, b) ^ 2) ≤ ∑ c ∈ observed, f c ^ 2 := by
    rw [← Fintype.sum_prod_type (fun ib : Fin 6 × Fin 96 => f (r ib.1 ib.2, ib.2) ^ 2)]
    change (∑ c, f (e c) ^ 2) ≤ _
    rw [← sum_map univ e (fun c => f c ^ 2)]
    exact sum_le_sum_of_subset_of_nonneg hsub fun c _ _ => sq_nonneg (f c)
  by_contra! h
  have hlt := sum_lt_sum_of_nonempty (s := (univ : Finset (Fin 6)))
    (f := fun _ => (∑ c ∈ observed, f c ^ 2) / 6)
    (g := fun i => ∑ b : Fin 96, f (r i b, b) ^ 2)
    ⟨0, mem_univ _⟩ (fun i _ => h i)
  simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, Nat.cast_ofNat] at hlt
  linarith only [hsum, hlt]

/-- The nuclear-excess estimate can use one sixth of the observed
squared loss in its completion term. The selected matching may depend
on the weights, and the resulting bound is uniform over completions. -/
theorem division_exists_matchingLossBound_le_of_six (w : Weights 8 16 4)
    (observed : Finset (Token × Fin 96)) (r : Fin 6 → (Fin 96 ↪ Token))
    (hseen : ∀ i b, (r i b, b) ∈ observed)
    (hdis : ∀ b, Function.Injective (fun i => r i b)) :
    ∃ i : Fin 6, divisionMatchingLossBound (r i) w ≤
      √(384 * divisionTotalSquaredRowLoss w) +
        √(64 * ∑ c ∈ observed, divisionRowLoss w c.1 c.2 ^ 2) := by
  obtain ⟨i, hs⟩ := exists_matching_sq_le hseen hdis
    (fun c => divisionRowLoss w c.1 c.2)
  refine ⟨i, ?_⟩
  unfold divisionMatchingLossBound
  refine add_le_add le_rfl (Real.le_sqrt_of_sq_le ?_)
  change (∑ b, divisionRowLoss w (r i b) b ^ 2) ≤
    (∑ c ∈ observed, divisionRowLoss w c.1 c.2 ^ 2) / 6 at hs
  have h := sq_sum_le_card_mul_sum_sq (s := (univ : Finset (Fin 96)))
    (f := fun b => divisionRowLoss w (r i b) b)
  simp only [card_univ, Fintype.card_fin, Nat.cast_ofNat] at h
  rw [mul_pow]
  linarith only [h, hs]

/-- A full-table squared loss below `1/800` at an exact seeded checkpoint
implies the strict unit spectral budgets and a positive native logit margin
on the source split. The weights, sampler and moments are those of that run. -/
theorem divisionStrictBounds_of_seeded_run_loss {seed : UInt32} (hseed : seed = 11 ∨ seed = 17)
    {t : ℕ} {s : DivisionAdamWState} (hs : divisionAdamWRun t seed = some s)
    (χ : MulChar (ZMod 97) ℂ) (hloss : divisionTotalSquaredRowLoss s.weights < 1 / 800) :
    s.weights ∈ divisionStrictBounds (divisionObserved s.table) χ := by
  let observed := divisionObserved s.table
  let w := s.weights
  obtain ⟨r, hr, hdis⟩ := divisionSeed_observed_six_matchings hseed (divisionAdamWRun_split hs)
  obtain ⟨i, hi⟩ := division_exists_matchingLossBound_le_of_six w observed r
    (fun j b => (hr j b).2) hdis
  have hobs : (∑ c ∈ observed, divisionRowLoss w c.1 c.2 ^ 2) ≤
      divisionTotalSquaredRowLoss w :=
    sum_le_sum_of_subset_of_nonneg (subset_univ _) fun c _ _ => sq_nonneg _
  have htotal : √(384 * divisionTotalSquaredRowLoss w) < 7 / 10 :=
    (Real.sqrt_lt' (by norm_num)).mpr (by linarith only [hloss])
  have hmatched : √(64 * ∑ c ∈ observed, divisionRowLoss w c.1 c.2 ^ 2) < 3 / 10 :=
    (Real.sqrt_lt' (by norm_num)).mpr (by linarith only [hobs, hloss])
  refine divisionStrictBounds_of_matchingLoss χ observed (r i)
    (fun b => (hr i b).1) (fun b => (hr i b).2) w ?_
  linarith only [hi, htotal, hmatched]

/-- The improved loss condition at update 2,000 puts all three division
criteria at a single limit of a positive native continuation. -/
theorem division_adamW_limit_of_seeded_endpoint_loss {seed : UInt32} (hseed : seed = 11 ∨ seed = 17)
    {s : DivisionAdamWState} (hs : divisionAdamWRun 2000 seed = some s)
    (hloss : divisionTotalSquaredRowLoss s.weights < 1 / 800) :
    ∃ (rate : ℕ → ℝ) (state : ℕ → DivisionAdamWState) (w : Weights 8 16 4)
      (χ : MulChar (ZMod 97) ℂ),
      (∀ t, 0 < rate t) ∧ Tendsto rate atTop (𝓝 0) ∧
      (∀ t, divisionAdamWContinuation rate t seed = some (state t)) ∧
      Tendsto (fun t => (state t).weights) atTop (𝓝 w) ∧
      Function.Injective χ ∧ χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I) ∧
      w ∈ divisionStrictBounds (divisionObserved (state 0).table) χ := by
  obtain ⟨χ, hχ, hfive⟩ := exists_divisionCharacter
  have hmem := divisionStrictBounds_of_seeded_run_loss hseed hs χ hloss
  obtain ⟨amplitude, state, w, hrun, htable, hr, hz, hl, hw⟩ :=
    division_adamW_limit_mem_of_open (isOpen_divisionStrictBounds _ χ) hs hmem
  have hobs := congrArg divisionObserved (htable 0)
  exact ⟨fun t => amplitude * (1 / 2 : ℝ) ^ t, state, w, χ,
    hr, hz, hrun, hl, hχ, hfive, hobs.symm ▸ hw⟩

example {s : DivisionAdamWState} (hs : divisionAdamWRun 2000 17 = some s)
    (hloss : divisionTotalSquaredRowLoss s.weights < 1 / 800) :=
  division_adamW_limit_of_seeded_endpoint_loss (Or.inr rfl) hs hloss

end Transformer.Rotate90.CapriMicro
