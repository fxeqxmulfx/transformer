module

public import Transformer.Rotate90.CapriMicro.DivisionMaskPairHall
public import Transformer.Grokking.FlatSpectrum.Gale

/-!
# Weighted cuts on the observed division block

Source: `review/flat_spectrum.md`, *Weighted rank-one references on the two division splits*.
Minimum degree handles small sides of a cut. Large sides contain a
grouped pair, so the two pair-union bounds handle their masses. This
allows nonconstant row and column masses on the observed edges.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset Grokking.FlatSpectrum

private theorem sum_mass_le_of_card {α β : Fin 96 → ℝ} {R U : Finset (Fin 96)} {m : ℝ}
    (hm : 0 ≤ m) (hα : ∀ i, α i ≤ 6 * m / 5) (hβ : ∀ j, 4 * m / 5 ≤ β j)
    (hcard : 3 * R.card ≤ 2 * U.card) : ∑ i ∈ R, α i ≤ ∑ j ∈ U, β j := by
  have hc : (3 : ℝ) * R.card ≤ 2 * U.card := by exact_mod_cast hcard
  calc
    _ ≤ ∑ _ ∈ R, 6 * m / 5 := sum_le_sum fun i _ => hα i
    _ = (R.card : ℝ) * (6 * m / 5) := by rw [sum_const, nsmul_eq_mul]
    _ ≤ (U.card : ℝ) * (4 * m / 5) := by
      have h := mul_le_mul_of_nonneg_right hc (show 0 ≤ 2 * m / 5 by positivity)
      nlinarith only [h]
    _ = ∑ _ ∈ U, 4 * m / 5 := by rw [sum_const, nsmul_eq_mul]
    _ ≤ _ := sum_le_sum fun j _ => hβ j

/-- With the verified degree and grouped-pair bounds, any equal-total
marginals within twenty percent of a common mass have a supported plan. -/
theorem divisionMask_transport_of_grouped_pairs (N : Fin 96 → Finset (Fin 96))
    (colGroup rowGroup : Fin 96 → Fin 16)
    (hcol : ∀ b, 32 ≤ (N b).card)
    (hrow : ∀ a, 32 ≤ (divisionMaskRowNeighbors N a).card)
    (hcolPair : ∀ b c, colGroup b = colGroup c → b ≠ c → 58 ≤ (N b ∪ N c).card)
    (hrowPair : ∀ a d, rowGroup a = rowGroup d → a ≠ d →
      58 ≤ (divisionMaskRowNeighbors N a ∪ divisionMaskRowNeighbors N d).card)
    (α β : Fin 96 → ℝ) {m : ℝ} (hm : 0 ≤ m)
    (hα : ∀ a, 4 * m / 5 ≤ α a ∧ α a ≤ 6 * m / 5)
    (hβ : ∀ b, 4 * m / 5 ≤ β b ∧ β b ≤ 6 * m / 5)
    (hsum : ∑ a, α a = ∑ b, β b) :
    ∃ T, IsTransportPlan {c : Fin 96 × Fin 96 | c.1 ∈ N c.2} α β T := by
  let Ω : Set (Fin 96 × Fin 96) := {c | c.1 ∈ N c.2}
  have hlower : 0 ≤ 4 * m / 5 := by positivity
  have ha (a : Fin 96) := hlower.trans (hα a).1
  have hb (b : Fin 96) := hlower.trans (hβ b).1
  change ∃ T, IsTransportPlan Ω α β T
  refine (exists_isTransportPlan_iff ha hb).2 ⟨hsum, ?_⟩
  intro R
  let U := nbhd Ω R
  let B : Finset (Fin 96) := Uᶜ
  change (∑ a ∈ R, α a) ≤ ∑ b ∈ U, β b
  have hrows (a : Fin 96) (haR : a ∈ R) : divisionMaskRowNeighbors N a ⊆ U :=
    fun b hbR => mem_nbhd.mpr ⟨a, haR, (mem_filter.mp hbR).2⟩
  have hcols (b : Fin 96) (hbB : b ∈ B) : N b ⊆ Rᶜ := by
    intro a haN
    exact mem_compl.mpr fun haR => (mem_compl.mp hbB) (mem_nbhd.mpr ⟨a, haR, haN⟩)
  have hcompl (hc : (∑ b ∈ B, β b) ≤ ∑ a ∈ Rᶜ, α a) :
      (∑ a ∈ R, α a) ≤ ∑ b ∈ U, β b := by
    have hU : (∑ b ∈ B, β b) + (∑ b ∈ U, β b) = ∑ b, β b := sum_compl_add_sum U β
    linarith only [sum_compl_add_sum R α, hU, hsum, hc]
  rcases R.eq_empty_or_nonempty with hR | hR
  · simpa only [hR, sum_empty] using (sum_nonneg (s := U) (fun b _ => hb b))
  by_cases hsmall : R.card ≤ 16
  · obtain ⟨a, haR⟩ := hR
    have hU := (hrow a).trans (card_le_card (hrows a haR))
    exact sum_mass_le_of_card hm (fun a => (hα a).2) (fun b => (hβ b).1) (by omega)
  rcases B.eq_empty_or_nonempty with hB | hB
  · apply hcompl
    rw [hB, sum_empty]
    exact sum_nonneg fun a _ => ha a
  by_cases hBsmall : B.card ≤ 16
  · obtain ⟨b, hbB⟩ := hB
    have hRc := (hcol b).trans (card_le_card (hcols b hbB))
    exact hcompl (sum_mass_le_of_card hm (fun b => (hβ b).2) (fun a => (hα a).1) (by omega))
  · obtain ⟨a, haR, d, hdR, had, hadg⟩ := divisionMask_exists_pair_in_group rowGroup R
      (lt_of_not_ge hsmall)
    obtain ⟨b, hbB, c, hcB, hbc, hbcg⟩ := divisionMask_exists_pair_in_group colGroup B
      (lt_of_not_ge hBsmall)
    have hU := (hrowPair a d hadg had).trans (card_le_card (union_subset (hrows a haR) (hrows d hdR)))
    have hRc := (hcolPair b c hbcg hbc).trans (card_le_card (union_subset (hcols b hbB) (hcols c hcB)))
    rw [card_compl, Fintype.card_fin] at hRc
    exact sum_mass_le_of_card hm (fun a => (hα a).2) (fun b => (hβ b).1) (by omega)

example : ∃ T, IsTransportPlan {c : Fin 96 × Fin 96 | c.1 ∈ (univ : Finset (Fin 96))}
    (fun _ => 1) (fun _ => 1) T :=
  divisionMask_transport_of_grouped_pairs (fun _ => univ) (fun _ => 0) (fun _ => 0)
    (fun _ => by simp) (fun _ => by simp [divisionMaskRowNeighbors])
    (fun _ _ _ _ => by simp) (fun _ _ _ _ => by simp [divisionMaskRowNeighbors])
    _ _ (m := 1) (by norm_num) (fun _ => by norm_num) (fun _ => by norm_num) rfl

end Transformer.Rotate90.CapriMicro
