module

public import Mathlib.Combinatorics.Hall.Finite
public import Mathlib.Algebra.Order.BigOperators.Group.Finset

/-!
# A grouped Hall criterion for the division mask

Source: `review/flat_spectrum.md`, *Theorem G for moduli one*. For the
96-by-96 unit block, the degree bounds handle small and large subsets.
A set of more than 32 columns has three in some group of a partition
into 16 groups. A large union of neighbors for these triples handles
all intermediate subsets.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset

/-- Distinct representatives of the columns exist if both sides have
degree at least 32 and any three columns in one group have a union of
at least 64 neighbors. -/
theorem divisionMask_match_of_grouped_triples (N : Fin 96 → Finset (Fin 96))
    (group : Fin 96 → Fin 16) (hcol : ∀ b, 32 ≤ (N b).card)
    (hrow : ∀ a, 32 ≤ (univ.filter fun b => a ∈ N b).card)
    (htriple : ∀ b c d, group b = group c → group b = group d →
      b ≠ c → b ≠ d → c ≠ d → 64 ≤ (N b ∪ N c ∪ N d).card) :
    ∃ r : Fin 96 ↪ Fin 96, ∀ b, r b ∈ N b := by
  have hall (S : Finset (Fin 96)) : S.card ≤ (S.biUnion N).card := by
    by_cases hs : S.card ≤ 32
    · by_cases he : S = ∅
      · simp [he]
      obtain ⟨b, hb⟩ := ne_empty_iff_nonempty.mp he
      have hsub : N b ⊆ S.biUnion N := fun a ha => mem_biUnion.mpr ⟨b, hb, ha⟩
      exact hs.trans ((hcol b).trans (card_le_card hsub))
    · by_cases hlarge : 64 < S.card
      · have hfull : S.biUnion N = univ := by
          apply eq_univ_of_forall
          intro a
          by_contra ha
          have hsub : (univ.filter fun b => a ∈ N b) ⊆ Sᶜ := by
            intro b hb
            rw [mem_compl]
            intro hbs
            exact ha (mem_biUnion.mpr ⟨b, hbs, (mem_filter.mp hb).2⟩)
          have hd := (hrow a).trans (card_le_card hsub)
          rw [card_compl, Fintype.card_fin] at hd
          omega
        rw [hfull, card_univ]
        exact card_le_univ S
      · by_contra hn
        have hfiber (g : Fin 16) (_ : g ∈ (univ : Finset (Fin 16))) :
            (S.filter fun b => group b = g).card ≤ 2 := by
          apply le_of_not_gt
          intro hc
          obtain ⟨b, hb, c, hc', d, hd, hbc, hbd, hcd⟩ := two_lt_card.mp hc
          obtain ⟨hbS, hbG⟩ := mem_filter.mp hb
          obtain ⟨hcS, hcG⟩ := mem_filter.mp hc'
          obtain ⟨hdS, hdG⟩ := mem_filter.mp hd
          have hsub : N b ∪ N c ∪ N d ⊆ S.biUnion N := by
            intro a ha
            rcases mem_union.mp ha with habc | had
            · rcases mem_union.mp habc with hab | hac
              · exact mem_biUnion.mpr ⟨b, hbS, hab⟩
              · exact mem_biUnion.mpr ⟨c, hcS, hac⟩
            · exact mem_biUnion.mpr ⟨d, hdS, had⟩
          have hd := (htriple b c d (hbG.trans hcG.symm) (hbG.trans hdG.symm) hbc hbd hcd).trans
            (card_le_card hsub)
          omega
        have h := card_le_mul_card_image_of_maps_to (f := group) (fun _ _ => mem_univ _) 2 hfiber
        rw [card_univ, Fintype.card_fin] at h
        omega
  obtain ⟨r, hi, hm⟩ := (Finset.all_card_le_biUnion_card_iff_existsInjective' N).mp hall
  exact ⟨⟨r, hi⟩, hm⟩

example : ∃ r : Fin 96 ↪ Fin 96, ∀ b, r b ∈ (univ : Finset (Fin 96)) :=
  divisionMask_match_of_grouped_triples (fun _ => univ) (fun _ => 0)
    (fun _ => by simp) (fun _ => by simp)
    (fun _ _ _ _ _ _ _ _ => by simp)

end Transformer.Rotate90.CapriMicro
