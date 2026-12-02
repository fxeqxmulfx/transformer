module

public import Transformer.Rotate90.CapriMicro.DivisionMaskHall
public import Mathlib.Data.Fin.Tuple.Basic

/-!
# Disjoint matchings in the nonzero part of a division mask

Source: `review/flat_spectrum.md`, *Disjoint matchings on the two division splits*.
Groups of six on each side give a Hall test using pairs of vertices. The
certified degree and neighborhood bounds still pass the test after several
matchings have been removed.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset

/-- The columns adjacent to a numerator row. -/
def divisionMaskRowNeighbors (N : Fin 96 → Finset (Fin 96)) (a : Fin 96) :
    Finset (Fin 96) :=
  univ.filter fun b => a ∈ N b

/-- A set of more than sixteen vertices has a pair in the same group. -/
theorem divisionMask_exists_pair_in_group (group : Fin 96 → Fin 16) (S : Finset (Fin 96))
    (hS : 16 < S.card) : ∃ b ∈ S, ∃ c ∈ S, b ≠ c ∧ group b = group c := by
  by_contra! hn
  have hfiber (g : Fin 16) (_ : g ∈ (univ : Finset (Fin 16))) :
      (S.filter fun b => group b = g).card ≤ 1 := by
    apply card_le_one.mpr
    intro b hb c hc
    obtain ⟨hbS, hbG⟩ := mem_filter.mp hb
    obtain ⟨hcS, hcG⟩ := mem_filter.mp hc
    by_contra hne
    exact hn b hbS c hcS hne (hbG.trans hcG.symm)
  have h := card_le_mul_card_image_of_maps_to (f := group) (fun _ _ => mem_univ _) 1 hfiber
  simp only [card_univ, Fintype.card_fin, one_mul] at h
  omega

/-- With sixteen groups on each side, degree at least sixteen and pair
unions of size at least forty-eight suffice for Hall's condition. -/
theorem divisionMask_match_of_grouped_pairs (N : Fin 96 → Finset (Fin 96))
    (colGroup rowGroup : Fin 96 → Fin 16)
    (hcol : ∀ b, 16 ≤ (N b).card)
    (hrow : ∀ a, 16 ≤ (divisionMaskRowNeighbors N a).card)
    (hcolPair : ∀ b c, colGroup b = colGroup c → b ≠ c → 48 ≤ (N b ∪ N c).card)
    (hrowPair : ∀ a d, rowGroup a = rowGroup d → a ≠ d →
      48 ≤ (divisionMaskRowNeighbors N a ∪ divisionMaskRowNeighbors N d).card) :
    ∃ r : Fin 96 ↪ Fin 96, ∀ b, r b ∈ N b := by
  have hall (S : Finset (Fin 96)) : S.card ≤ (S.biUnion N).card := by
    by_contra! hHall
    let U := S.biUnion N
    let T : Finset (Fin 96) := Uᶜ
    change U.card < S.card at hHall
    have hbound := card_le_univ S
    rw [Fintype.card_fin] at hbound
    have hsum : U.card + T.card = 96 := by
      rw [show T = Uᶜ from rfl, card_compl, Fintype.card_fin]
      omega
    have hT (a : Fin 96) (ha : a ∈ T) : divisionMaskRowNeighbors N a ⊆ Sᶜ := by
      intro b hb
      rw [divisionMaskRowNeighbors, mem_filter] at hb
      exact mem_compl.mpr fun hbs => (mem_compl.mp ha) (mem_biUnion.mpr ⟨b, hbs, hb.2⟩)
    have hlargeS : 16 < S.card := by
      obtain ⟨b, hb⟩ := card_pos.mp (by omega : 0 < S.card)
      have hsub : N b ⊆ U := fun a ha => mem_biUnion.mpr ⟨b, hb, ha⟩
      have h := (hcol b).trans (card_le_card hsub)
      omega
    have hlargeT : 16 < T.card := by
      obtain ⟨a, ha⟩ := card_pos.mp (by omega : 0 < T.card)
      have h := (hrow a).trans (card_le_card (hT a ha))
      rw [card_compl, Fintype.card_fin] at h
      omega
    obtain ⟨b, hb, c, hc, hbc, hbg⟩ := divisionMask_exists_pair_in_group colGroup S hlargeS
    obtain ⟨a, ha, d, hd, had, hag⟩ := divisionMask_exists_pair_in_group rowGroup T hlargeT
    have hsub : N b ∪ N c ⊆ U :=
      union_subset (fun _ hx => mem_biUnion.mpr ⟨b, hb, hx⟩)
        (fun _ hx => mem_biUnion.mpr ⟨c, hc, hx⟩)
    have hleft := (hcolPair b c hbg hbc).trans (card_le_card hsub)
    have hright := (hrowPair a d hag had).trans
      (card_le_card (union_subset (hT a ha) (hT d hd)))
    rw [card_compl, Fintype.card_fin] at hright
    omega
  obtain ⟨r, hi, hm⟩ := (Finset.all_card_le_biUnion_card_iff_existsInjective' N).mp hall
  exact ⟨⟨r, hi⟩, hm⟩

example : ∃ r : Fin 96 ↪ Fin 96, ∀ b, r b ∈ (univ : Finset (Fin 96)) :=
  divisionMask_match_of_grouped_pairs (fun _ => univ) (fun _ => 0) (fun _ => 0)
    (fun _ => by simp) (fun _ => by simp [divisionMaskRowNeighbors])
    (fun _ _ _ _ => by simp) (fun _ _ _ _ => by simp [divisionMaskRowNeighbors])

private theorem card_pair_le_of_erase (s t u v : Finset (Fin 96)) :
    (s ∪ t).card ≤ ((s \ u) ∪ (t \ v)).card + (u.card + v.card) := by
  have hsubset : (s ∪ t) \ (u ∪ v) ⊆ (s \ u) ∪ (t \ v) := by
    intro a ha
    obtain ⟨hin, hout⟩ := mem_sdiff.mp ha
    rcases mem_union.mp hin with hs | ht
    · exact mem_union_left _ (mem_sdiff.mpr ⟨hs, fun hu => hout (mem_union_left _ hu)⟩)
    · exact mem_union_right _ (mem_sdiff.mpr ⟨ht, fun hv => hout (mem_union_right _ hv)⟩)
  have h : (s ∪ t).card ≤ ((s ∪ t) \ (u ∪ v)).card + (u ∪ v).card :=
    card_le_card_sdiff_add_card
  exact h.trans
    (Nat.add_le_add (card_le_card hsubset) (card_union_le _ _))

/-- Degree at least twenty-one and grouped pair unions of size at least
fifty-eight allow six successive disjoint matchings. -/
theorem divisionMask_six_disjoint_matchings (N : Fin 96 → Finset (Fin 96))
    (colGroup rowGroup : Fin 96 → Fin 16)
    (hcol : ∀ b, 21 ≤ (N b).card)
    (hrow : ∀ a, 21 ≤ (divisionMaskRowNeighbors N a).card)
    (hcolPair : ∀ b c, colGroup b = colGroup c → b ≠ c → 58 ≤ (N b ∪ N c).card)
    (hrowPair : ∀ a d, rowGroup a = rowGroup d → a ≠ d →
      58 ≤ (divisionMaskRowNeighbors N a ∪ divisionMaskRowNeighbors N d).card) :
    ∃ r : Fin 6 → (Fin 96 ↪ Fin 96), (∀ i b, r i b ∈ N b) ∧
      ∀ b, Function.Injective (fun i => r i b) := by
  suffices h : ∀ k ≤ 6, ∃ r : Fin k → (Fin 96 ↪ Fin 96),
      (∀ i b, r i b ∈ N b) ∧ ∀ b, Function.Injective (fun i => r i b) by exact h 6 le_rfl
  intro k
  induction k with
  | zero =>
    intro _
    exact ⟨fun i => i.elim0, fun i => i.elim0, fun _ i => i.elim0⟩
  | succ k ih =>
    intro hk
    obtain ⟨r, hr, hi⟩ := ih (by omega)
    let C (b : Fin 96) := univ.image fun i : Fin k => r i b
    let R (a : Fin 96) := univ.biUnion fun i : Fin k => univ.filter fun b => r i b = a
    let M (b : Fin 96) := N b \ C b
    have hC (b : Fin 96) : (C b).card ≤ k :=
      card_image_le.trans (by simp)
    have hR (a : Fin 96) : (R a).card ≤ k := by
      apply card_biUnion_le.trans
      calc
        _ ≤ ∑ _i : Fin k, 1 := by
          apply sum_le_sum
          intro i _
          exact card_le_one.mpr fun b hb c hc =>
            (r i).injective ((mem_filter.mp hb).2.trans (mem_filter.mp hc).2.symm)
        _ = k := by simp
    have hMR (a : Fin 96) :
        divisionMaskRowNeighbors M a = divisionMaskRowNeighbors N a \ R a := by
      ext b
      simp [divisionMaskRowNeighbors, M, C, R]
    have hMc (b : Fin 96) : 16 ≤ (M b).card := by
      have hd : (N b).card ≤ (M b).card + (C b).card := card_le_card_sdiff_add_card
      have h := (hcol b).trans hd
      have := hC b
      omega
    have hMr (a : Fin 96) : 16 ≤ (divisionMaskRowNeighbors M a).card := by
      rw [hMR]
      have hd : (divisionMaskRowNeighbors N a).card ≤
          (divisionMaskRowNeighbors N a \ R a).card + (R a).card := card_le_card_sdiff_add_card
      have h := (hrow a).trans hd
      have := hR a
      omega
    obtain ⟨next, hnext⟩ := divisionMask_match_of_grouped_pairs M colGroup rowGroup hMc hMr
      (fun b c hg hne => by
        have h := (hcolPair b c hg hne).trans (card_pair_le_of_erase (N b) (N c) (C b) (C c))
        change 58 ≤ (M b ∪ M c).card + ((C b).card + (C c).card) at h
        have := hC b
        have := hC c
        omega)
      (fun a d hg hne => by
        rw [hMR, hMR]
        have h := (hrowPair a d hg hne).trans
          (card_pair_le_of_erase (divisionMaskRowNeighbors N a) (divisionMaskRowNeighbors N d) (R a) (R d))
        have := hR a
        have := hR d
        omega)
    refine ⟨Fin.snoc r next, ?_, ?_⟩
    · intro i b
      refine Fin.lastCases ?_ (fun j => ?_) i
      · simpa only [Fin.snoc_last] using (mem_sdiff.mp (hnext b)).1
      · simpa only [Fin.snoc_castSucc] using hr j b
    · intro b i j
      have hn (i : Fin k) : r i b ≠ next b := by
        intro he
        exact (mem_sdiff.mp (hnext b)).2 (he ▸ mem_image_of_mem _ (mem_univ i))
      refine Fin.lastCases ?_ (fun i => ?_) i
      · refine Fin.lastCases (fun _ => rfl) (fun j hj => ?_) j
        simp only [Fin.snoc_last, Fin.snoc_castSucc] at hj
        exact (hn j hj.symm).elim
      · refine Fin.lastCases (fun he => ?_) (fun j he => ?_) j
        · simp only [Fin.snoc_last, Fin.snoc_castSucc] at he
          exact (hn i he).elim
        · simp only [Fin.snoc_castSucc] at he
          exact congrArg Fin.castSucc (hi b he)

example : ∃ r : Fin 6 → (Fin 96 ↪ Fin 96),
    (∀ i b, r i b ∈ (univ : Finset (Fin 96))) ∧ ∀ b, Function.Injective (fun i => r i b) :=
  divisionMask_six_disjoint_matchings (fun _ => univ) (fun _ => 0) (fun _ => 0)
    (fun _ => by simp) (fun _ => by simp [divisionMaskRowNeighbors])
    (fun _ _ _ _ => by simp) (fun _ _ _ _ => by simp [divisionMaskRowNeighbors])

end Transformer.Rotate90.CapriMicro
