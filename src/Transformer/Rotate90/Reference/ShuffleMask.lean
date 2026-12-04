module

public import Transformer.Rotate90.Reference.ShuffleTrace

/-!
# Pull a position mask back through a shuffle

Source: the seed split of `Reference.FirstHit` and the fixed table in
`review/flat_spectrum.md`, *Minibatch AdamW on the same split*. To find
the selected original slots, swap the selection bits in reverse order.
Only one bit per slot is needed.
-/

@[expose] public section

namespace Transformer.Rotate90.Reference

/-- Swap two positions of a bit mask. Equal bits leave the mask alone. -/
def swapMaskBits (a b mask : ℕ) : ℕ :=
  if mask.testBit a = mask.testBit b then mask else mask ^^^ (1 <<< a) ^^^ (1 <<< b)

private theorem testBit_swapMaskBits (a b mask i : ℕ) :
    (swapMaskBits a b mask).testBit i =
      mask.testBit (if i = a then b else if i = b then a else i) := by
  unfold swapMaskBits
  simp only [Nat.one_shiftLeft]
  by_cases hab : a = b
  · subst b
    by_cases hi : i = a
    · subst i; simp
    · simp [hi]
  · by_cases hi : i = a
    · subst i
      cases ha : mask.testBit a <;> cases hb : mask.testBit b <;>
        simp [ha, hb, Nat.testBit_xor, Ne.symm hab]
    · by_cases hj : i = b
      · subst i
        cases ha : mask.testBit a <;> cases hb : mask.testBit b <;>
          simp [ha, hb, Nat.testBit_xor, hab, hi]
      · have ha : a ≠ i := Ne.symm hi
        have hb : b ≠ i := Ne.symm hj
        split_ifs <;> simp [Nat.testBit_xor, ha, hb]

private theorem swapPosition_involution {n : ℕ} (s : Fin n × Fin n) (i : Fin n) :
    swapPosition s (swapPosition s i) = i := by
  obtain ⟨a, b⟩ := s
  by_cases hab : a = b
  · subst b
    have ha (j : Fin n) : swapPosition (a, a) j = j := by
      by_cases h : j = a <;> simp [swapPosition, h]
    simp only [ha]
  · by_cases ha : i = a
    · subst i; simp [swapPosition, Ne.symm hab]
    · by_cases hb : i = b
      · subst i; simp [swapPosition, Ne.symm hab]
      · simp [swapPosition, ha, hb]

/-- The selected original slots after all swaps of a trace. -/
def pullShuffleMask {n : ℕ} (swaps : List (Fin n × Fin n)) (mask : ℕ) : ℕ :=
  swaps.foldr (fun s => swapMaskBits s.1.val s.2.val) mask

private theorem testBit_pullShuffleMask {n : ℕ} (l : List (Fin n × Fin n))
    (mask : ℕ) (i : Fin n) :
    (pullShuffleMask l mask).testBit i.val =
      mask.testBit (l.foldl (fun j s => swapPosition s j) i).val := by
  induction l generalizing i with
  | nil => rfl
  | cons s l ih =>
    change (swapMaskBits s.1.val s.2.val (pullShuffleMask l mask)).testBit i.val = _
    rw [testBit_swapMaskBits]
    have h : (if i.val = s.1.val then s.2.val else if i.val = s.2.val then s.1.val else i.val) =
        (swapPosition s i).val := by
      by_cases ha : i = s.1
      · rw [ite_eq_left (congrArg Fin.val ha), swapPosition, ite_eq_left ha]
      · have hva : i.val ≠ s.1.val := fun h => ha (Fin.ext h)
        rw [ite_eq_right hva, swapPosition, ite_eq_right ha]
        by_cases hb : i = s.2
        · rw [ite_eq_left (congrArg Fin.val hb), ite_eq_left hb]
        · have hvb : i.val ≠ s.2.val := fun h => hb (Fin.ext h)
          rw [ite_eq_right hvb, ite_eq_right hb]
    rw [h]
    exact ih (swapPosition s i)

private theorem foldr_swapPosition_inverse {n : ℕ} (l : List (Fin n × Fin n)) (i : Fin n) :
    l.foldr swapPosition (l.foldl (fun j s => swapPosition s j) i) = i := by
  induction l generalizing i with
  | nil => rfl
  | cons s l ih =>
    simp only [List.foldl_cons, List.foldr_cons, ih, swapPosition_involution]

/-- A marked original slot is read in a marked final position. -/
theorem pullShuffleMask_read {n : ℕ} (l : List (Fin n × Fin n))
    (mask : ℕ) (slot : Fin n) (h : (pullShuffleMask l mask).testBit slot.val = true) :
    ∃ pos : Fin n, mask.testBit pos.val = true ∧ l.foldr swapPosition pos = slot :=
  ⟨l.foldl (fun j s => swapPosition s j) slot,
    (testBit_pullShuffleMask l mask slot).symm.trans h, foldr_swapPosition_inverse l slot⟩

/-- The final position and its original slot have the same selection bit. -/
theorem pullShuffleMask_testBit_at_position {n : ℕ} (swaps : List (Fin n × Fin n))
    (mask : ℕ) (pos : Fin n) :
    (pullShuffleMask swaps mask).testBit (swaps.foldr swapPosition pos).val =
      mask.testBit pos.val := by
  rw [testBit_pullShuffleMask]
  have h : swaps.foldl (fun j s => swapPosition s j) (swaps.foldr swapPosition pos) = pos := by
    induction swaps with
    | nil => rfl
    | cons s l ih => simpa only [List.foldl_cons, List.foldr_cons, swapPosition_involution] using ih
  rw [h]

example : ∃ i : Fin 2, (1 : ℕ).testBit i.val = true ∧ [(1, 0)].foldr swapPosition i = 1 :=
  pullShuffleMask_read [(1, 0)] 1 1 (by decide)

end Transformer.Rotate90.Reference
