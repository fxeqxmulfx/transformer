module

public import Transformer.Rotate90.Reference.ShuffleTrace
public import Mathlib.Algebra.Group.End
public import Mathlib.Data.Fintype.Pigeonhole

/-!
# Cycles of a word-driven shuffle

Source: `review/flat_spectrum.md`, *The generator word and the carried order*.
The word fixes the swaps, which act by a permutation of positions on any
input order. A return of the word repeats the same sequence of swaps.
-/

@[expose] public section

namespace Transformer.Rotate90.Reference

private theorem shufflePrefix_position_action {n : ℕ} (size : ℕ) (h : size ≤ n)
    {s out : Shuffle n} (hs : shufflePrefix size h s = some out) :
    ∃ σ : Equiv.Perm (Fin n), ∀ order : Vector (Fin n) n,
      shufflePrefix size h ⟨s.state, order⟩ =
        some ⟨out.state, Vector.ofFn (fun i => order.get (σ i))⟩ := by
  match size with
  | 0 =>
    have he : s = out := Option.some.inj hs
    subst out
    exact ⟨1, fun order => by simp [shufflePrefix, Equiv.Perm.one_apply, Vector.get]⟩
  | 1 =>
    have he : s = out := Option.some.inj hs
    subst out
    exact ⟨1, fun order => by simp [shufflePrefix, Equiv.Perm.one_apply, Vector.get]⟩
  | k + 2 =>
    cases hd : drawIndex (k + 2) (by omega) wordModulus s.state with
    | none => simp [shufflePrefix, hd] at hs
    | some draw =>
      obtain ⟨next, j⟩ := draw
      let a : Fin n := ⟨k + 1, by omega⟩
      let b : Fin n := j.castLE h
      have ht : shufflePrefix (k + 1) (by omega)
          ⟨next, s.order.swap a.val b.val a.isLt b.isLt⟩ = some out := by
        simpa [shufflePrefix, hd, a, b] using hs
      obtain ⟨τ, hτ⟩ := shufflePrefix_position_action (k + 1) (by omega) ht
      refine ⟨Equiv.swap a b * τ, fun order => ?_⟩
      simp only [shufflePrefix, hd]
      change shufflePrefix (k + 1) _ ⟨next, order.swap a.val b.val a.isLt b.isLt⟩ = _
      rw [hτ]
      congr 2
      apply Vector.ext
      intro i hi
      simp only [Vector.getElem_ofFn, order_get_swap, Equiv.Perm.mul_apply,
        Equiv.swap_apply_def, swapPosition]
termination_by size

/-- All input orders with the same word use one permutation of positions
and return the same next word. -/
theorem shuffle_position_action {n : ℕ} {s out : Shuffle n} (hs : shuffle s = some out) :
    ∃ σ : Equiv.Perm (Fin n), ∀ order : Vector (Fin n) n,
      shuffle ⟨s.state, order⟩ = some ⟨out.state, Vector.ofFn (fun i => order.get (σ i))⟩ :=
  shufflePrefix_position_action n le_rfl hs

private def shuffleProduct {n : ℕ} (step : ℕ → Equiv.Perm (Fin n)) (start : ℕ) :
    ℕ → Equiv.Perm (Fin n)
  | 0 => 1
  | k + 1 => shuffleProduct step start k * step (start + k)

private theorem shuffleProduct_add {n : ℕ} (step : ℕ → Equiv.Perm (Fin n)) (t a b : ℕ) :
    shuffleProduct step t (a + b) = shuffleProduct step t a * shuffleProduct step (t + a) b := by
  induction b with
  | zero => simp [shuffleProduct]
  | succ b ih =>
    rw [show a + (b + 1) = a + b + 1 by omega, shuffleProduct, shuffleProduct, ih, mul_assoc,
      Nat.add_assoc t a b]

/-- A witnessed generator-word return gives the same later word cycle.
The return permutation and within-cycle prefixes carry the original
order, even when the full order differs at the two witness times. -/
theorem shuffle_cycle_of_word_return {n : ℕ}
    (htotal : ∀ word, ∃ out, firstShuffle n word = some out)
    (s : ℕ → Shuffle n) (hnext : ∀ t, shuffle (s t) = some (s (t + 1)))
    {cut p : ℕ} (hreturn : (s (cut + p)).state = (s cut).state) :
    ∃ (σ : Equiv.Perm (Fin n)) (prefixAction : ℕ → Equiv.Perm (Fin n)),
      (∀ t, cut ≤ t → (s (t + p)).state = (s t).state) ∧
      (∀ k r i, (s (cut + k * p + r)).order.get i =
        (s cut).order.get ((σ ^ k) (prefixAction r i))) := by
  choose out hout using htotal
  have hex (word : ℕ) := shuffle_position_action (hout word)
  choose perm hperm using hex
  let step (t : ℕ) := perm (s t).state
  have hs (t : ℕ) : s (t + 1) =
      ⟨(out (s t).state).state, Vector.ofFn (fun i => (s t).order.get (step t i))⟩ :=
    Option.some.inj ((hnext t).symm.trans (hperm (s t).state (s t).order))
  have hcycle (r : ℕ) : (s (cut + p + r)).state = (s (cut + r)).state := by
    induction r with
    | zero => simpa only [Nat.add_zero] using hreturn
    | succ r ih =>
      rw [Nat.add_succ, Nat.add_succ]
      exact (congrArg Shuffle.state (hs _)).trans
        ((congrArg (fun word => (out word).state) ih).trans (congrArg Shuffle.state (hs _)).symm)
  have hshift (t : ℕ) (ht : cut ≤ t) : (s (t + p)).state = (s t).state := by
    have he : cut + p + (t - cut) = t + p := by omega
    have ht' : cut + (t - cut) = t := by omega
    rw [← he, hcycle, ht']
  have hproduct (t r : ℕ) (ht : cut ≤ t) :
      shuffleProduct step (t + p) r = shuffleProduct step t r := by
    induction r with
    | zero => rfl
    | succ r ih =>
      simp only [shuffleProduct, ih, step, add_right_comm t p r, hshift (t + r) (by omega)]
  have hrepeat (k r : ℕ) : shuffleProduct step (cut + k * p) r = shuffleProduct step cut r := by
    induction k with
    | zero => simp
    | succ k ih =>
      rw [Nat.succ_mul, ← Nat.add_assoc, hproduct _ _ (by omega), ih]
  let σ := shuffleProduct step cut p
  have hpowers (k : ℕ) : shuffleProduct step cut (k * p) = σ ^ k := by
    induction k with
    | zero => simp [shuffleProduct]
    | succ k ih => rw [Nat.succ_mul, shuffleProduct_add, hrepeat, ih, pow_succ]
  have horder (r : ℕ) (i : Fin n) :
      (s (cut + r)).order.get i = (s cut).order.get (shuffleProduct step cut r i) := by
    induction r generalizing i with
    | zero => simp [shuffleProduct, Equiv.Perm.one_apply]
    | succ r ih =>
      rw [Nat.add_succ, hs]
      change (Vector.ofFn (fun j : Fin n => (s (cut + r)).order.get (step (cut + r) j)))[i.val] = _
      simpa only [Vector.getElem_ofFn, shuffleProduct, Equiv.Perm.mul_apply] using
        ih (step (cut + r) i)
  refine ⟨σ, shuffleProduct step cut, hshift, fun k r i => ?_⟩
  rw [Nat.add_assoc, horder, shuffleProduct_add, hrepeat, hpowers, Equiv.Perm.mul_apply]

/-- Within at most one word space of transitions, the word sequence is
on a cycle. One return permutation and the within-cycle prefixes
describe the carried order through all later repetitions. -/
theorem shuffle_cycle_from_words {n : ℕ}
    (htotal : ∀ word, ∃ out, firstShuffle n word = some out)
    (s : ℕ → Shuffle n) (hword : ∀ t, (s t).state < wordModulus)
    (hnext : ∀ t, shuffle (s t) = some (s (t + 1))) :
    ∃ (cut p : ℕ) (σ : Equiv.Perm (Fin n)) (prefixAction : ℕ → Equiv.Perm (Fin n)),
      0 < p ∧ cut + p ≤ wordModulus ∧
      (∀ t, cut ≤ t → (s (t + p)).state = (s t).state) ∧
      (∀ k r i, (s (cut + k * p + r)).order.get i =
        (s cut).order.get ((σ ^ k) (prefixAction r i))) := by
  let key (t : Fin (wordModulus + 1)) : Fin wordModulus := ⟨(s t.val).state, hword t.val⟩
  obtain ⟨i, j, hne, hkey⟩ := Fintype.exists_ne_map_eq_of_card_lt key
    (by simp only [Fintype.card_fin, Nat.lt_succ_self])
  have hne' : i.val ≠ j.val := fun h => hne (Fin.ext h)
  let cut := min i.val j.val
  let last := max i.val j.val
  let p := last - cut
  have hlt : cut < last := by dsimp [cut, last]; omega
  have hp : 0 < p := by dsimp [p]; omega
  have hlen : cut + p ≤ wordModulus := by dsimp [p, last, cut]; omega
  have hwordlast : (s last).state = (s cut).state := by
    have he := congrArg Fin.val hkey
    change (s i.val).state = (s j.val).state at he
    rcases le_total i.val j.val with h | h
    · simpa only [last, cut, max_eq_right h, min_eq_left h] using he.symm
    · simpa only [last, cut, max_eq_left h, min_eq_right h] using he
  have hreturn : (s (cut + p)).state = (s cut).state := by
    rw [show cut + p = last by dsimp [p]; omega]
    exact hwordlast
  obtain ⟨σ, prefixAction, hshift, horder⟩ := shuffle_cycle_of_word_return htotal s hnext hreturn
  exact ⟨cut, p, σ, prefixAction, hp, hlen, hshift, horder⟩

example (word : ℕ) := shuffle_position_action (n := 1)
  (s := ⟨word, Vector.ofFn id⟩) (out := ⟨word, Vector.ofFn id⟩) rfl

example (word : ℕ) := shuffle_cycle_of_word_return (n := 1)
  (fun w => ⟨⟨w, Vector.ofFn id⟩, rfl⟩) (fun _ => ⟨word, Vector.ofFn id⟩)
  (fun _ => rfl) (cut := 0) (p := 1) rfl

end Transformer.Rotate90.Reference
