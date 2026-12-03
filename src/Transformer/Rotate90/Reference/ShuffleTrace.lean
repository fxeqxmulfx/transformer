module

public import Transformer.Rotate90.Reference.FirstHit

/-!
# Check a Fisher–Yates shuffle in windows

The CAPRI-mini sampler uses the shuffles in `FirstHit.lean`. A window of
draws can be checked independently of the order being shuffled. To read
one final position, follow the checked swaps in reverse order.
-/

@[expose] public section

namespace Transformer.Rotate90.Reference

structure ShuffleTrace (n : ℕ) where
  state : ℕ
  swaps : List (Fin n × Fin n)
  deriving DecidableEq

/-- The second trace starts at the generator state returned by the first. -/
def ShuffleTrace.append {n : ℕ} (head tail : ShuffleTrace n) : ShuffleTrace n :=
  ⟨tail.state, head.swaps ++ tail.swaps⟩

/-- Draw at most `count` swaps from the next `size` positions. -/
def shuffleTraceWindow {n : ℕ} : (count size : ℕ) → size ≤ n → ℕ → Option (ShuffleTrace n)
  | 0, _, _, state => some ⟨state, []⟩
  | _ + 1, 0, _, state => some ⟨state, []⟩
  | _ + 1, 1, _, state => some ⟨state, []⟩
  | count + 1, k + 2, h, state => do
    let (next, j) ← drawIndex (k + 2) (by omega) wordModulus state
    let tail ← shuffleTraceWindow count (k + 1) (by omega) next
    some ⟨tail.state, (⟨k + 1, by omega⟩, j.castLE h) :: tail.swaps⟩

def shuffleTrace {n : ℕ} (size : ℕ) (h : size ≤ n) (state : ℕ) : Option (ShuffleTrace n) :=
  shuffleTraceWindow (size - 1) size h state

def swapPosition {n : ℕ} (swap : Fin n × Fin n) (p : Fin n) : Fin n :=
  if p = swap.1 then swap.2 else if p = swap.2 then swap.1 else p

/-- The old position from which a swap reads the new entry. -/
theorem order_get_swap {n : ℕ} (order : Vector (Fin n) n) (p a b : Fin n) :
    (order.swap a.val b.val a.isLt b.isLt).get p = order.get (swapPosition (a, b) p) := by
  change (order.swap a.val b.val a.isLt b.isLt)[p.val] = _
  rw [Vector.getElem_swap]
  by_cases ha : p = a
  · subst p
    simp only [swapPosition, ite_true]
    rfl
  · have ha' : p.val ≠ a.val := fun h => ha (Fin.ext h)
    by_cases hb : p = b
    · subst p
      simp only [swapPosition, ha, ha', ite_true, ite_false]
      rfl
    · have hb' : p.val ≠ b.val := fun h => hb (Fin.ext h)
      simp only [swapPosition, ha, ha', hb, hb', ite_false]
      rfl

/-- The trace reads the same slot as the vector shuffle, for any starting order. -/
theorem shuffleTrace_read {n : ℕ} (size : ℕ) (h : size ≤ n) (s : Shuffle n) (i : Fin n) :
    (shufflePrefix size h s).map (fun out => out.order.get i) =
      (shuffleTrace size h s.state).map (fun t => s.order.get (t.swaps.foldr swapPosition i)) := by
  match size with
  | 0 => rfl
  | 1 => rfl
  | k + 2 =>
    have hk : k + 2 - 1 = k + 1 := by omega
    simp only [shufflePrefix, shuffleTrace, hk, shuffleTraceWindow]
    cases hd : drawIndex (k + 2) (by omega) wordModulus s.state with
    | none => rfl
    | some draw =>
      obtain ⟨next, j⟩ := draw
      let a : Fin n := ⟨k + 1, by omega⟩
      let b := j.castLE h
      let nextState : Shuffle n := ⟨next, s.order.swap a.val b.val a.isLt b.isLt⟩
      have hTail := shuffleTrace_read (k + 1) (by omega : k + 1 ≤ n) nextState i
      change (shufflePrefix (k + 1) _ nextState).map _ = _
      rw [hTail]
      change (shuffleTrace (k + 1) _ next).map _ =
        ((shuffleTrace (k + 1) _ next).bind (fun tail =>
          some (⟨tail.state, (a, b) :: tail.swaps⟩ : ShuffleTrace n))).map _
      cases shuffleTrace (k + 1) (by omega : k + 1 ≤ n) next with
      | none => rfl
      | some tail => exact congrArg some (order_get_swap s.order (tail.swaps.foldr swapPosition i) a b)
termination_by size

/-- The first shuffle starts at the identity order. -/
theorem firstShuffle_read_trace {n : ℕ} (seed : ℕ) (i : Fin n) :
    (firstShuffle n seed).map (fun out => out.order.get i) =
      (shuffleTrace n (Nat.le_refl n) seed).map (fun t => t.swaps.foldr swapPosition i) := by
  rw [firstShuffle, shuffle, shuffleTrace_read]
  change (shuffleTrace n _ seed).map _ = _
  congr 1
  funext t
  change (Vector.ofFn id)[(t.swaps.foldr swapPosition i).val] = _
  simp only [Vector.getElem_ofFn, id_eq]

/-- Draw adjacent windows using the state at the end of the first window. -/
theorem shuffleTraceWindow_append {n count rest size state : ℕ} (h : size ≤ n) (hc : count ≤ size - 1) :
    shuffleTraceWindow (count + rest) size h state =
      (shuffleTraceWindow count size h state).bind (fun head =>
        (shuffleTraceWindow rest (size - count) (by omega) head.state).map head.append) := by
  induction count generalizing size state with
  | zero =>
    simp only [Nat.zero_add, shuffleTraceWindow, Option.bind_some, Nat.sub_zero]
    cases shuffleTraceWindow rest size h state <;> rfl
  | succ count ih =>
    match size with
    | 0 | 1 => omega
    | k + 2 =>
      rw [Nat.succ_add]
      simp only [shuffleTraceWindow]
      cases hd : drawIndex (k + 2) (by omega) wordModulus state with
      | none => rfl
      | some draw =>
        obtain ⟨next, j⟩ := draw
        let swap : Fin n × Fin n := (⟨k + 1, by omega⟩, j.castLE h)
        let prepend : ShuffleTrace n → ShuffleTrace n := fun tail => ⟨tail.state, swap :: tail.swaps⟩
        have hSize : k + 2 - (count + 1) = k + 1 - count := by omega
        change (shuffleTraceWindow (count + rest) (k + 1) _ next).bind (some ∘ prepend) =
          ((shuffleTraceWindow count (k + 1) _ next).bind (some ∘ prepend)).bind
            (fun head => (shuffleTraceWindow rest (k + 2 - (count + 1)) _ head.state).map head.append)
        simp only [hSize]
        rw [ih (by omega : k + 1 ≤ n) (by omega : count ≤ k + 1 - 1)]
        cases hh : shuffleTraceWindow count (k + 1) (by omega : k + 1 ≤ n) next with
        | none => rfl
        | some head =>
          simp only [Option.bind_some, Function.comp_apply, prepend]
          cases shuffleTraceWindow rest (k + 1 - count) (by omega : k + 1 - count ≤ n) head.state <;> rfl

/-- Assemble independently checked draw windows without reducing a full shuffle. -/
theorem shuffleTraceWindow_of_checks {n count rest size state : ℕ} {head tail : ShuffleTrace n}
    {h : size ≤ n} (hc : count ≤ size - 1)
    (hHead : shuffleTraceWindow count size h state = some head)
    (hTail : shuffleTraceWindow rest (size - count) (by omega) head.state = some tail) :
    shuffleTraceWindow (count + rest) size h state = some (head.append tail) := by
  rw [shuffleTraceWindow_append h hc, hHead, Option.bind_some, hTail, Option.map_some]

example (state : ℕ) : shuffleTraceWindow (n := 1) 1 1 (by decide) state = some ⟨state, []⟩ :=
  shuffleTraceWindow_of_checks (size := 1) (count := 0) (rest := 1) (by decide) rfl rfl

example (seed : ℕ) : (firstShuffle 1 seed).map (fun out => out.order.get 0) = some 0 :=
  firstShuffle_read_trace seed 0

end Transformer.Rotate90.Reference
