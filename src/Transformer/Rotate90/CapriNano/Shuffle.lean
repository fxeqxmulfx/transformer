module

public import Transformer.Rotate90.CapriNano.Force
public import Transformer.Rotate90.Reference.FirstHit

/-!
# The sampler's shuffles for the kernel

An order of `n` positions is one number with 16 bits for each position.
`shuffleK` runs the Fisher–Yates swaps of `Reference.shufflePrefix` with the
SplitMix64 draws of `Reference.drawIndex`, none of which may be rejected.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Finset Transformer.Rotate90.Reference

noncomputable section

/-- Evaluate `x` and continue with its numeral. -/
def forceL (x : ℕ) (k : ℕ → Bool) : Bool := Nat.rec (motive := fun _ => Bool) false (fun n _ => k n) (Nat.succ x)

theorem forceL_eq (x : ℕ) (k : ℕ → Bool) : forceL x k = k x := by
  cases x <;> rfl

/-- The order as a function on all positions. -/
def orderFn {n : ℕ} (o : Vector (Fin n) n) (i : ℕ) : ℕ := if h : i < n then (o.get ⟨i, h⟩).val else 0

/-- The order in 16 bits for each position. -/
def PackedOrder (n N : ℕ) (o : Vector (Fin n) n) : Prop := N = packF 16 n (orderFn o)

/-- The entry at position `i`. -/
def slotN (N i : ℕ) : ℕ := Nat.mod (Nat.shiftRight N (Nat.mul 16 i)) 65536

/-- Exchange the entries at two positions. -/
def swapK (N a b : ℕ) (k : ℕ → Bool) : Bool :=
  forceL (slotN N a) fun x => forceL (slotN N b) fun y =>
  forceL (Nat.sub (Nat.add N (Nat.add (Nat.shiftLeft y (Nat.mul 16 a)) (Nat.shiftLeft x (Nat.mul 16 b))))
    (Nat.add (Nat.shiftLeft x (Nat.mul 16 a)) (Nat.shiftLeft y (Nat.mul 16 b)))) k

/-- The output of SplitMix64 at a state. -/
def mixK (z : ℕ) (k : ℕ → Bool) : Bool :=
  forceL (Nat.mod (Nat.mul (Nat.xor z (Nat.shiftRight z 30)) 0xBF58476D1CE4E5B9) 18446744073709551616) fun z =>
  forceL (Nat.mod (Nat.mul (Nat.xor z (Nat.shiftRight z 27)) 0x94D049BB133111EB) 18446744073709551616) fun z =>
  forceL (Nat.xor z (Nat.shiftRight z 31)) k

/-- The last `m` swaps of a shuffle, from the position `m` down. -/
def shuffleK (m : ℕ) : ℕ → ℕ → (ℕ → ℕ → Bool) → Bool :=
  Nat.rec (motive := fun _ => ℕ → ℕ → (ℕ → ℕ → Bool) → Bool) (fun st N k => k st N)
    (fun i ih st N k =>
      forceL (Nat.mod (Nat.add st (Nat.mul 1 0x9E3779B97F4A7C15)) 18446744073709551616) fun st =>
      mixK st fun w => forceL (Nat.succ (Nat.succ i)) fun size =>
      guard (Nat.ble (Nat.mod 18446744073709551616 size) w) <| swapK N (Nat.succ i) (Nat.mod w size) fun N => ih st N k) m

theorem packF_div {n : ℕ} {f : ℕ → ℕ} (hf : ∀ i, f i < 65536) (i : ℕ) :
    packF 16 n f / 2 ^ (16 * i) = packF 16 (n - i) fun k => f (k + i) := by
  induction i generalizing n f with
  | zero => simp
  | succ i ih =>
    cases n with
    | zero => simp [packF]
    | succ n =>
      rw [show 16 * (i + 1) = 16 + 16 * i by ring, pow_add, ← Nat.div_div_eq_div_mul, packF_succ,
        Nat.add_mul_div_left _ _ (by positivity), Nat.div_eq_of_lt (show f 0 < 2 ^ 16 from hf 0), zero_add, ih fun k => hf (k + 1),
        Nat.succ_sub_succ]
      rfl

theorem slotN_packF {n : ℕ} {f : ℕ → ℕ} (hf : ∀ i, f i < 65536) {i : ℕ} (hi : i < n) : slotN (packF 16 n f) i = f i := by
  change (packF 16 n f >>> (16 * i)) % 65536 = f i
  rw [Nat.shiftRight_eq_div_pow, packF_div hf, show n - i = n - i - 1 + 1 by omega]
  have := packF_mod (b := 16) (n := n - i - 1) (f := fun k => f (k + i)) (hf _)
  simpa using this

private theorem packF_update (n : ℕ) (f g : ℕ → ℕ) {a b : ℕ} (ha : a < n) (hb : b < n) (hga : g a = f b) (hgb : g b = f a)
    (hg : ∀ i, i ≠ a → i ≠ b → g i = f i) :
    packF 16 n g + (f a * 2 ^ (16 * a) + f b * 2 ^ (16 * b)) = packF 16 n f + (f b * 2 ^ (16 * a) + f a * 2 ^ (16 * b)) := by
  by_cases hab : a = b
  · subst hab
    have e : g = f := by
      funext i
      by_cases h : i = a
      · rw [h, hga]
      · exact hg i h h
    rw [e]
  · have split (h : ℕ → ℕ) : packF 16 n h =
        h a * 2 ^ (16 * a) + (h b * 2 ^ (16 * b) + ∑ i ∈ ((range n).erase a).erase b, h i * 2 ^ (16 * i)) := by
      rw [packF, ← add_sum_erase _ _ (mem_range.2 ha), ← add_sum_erase _ _ (mem_erase.2 ⟨Ne.symm hab, mem_range.2 hb⟩)]
    have hs : ∑ i ∈ ((range n).erase a).erase b, g i * 2 ^ (16 * i) =
        ∑ i ∈ ((range n).erase a).erase b, f i * 2 ^ (16 * i) := by
      refine sum_congr rfl fun i hi => ?_
      rw [hg i (mem_erase.1 (mem_erase.1 hi).2).1 (mem_erase.1 hi).1]
    rw [split g, split f, hs, hga, hgb]
    ring

variable {n : ℕ}

theorem orderFn_lt (hn : n ≤ 65536) (o : Vector (Fin n) n) (i : ℕ) : orderFn o i < 65536 := by
  unfold orderFn
  split
  · exact lt_of_lt_of_le (Fin.isLt _) hn
  · norm_num

private theorem orderFn_swap (o : Vector (Fin n) n) (a b : ℕ) (ha : a < n) (hb : b < n) :
    orderFn (o.swap a b ha hb) a = orderFn o b ∧ orderFn (o.swap a b ha hb) b = orderFn o a ∧
      ∀ i, i ≠ a → i ≠ b → orderFn (o.swap a b ha hb) i = orderFn o i := by
  have hget (i : ℕ) (hi : i < n) : orderFn (o.swap a b ha hb) i =
      if i = a then orderFn o b else if i = b then orderFn o a else orderFn o i := by
    unfold orderFn
    rw [dite_eq_left hi]
    change ((o.swap a b ha hb)[i]).val = _
    rw [Vector.getElem_swap]
    split
    · rfl
    · split
      · rfl
      · rfl
  refine ⟨by rw [hget a ha, ite_eq_left rfl], ?_, fun i h₁ h₂ => ?_⟩
  · rw [hget b hb]
    split
    · next h => rw [h]
    · rw [ite_eq_left rfl]
  · by_cases hi : i < n
    · rw [hget i hi, ite_eq_right h₁, ite_eq_right h₂]
    · unfold orderFn
      rw [dite_eq_right hi, dite_eq_right hi]

private theorem swapK_spec (hn : n ≤ 65536) {N a b : ℕ} {o : Vector (Fin n) n} (hN : PackedOrder n N o) (ha : a < n) (hb : b < n)
    {k : ℕ → Bool} (h : swapK N a b k = true) : ∃ N', PackedOrder n N' (o.swap a b ha hb) ∧ k N' = true := by
  simp only [swapK, forceL_eq] at h
  refine ⟨_, ?_, h⟩
  have hf := orderFn_lt hn o
  rw [hN, slotN_packF hf ha, slotN_packF hf hb]
  obtain ⟨h₁, h₂, h₃⟩ := orderFn_swap o a b ha hb
  have hu := packF_update n (orderFn o) (orderFn (o.swap a b ha hb)) ha hb h₁ h₂ h₃
  change packF 16 n (orderFn o) + (orderFn o b <<< (16 * a) + orderFn o a <<< (16 * b)) -
    (orderFn o a <<< (16 * a) + orderFn o b <<< (16 * b)) = _
  simp only [Nat.shiftLeft_eq]
  omega

theorem mixK_spec {z : ℕ} {k : ℕ → Bool} (h : mixK z k = true) :
    k (Grokking.FlatSpectrum.TablePart.E6.mix z) = true := by
  simp only [mixK, forceL_eq] at h
  exact h

private theorem drawIndex_of_le {bound fuel state : ℕ} (hb : 0 < bound)
    (h : wordModulus % bound ≤ Grokking.FlatSpectrum.TablePart.E6.mix (stateAfter state 1)) :
    drawIndex bound hb (fuel + 1) state = some (stateAfter state 1,
      ⟨Grokking.FlatSpectrum.TablePart.E6.mix (stateAfter state 1) % bound, Nat.mod_lt _ hb⟩) := by
  simp only [drawIndex, ite_eq_right (Nat.not_lt.2 h)]

theorem shuffleK_spec (hn : n ≤ 65536) (m : ℕ) : ∀ {st N : ℕ} {o : Vector (Fin n) n} (hm : m + 1 ≤ n) {k : ℕ → ℕ → Bool},
    PackedOrder n N o → shuffleK m st N k = true → ∃ s : Shuffle n, shufflePrefix (m + 1) hm ⟨st, o⟩ = some s ∧
      ∃ N', PackedOrder n N' s.order ∧ k s.state N' = true := by
  induction m with
  | zero => exact fun {st N o} hm {k} hN h => ⟨⟨st, o⟩, rfl, N, hN, h⟩
  | succ m ih =>
    intro st N o hm k hN h
    change forceL (Nat.mod (Nat.add st (Nat.mul 1 0x9E3779B97F4A7C15)) 18446744073709551616) (fun st =>
      mixK st fun w => forceL (Nat.succ (Nat.succ m)) fun size =>
      guard (Nat.ble (Nat.mod 18446744073709551616 size) w) <| swapK N (Nat.succ m) (Nat.mod w size) fun N =>
        shuffleK m st N k) = true at h
    rw [forceL_eq] at h
    have h := mixK_spec h
    rw [forceL_eq] at h
    obtain ⟨hle, h⟩ := of_guard h
    have hle := Nat.le_of_ble_eq_true hle
    change wordModulus % (m + 2) ≤ Grokking.FlatSpectrum.TablePart.E6.mix (stateAfter st 1) at hle
    have hlt : Grokking.FlatSpectrum.TablePart.E6.mix (stateAfter st 1) % (m + 2) < n :=
      (Nat.mod_lt _ (by omega)).trans_le hm
    obtain ⟨N', hN', h⟩ := swapK_spec hn hN (a := m + 1) (by omega) hlt h
    obtain ⟨s, hs, N'', hN'', hk⟩ := ih (by omega : m + 1 ≤ n) hN' h
    refine ⟨s, ?_, N'', hN'', hk⟩
    rw [shufflePrefix, show wordModulus = wordModulus - 1 + 1 by norm_num [wordModulus], drawIndex_of_le _ hle]
    exact hs

end

end Transformer.Rotate90.CapriNano
