module

public import Transformer.Rotate90.CapriNano.Reached
public import Transformer.Grokking.FiniteRecovery.CapriMini

/-!
# The held-out half

The held-out slots are the second half of the shuffled table.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural Transformer.Grokking.FiniteRecovery.CapriMini

noncomputable section

/-- The slots `ss` are first in the order `X`; continue with the rest. -/
def takeK (ss : List ℕ) : ℕ → (ℕ → Bool) → Bool :=
  List.rec (motive := fun _ => ℕ → (ℕ → Bool) → Bool) (fun X k => k X)
    (fun s _ ih X k => guard (Nat.beq (Nat.mod X 65536) s) <| forceL (Nat.shiftRight X 16) fun X => ih X k) ss

/-- The slots of all chunks. -/
def takesK (cs : List (List ℕ)) : ℕ → Bool :=
  List.rec (motive := fun _ => ℕ → Bool) (fun _ => true) (fun c _ ih X => takeK c X ih) cs

/-- The chunks are the held-out half of the table. -/
def slotsK (T : ℕ) (cs : List (List ℕ)) : Bool :=
  guard (Nat.beq (countL cs) 4656) <| forceL (Nat.shiftRight T (Nat.mul 16 4656)) (takesK cs)

private theorem takeK_spec (ss : List ℕ) : ∀ {n : ℕ} {f : ℕ → ℕ} {k : ℕ → Bool}, (∀ i, f i < 65536) →
    ss.length ≤ n → takeK ss (packF 16 n f) k = true →
    (∀ (i : ℕ) (hi : i < ss.length), ss[i] = f i) ∧ k (packF 16 (n - ss.length) fun i => f (i + ss.length)) = true := by
  induction ss with
  | nil => exact fun _ _ h => ⟨fun i hi => absurd hi (Nat.not_lt_zero i), h⟩
  | cons s ss ih =>
    intro n f k hf hn h
    obtain ⟨n, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by rw [List.length_cons] at hn; omega⟩
    obtain ⟨h₁, h⟩ := of_guard h
    rw [forceL_eq] at h
    have hm : Nat.mod (packF 16 (n + 1) f) 65536 = f 0 := packF_mod (b := 16) (hf 0)
    have hs : Nat.shiftRight (packF 16 (n + 1) f) 16 = packF 16 n fun i => f (i + 1) := packF_shiftRight (b := 16) (hf 0)
    rw [hm] at h₁
    rw [hs] at h
    obtain ⟨hv, hk⟩ := ih (fun i => hf (i + 1)) (by simpa using hn) h
    refine ⟨fun i hi => ?_, ?_⟩
    · cases i with
      | zero => exact (Nat.eq_of_beq_eq_true h₁).symm
      | succ i => exact hv i (by simpa using hi)
    · rw [List.length_cons, Nat.add_sub_add_right]
      have e : (fun i => f (i + (ss.length + 1))) = fun i => f (i + ss.length + 1) := by
        funext i
        rw [add_assoc]
      rw [e]
      exact hk

private theorem takesK_spec (cs : List (List ℕ)) : ∀ {n : ℕ} {f : ℕ → ℕ}, (∀ i, f i < 65536) →
    cs.flatten.length ≤ n → takesK cs (packF 16 n f) = true → ∀ (i : ℕ) (hi : i < cs.flatten.length), cs.flatten[i] = f i := by
  induction cs with
  | nil => exact fun _ _ _ i hi => absurd hi (Nat.not_lt_zero i)
  | cons c cs ih =>
    intro n f hf hn h i hi
    rw [List.flatten_cons, List.length_append] at hn
    obtain ⟨hv, hk⟩ := takeK_spec c hf (by omega) h
    have hr := ih (fun i => hf (i + c.length)) (by omega) hk
    simp only [List.flatten_cons]
    by_cases hc : i < c.length
    · rw [List.getElem_append_left hc]
      exact hv i hc
    · rw [List.getElem_append_right (Nat.le_of_not_lt hc), hr]
      congr 1
      omega

private theorem packF_shift {n : ℕ} {f : ℕ → ℕ} (hf : ∀ i, f i < 65536) (i : ℕ) :
    Nat.shiftRight (packF 16 n f) (Nat.mul 16 i) = packF 16 (n - i) fun k => f (k + i) := by
  rw [← packF_div hf]
  exact Nat.shiftRight_eq_div_pow _ _

theorem slotsK_spec {T : ℕ} {cs : List (List ℕ)} {table : Vector (Fin 9312) 9312} (hT : PackedOrder 9312 T table)
    (h : slotsK T cs = true) (i : Fin 4656) : ∃ c ∈ cs, (heldoutSlot table i).val ∈ c := by
  obtain ⟨h₁, h⟩ := of_guard h
  rw [forceL_eq] at h
  have h₁ := Nat.eq_of_beq_eq_true h₁
  rw [countL_eq] at h₁
  have hf := orderFn_lt (by norm_num) table
  have hX : Nat.shiftRight T (Nat.mul 16 4656) = packF 16 4656 fun k => orderFn table (k + 4656) := by
    rw [hT]
    exact packF_shift hf 4656
  rw [hX] at h
  have hv := takesK_spec cs (fun i => hf _) (by omega) h i.val (by rw [h₁]; exact i.isLt)
  have hmem := List.getElem_mem (l := cs.flatten) (n := i.val) (by rw [h₁]; exact i.isLt)
  rw [hv, orderFn_of_lt table (show i.val + 4656 < 9312 by omega)] at hmem
  obtain ⟨c, hc, hx⟩ := List.mem_flatten.1 hmem
  refine ⟨c, hc, ?_⟩
  unfold heldoutSlot
  simpa only [add_comm] using hx

end

end Transformer.Rotate90.CapriNano
