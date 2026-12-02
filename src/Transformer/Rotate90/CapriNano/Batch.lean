module

public import Transformer.Rotate90.CapriNano.Shuffle
public import Transformer.Rotate90.CapriMini.Training

/-!
# The rows of a batch for the kernel

`readK` checks that consecutive positions of the sampler's order, looked up
in the shuffled table, are the slots claimed for the chunks of a batch.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Finset Transformer.Rotate90.Reference

noncomputable section

/-- The slots `ss` follow in the table `T` from the order `X`; continue with the rest of the order. -/
def readK (T : ℕ) (ss : List ℕ) : ℕ → (ℕ → Bool) → Bool :=
  List.rec (motive := fun _ => ℕ → (ℕ → Bool) → Bool) (fun X k => k X)
    (fun s _ ih X k => guard (Nat.beq (slotN T (Nat.mod X 65536)) s) <| forceL (Nat.shiftRight X 16) fun X => ih X k) ss

/-- The slots of all chunks. -/
def chunksK (T : ℕ) (cs : List (List ℕ)) : ℕ → Bool :=
  List.rec (motive := fun _ => ℕ → Bool) (fun _ => true) (fun c _ ih X => readK T c X ih) cs

/-- The number of slots. -/
def countL (cs : List (List ℕ)) : ℕ := List.rec (motive := fun _ => ℕ) 0 (fun c _ ih => Nat.add (lenL' c) ih) cs
where
  /-- The length of a list. -/
  lenL' (as : List ℕ) : ℕ := List.rec (motive := fun _ => ℕ) 0 (fun _ _ ih => Nat.succ ih) as

/-- The chunks of batch `b` of the order `N`, with the size that the batch has. -/
def batchK (T N b size : ℕ) (cs : List (List ℕ)) : Bool :=
  guard (Nat.beq (Nat.sub (Nat.min (Nat.add (Nat.mul b 512) 512) 4656) (Nat.mul b 512)) size) <|
  guard (Nat.beq (countL cs) size) <|
  guard (Nat.ble (Nat.mul b 512) 4656) <|
  forceL (Nat.shiftRight N (Nat.mul 16 (Nat.mul b 512))) fun X => chunksK T cs X

/-- The slot of a numeral. -/
def toSlot (s : ℕ) : Fin 9312 := Fin.ofNat 9312 s

private theorem readK_spec {T : ℕ} (ss : List ℕ) : ∀ {n : ℕ} {f : ℕ → ℕ} {k : ℕ → Bool}, (∀ i, f i < 65536) →
    ss.length ≤ n → readK T ss (packF 16 n f) k = true →
    (∀ (i : ℕ) (hi : i < ss.length), ss[i] = slotN T (f i)) ∧
      k (packF 16 (n - ss.length) fun i => f (i + ss.length)) = true := by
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

private theorem chunksK_spec {T : ℕ} (cs : List (List ℕ)) : ∀ {n : ℕ} {f : ℕ → ℕ}, (∀ i, f i < 65536) →
    cs.flatten.length ≤ n → chunksK T cs (packF 16 n f) = true →
    ∀ (i : ℕ) (hi : i < cs.flatten.length), cs.flatten[i] = slotN T (f i) := by
  induction cs with
  | nil => exact fun _ _ _ i hi => absurd hi (Nat.not_lt_zero i)
  | cons c cs ih =>
    intro n f hf hn h i hi
    rw [List.flatten_cons, List.length_append] at hn
    obtain ⟨hv, hk⟩ := readK_spec c hf (by omega) h
    have hr := ih (fun i => hf (i + c.length)) (by omega) hk
    simp only [List.flatten_cons]
    by_cases hc : i < c.length
    · rw [List.getElem_append_left hc]
      exact hv i hc
    · rw [List.getElem_append_right (Nat.le_of_not_lt hc), hr]
      congr 2
      omega

theorem countL_eq (cs : List (List ℕ)) : countL cs = cs.flatten.length := by
  induction cs with
  | nil => rfl
  | cons c cs ih =>
    rw [List.flatten_cons, List.length_append, ← ih]
    change countL.lenL' c + countL cs = _
    congr 1
    clear ih
    induction c with
    | nil => rfl
    | cons s c ih => exact congrArg Nat.succ ih

theorem orderFn_of_lt {n : ℕ} (o : Vector (Fin n) n) {i : ℕ} (hi : i < n) : orderFn o i = (o.get ⟨i, hi⟩).val := by
  unfold orderFn
  rw [dite_eq_left hi]

theorem batchK_spec {T N b size : ℕ} {cs : List (List ℕ)} {table : Vector (Fin 9312) 9312} {s : Shuffle fullTraining.rows}
    (hT : PackedOrder 9312 T table) (hN : PackedOrder fullTraining.rows N s.order) (h : batchK T N b size cs = true) :
    batchSlots fullTraining table s b = (cs.map fun c => c.map toSlot).flatten ∧ cs.flatten.length = size ∧
      ∀ c ∈ cs, ∀ x ∈ c, x < 9312 := by
  obtain ⟨h₁, h⟩ := of_guard h
  obtain ⟨h₂, h⟩ := of_guard h
  obtain ⟨h₃, h⟩ := of_guard h
  rw [forceL_eq] at h
  have h₁ := Nat.eq_of_beq_eq_true h₁
  have h₂ := Nat.eq_of_beq_eq_true h₂
  have h₃ := Nat.le_of_ble_eq_true h₃
  change min (b * 512 + 512) 4656 - b * 512 = size at h₁
  change b * 512 ≤ 4656 at h₃
  rw [countL_eq] at h₂
  have hf := orderFn_lt (by change 4656 ≤ 65536; norm_num) s.order
  have hX : Nat.shiftRight N (Nat.mul 16 (Nat.mul b 512)) = packF 16 (4656 - b * 512) fun k => orderFn s.order (k + b * 512) := by
    rw [hN]
    change packF 16 4656 (orderFn s.order) >>> (16 * (b * 512)) = _
    rw [Nat.shiftRight_eq_div_pow, packF_div hf]
  rw [hX] at h
  have hv := chunksK_spec cs (fun i => hf _) (by omega) h
  have hval (i : ℕ) (hi : i < cs.flatten.length) : ∃ (hp : b * 512 + i < (fullTraining.rows : ℕ)),
      cs.flatten[i] = (table.get ((s.order.get ⟨b * 512 + i, hp⟩).castLE (by decide))).val := by
    have hp : b * 512 + i < (fullTraining.rows : ℕ) := by
      change b * 512 + i < 4656
      omega
    refine ⟨hp, ?_⟩
    have e₁ : orderFn s.order (i + b * 512) = (s.order.get ⟨b * 512 + i, hp⟩).val := by
      rw [add_comm]
      exact orderFn_of_lt s.order hp
    have hlt : (s.order.get ⟨b * 512 + i, hp⟩).val < 9312 :=
      (Fin.isLt _).trans (by change 4656 < 9312; norm_num)
    rw [hv i hi, hT, e₁, slotN_packF (orderFn_lt (by norm_num) table) hlt, orderFn_of_lt _ hlt]
    rfl
  have hmap : (cs.map fun c => c.map toSlot).flatten = cs.flatten.map toSlot := by
    rw [List.map_flatten]
  refine ⟨?_, h₂, fun c hc x hx => ?_⟩
  · rw [hmap]
    apply List.ext_getElem?
    intro i
    unfold batchSlots
    simp only [List.getElem?_map, Array.getElem?_toList, Array.getElem?_extract, Vector.size_toArray, batchSize]
    by_cases hi : i < cs.flatten.length
    · obtain ⟨hp, hx⟩ := hval i hi
      have hlt : i < min (b * 512 + 512) (fullTraining.rows : ℕ) - b * 512 := by
        change i < min (b * 512 + 512) 4656 - b * 512
        omega
      rw [ite_eq_left hlt, List.getElem?_eq_getElem hi, Option.map_some,
        Array.getElem?_eq_getElem (by rw [Vector.size_toArray]; exact hp), Option.map_some, hx]
      congr 1
      apply Fin.ext
      change _ = _ % 9312
      rw [Nat.mod_eq_of_lt (Fin.isLt _)]
      rfl
    · have hlt : ¬ i < min (b * 512 + 512) (fullTraining.rows : ℕ) - b * 512 := by
        change ¬ i < min (b * 512 + 512) 4656 - b * 512
        omega
      rw [ite_eq_right hlt, List.getElem?_eq_none (Nat.le_of_not_lt hi)]
      rfl
  · have hmem : x ∈ cs.flatten := List.mem_flatten.2 ⟨c, hc, hx⟩
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hmem
    obtain ⟨_, e⟩ := hval i hi
    rw [e]
    exact Fin.isLt _

end

end Transformer.Rotate90.CapriNano
