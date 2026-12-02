module

public import Transformer.Rotate90.CapriNano.Batch
public import Transformer.Rotate90.CapriNano.Packed
public import Transformer.Rotate90.CapriNano.UpdateNear

/-!
# The states of the run

`Reached t T st N p S` says that the exact run has a state after `t` updates
with the shuffled table `T`, the sampler's state `st` and order `N`, and an
optimizer near the digits `S`. The checks of one update give the next state.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural Transformer.Grokking.AdamW

noncomputable section

/-- The state of the seeded run after `t` updates. -/
def Reached (t T st N p : ℕ) (S : State) : Prop :=
  ∃ s : RunState (fast 4 421), run (fast 4 421) t = some s ∧ PackedOrder 9312 T s.table ∧ s.sampler.state = st ∧
    PackedOrder fullTraining.rows N s.sampler.order ∧ StateNear p S t s.optimizer

/-- The sampler before update `t + 1`, which is reshuffled at the start of each epoch but the first. -/
def epochK (t st N st' N' : ℕ) : Bool :=
  Bool.rec (motive := fun _ => Bool) (guard (Nat.beq st st') (Nat.beq N N'))
    (shuffleK 4655 st N fun a b => guard (Nat.beq a st') (Nat.beq b N')) (guard (Nat.ble 1 t) (Nat.beq (Nat.mod t 10) 0))

private theorem epochK_spec {t st N st' N' : ℕ} {s : Reference.Shuffle fullTraining.rows} (hst : s.state = st)
    (hN : PackedOrder fullTraining.rows N s.order) (h : epochK t st N st' N' = true) :
    ∃ s' : Reference.Shuffle fullTraining.rows, (if 0 < t ∧ t % 10 = 0 then Reference.shuffle s else some s) = some s' ∧
      s'.state = st' ∧ PackedOrder fullTraining.rows N' s'.order := by
  unfold epochK at h
  by_cases hc : 0 < t ∧ t % 10 = 0
  · have hg : guard (Nat.ble 1 t) (Nat.beq (Nat.mod t 10) 0) = true := by
      rw [Nat.ble_eq_true_of_le hc.1]
      change Nat.beq (t % 10) 0 = true
      rw [hc.2]
      rfl
    rw [hg] at h
    obtain ⟨s', hs', N'', hN'', h⟩ := shuffleK_spec (n := (fullTraining.rows : ℕ)) (by change 4656 ≤ 65536; norm_num) 4655
      (o := s.order) (st := st) (le_refl (4655 + 1)) hN h
    obtain ⟨h₁, h₂⟩ := of_guard h
    rw [ite_eq_left hc]
    refine ⟨s', ?_, Nat.eq_of_beq_eq_true h₁, ?_⟩
    · rw [← hst] at hs'
      exact hs'
    · rw [← Nat.eq_of_beq_eq_true h₂]
      exact hN''
  · have hg : guard (Nat.ble 1 t) (Nat.beq (Nat.mod t 10) 0) = false := by
      rw [← Bool.not_eq_true]
      intro hg
      obtain ⟨h₁, h₂⟩ := of_guard hg
      exact hc ⟨Nat.le_of_ble_eq_true h₁, Nat.eq_of_beq_eq_true h₂⟩
    rw [hg] at h
    obtain ⟨h₁, h₂⟩ := of_guard h
    rw [ite_eq_right hc]
    refine ⟨s, rfl, hst.trans (Nat.eq_of_beq_eq_true h₁), ?_⟩
    rw [← Nat.eq_of_beq_eq_true h₂]
    exact hN

private theorem rate_fast (t : ℕ) : (fast 4 421).schedule.rate (fast 4 421).adamw.peakRate (fast 4 421).budget (t + 1) =
    ((min (t + 1) 10 : ℕ) : ℝ) / 100 := by
  have hf (peak : ℝ) (n : ℕ) : Schedule.rate .fast peak n (t + 1) = peak * min 1 (((t + 1 : ℕ) : ℝ) / (10 : ℕ)) := by
    simp [Schedule.rate, Schedule.cooldownStart, Schedule.warmup]
  change Schedule.rate .fast (1 / 10) 20000 (t + 1) = _
  rw [hf]
  rcases le_total (t + 1) 10 with h | h
  · have hr : ((t + 1 : ℕ) : ℝ) ≤ 10 := by exact_mod_cast h
    rw [min_eq_left h, min_eq_right (by rw [div_le_one (by norm_num)]; exact_mod_cast hr)]
    push_cast
    ring
  · have hr : (10 : ℝ) ≤ ((t + 1 : ℕ) : ℝ) := by exact_mod_cast h
    rw [min_eq_right h, min_eq_left (by rw [le_div_iff₀ (by norm_num)]; push_cast; push_cast at hr; linarith)]
    norm_num

private theorem packedK_table {p : ℕ} {d : NetData} {net : Net} (h : packedK p d net = true) : IsMat p 97 32 d.table := by
  unfold packedK netK at h
  obtain ⟨-, -, -, -, -, hA, -⟩ := packBothK_spec h
  exact hA

theorem toSlot_val {c : List ℕ} (h : ∀ x ∈ c, x < 9312) : c = (c.map toSlot).map Fin.val := by
  rw [List.map_map]
  refine (List.map_id' c).symm.trans (List.map_congr_left fun x hx => ?_)
  change x = x % 9312
  exact (Nat.mod_eq_of_lt (h x hx)).symm

private theorem chunks_near {p : ℕ} {net : Net} {w : Paired.Weights 16 4} (hnet : NetNear p net w) {cs : List (List ℕ)}
    {Gs : List GradData} (hg : List.Forall₂ (fun c g => ∃ ts, chunkK p 4 net c ts g = true) cs Gs)
    (hc : ∀ c ∈ cs, ∀ x ∈ c, x < 9312) :
    List.Forall₂ (fun g s => GradNear p g w s) Gs (cs.map fun c => c.map toSlot) := by
  induction hg with
  | nil => exact List.Forall₂.nil
  | @cons c g cs Gs h _ ih =>
    obtain ⟨ts, h⟩ := h
    exact List.Forall₂.cons (chunkK_spec (depth := 4) hnet (toSlot_val (hc c List.mem_cons_self)) h)
      (ih fun c' hc' => hc c' (List.mem_cons_of_mem _ hc'))

private theorem scheduledBatch_full {t : ℕ} {table : Vector (Fin 9312) 9312} {s s' : Reference.Shuffle fullTraining.rows}
    (hs : (if 0 < t ∧ t % 10 = 0 then Reference.shuffle s else some s) = some s') :
    scheduledBatch fullTraining t table s = some (s', batchSlots fullTraining table s' (t % 10)) := by
  have h10 : batchesPerEpoch fullTraining = 10 := by decide
  unfold scheduledBatch
  simp only [h10]
  by_cases hc : 0 < t ∧ t % 10 = 0
  · rw [ite_eq_left hc] at hs ⊢
    rw [hs]
    rfl
  · rw [ite_eq_right hc] at hs ⊢
    rw [hs]
    rfl

/-- The checks of an update. -/
theorem Reached.step {t T st N st' N' p : ℕ} {S S' : State} {net : Net} {C : AdamConst} {E : ℕ} {cs : List (List ℕ)}
    {Gs : List GradData} {Ht Hl : List Hint} (h : Reached t T st N p S) (hs : epochK t st N st' N' = true)
    (hb : batchK T N' (t % 10) C.batch cs = true) (hd : dataK p S.net = true) (hk : packedK p S.net net = true)
    (hg : List.Forall₂ (fun c g => ∃ ts, chunkK p 4 net c ts g = true) cs Gs)
    (hu : updateK C E t Gs Ht Hl S S' = true) (hp : p = C.q + C.s) (ha : C.a = min (t + 1) 10) :
    Reached (t + 1) T st' N' C.q S' := by
  obtain ⟨s, hrun, hT, hst, hN, hS⟩ := h
  obtain ⟨sampler, hsam, hst', hN'⟩ := epochK_spec hst hN hs
  obtain ⟨hbatch, hlen, hlt⟩ := batchK_spec hT hN' hb
  have hnet := packedK_spec (dataK_spec hS.weightNear hd) hk
  have hG := chunks_near hnet hg hlt
  have hB : ((cs.map fun c => c.map toSlot).flatten).length = C.batch := by
    rw [← hlen, ← List.map_flatten, List.length_map]
  have hnext := updateK_near hS hG hp hB (packedK_table hk).width hu
  refine ⟨stepFromBatch t s (sampler, (cs.map fun c => c.map toSlot).flatten), ?_, hT, hst', hN', ?_⟩
  · change (run (fast 4 421) t).bind (Transformer.Rotate90.CapriMini.step t) = _
    rw [hrun, Option.bind_some, Transformer.Rotate90.CapriMini.step]
    have hnb : nextBatch t s = some (sampler, (cs.map fun c => c.map toSlot).flatten) := by
      have := scheduledBatch_full (table := s.table) hsam
      rw [hbatch] at this
      exact this
    rw [hnb]
    rfl
  · have e : (stepFromBatch t s (sampler, (cs.map fun c => c.map toSlot).flatten)).optimizer =
        nextScalar C s.optimizer (cs.map fun c => c.map toSlot).flatten := by
      funext i
      have hr := rate_fast t
      rw [← ha] at hr
      unfold stepFromBatch nextScalar
      dsimp only
      rw [hr]
      cases i <;> rfl
    rw [e]
    exact hnext

end

end Transformer.Rotate90.CapriNano
