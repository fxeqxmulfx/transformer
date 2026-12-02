module

public import Transformer.Rotate90.CapriNano.Heldout
public import Transformer.Rotate90.CapriNano.Slots

/-!
# Perfect states

A state is perfect if all held-out rows are answered, and not perfect if one
of them is wrong.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural Transformer.Grokking.FiniteRecovery.CapriMini

noncomputable section

/-- Answers on all held-out rows. -/
theorem Reached.perfect {t T st N p : ℕ} {S : State} {net : Net} {cs : List (List ℕ)} (h : Reached t T st N p S)
    (hd : dataK p S.net = true) (hk : packedK p S.net net = true) (hs : slotsK T cs = true)
    (hh : ∀ c ∈ cs, ∃ ts, heldK p net c ts = true) : PerfectAt (fast 4 421) t := by
  obtain ⟨s, hrun, hT, -, -, hS⟩ := h
  have hnet := packedK_spec (dataK_spec hS.weightNear hd) hk
  refine ⟨s, hrun, fun i => ?_⟩
  obtain ⟨c, hc, hx⟩ := slotsK_spec hT hs i
  obtain ⟨ts, hts⟩ := hh c hc
  have hlt : ∀ (c : List ℕ) (ts : List ℕ), heldK p net c ts = true → ∀ x ∈ c, x < 9312 := by
    intro c
    induction c with
    | nil => exact fun _ _ x hx => absurd hx List.not_mem_nil
    | cons s c ih =>
      intro ts h x hx
      cases ts with
      | nil => exact absurd h Bool.false_ne_true
      | cons t ts =>
        change force (s / 96) (fun a => force (s % 96 + 1) fun b => guard (Nat.ble (Nat.succ t) 97) <|
          guard (Nat.beq (Nat.mod (Nat.mul t b) 97) a) <| guard (answerK p net a b t) (heldK p net c ts)) = true at h
        rw [force_eq, force_eq] at h
        obtain ⟨h₁, h⟩ := of_guard h
        obtain ⟨h₂, h⟩ := of_guard h
        obtain ⟨-, h⟩ := of_guard h
        rcases List.mem_cons.1 hx with rfl | hx
        · have h₂ : t * (x % 96 + 1) % 97 = x / 96 := Nat.eq_of_beq_eq_true h₂
          omega
        · exact ih ts h x hx
  rw [toSlot_val (hlt c ts hts)] at hts
  refine heldK_spec hnet (c.map toSlot) hts (heldoutSlot s.table i) (List.mem_map.2 ⟨_, hx, ?_⟩)
  apply Fin.ext
  change _ % 9312 = _
  exact Nat.mod_eq_of_lt (Fin.isLt _)

/-- The class `q` has a larger logit than `t` on the row with operands `a`, `b`. -/
def rivalK (p : ℕ) (net : Net) (a b t q : ℕ) : Bool :=
  rotK p (nth [] (Net.rows net) b) fun V => addK (Nat.add p 10) (nth [] (Net.rows net) a) V fun x =>
  force (Nat.add (nth 0 (Net.radii net) a) (nth 0 (Net.radii net) b)) fun ρ =>
  forwardK p (Net.gainGrid net) (Net.gainUp net) (fun ρ x => logitsK p (Net.table net) ρ x fun _ _ _ _ Z ζ =>
    Nat.ble (Nat.succ (Nat.add (nth 0 Z t) (Nat.add ζ ζ))) (nth 0 Z q)) (Net.layers net) ρ x

/-- The held-out row `i` with answer `t` has a larger logit at `q`. -/
def wrongK (p T : ℕ) (net : Net) (i t q : ℕ) : Bool :=
  guard (Nat.ble (Nat.succ i) 4656) <| guard (Nat.ble (Nat.succ t) 97) <| guard (Nat.ble (Nat.succ q) 97) <|
  forceL (slotN T (Nat.add 4656 i)) fun s => force (Nat.div s 96) fun a => force (Nat.succ (Nat.mod s 96)) fun b =>
  guard (Nat.beq (Nat.mod (Nat.mul t b) 97) a) (rivalK p net a b t q)

private theorem rivalK_spec {p : ℕ} {net : Net} {w : Paired.Weights 16 4} (hw : NetNear p net w) {a b t q : Token}
    (h : rivalK p net a.val b.val t.val q.val = true) : logit w a b t < logit w a b q := by
  simp only [rivalK, force_eq, nth_eq] at h
  obtain ⟨X, hX, h⟩ := input_near (embedding_near hw a) (embedding_near hw b) h
  obtain ⟨ρ, X', hX', h⟩ := forwardK_spec hw.gain hw.layers hX h
  obtain ⟨I, j, ρh, H, Z, ζ, -, hlen, hz, h⟩ := logitsK_spec hw.table hX' h
  have hmap : (List.ofFn id).map (blockMatrix w) = List.ofFn (blockMatrix w) := by
    rw [List.map_ofFn]
    rfl
  rw [hmap] at hz
  have h₁ := (abs_le.1 (hz q)).1
  have h₂ := (abs_le.1 (hz t)).2
  change -(ζ * ulp p) ≤ logit w a b q - _ at h₁
  change logit w a b t - _ ≤ _ at h₂
  have hd : (vec p Z : Token → ℝ) t + (ζ + ζ) * ulp p < (vec p Z : Token → ℝ) q := by
    have hr : (at' Z t.val : ℝ) + (ζ + ζ) < at' Z q.val := by exact_mod_cast Nat.le_of_ble_eq_true h
    change dec p (p + 10) (at' Z t.val) + _ < dec p (p + 10) (at' Z q.val)
    have e (D : ℕ) : dec p (p + 10) D = ((D : ℝ) - 2 ^ (p + 10)) * ulp p := by
      unfold dec ulp
      ring
    rw [e, e, ← add_mul]
    exact mul_lt_mul_of_pos_right (by linarith) (ulp_pos p)
  linarith

/-- One wrong held-out row. -/
theorem Reached.not_perfect {t T st N p : ℕ} {S : State} {net : Net} {i a q : ℕ} (h : Reached t T st N p S)
    (hd : dataK p S.net = true) (hk : packedK p S.net net = true) (hw : wrongK p T net i a q = true) :
    ¬ PerfectAt (fast 4 421) t := by
  rintro ⟨s', hrun', hperf⟩
  obtain ⟨s, hrun, hT, -, -, hS⟩ := h
  rw [hrun] at hrun'
  obtain rfl := Option.some.inj hrun'
  have hnet := packedK_spec (dataK_spec hS.weightNear hd) hk
  obtain ⟨h₁, hw⟩ := of_guard hw
  obtain ⟨h₂, hw⟩ := of_guard hw
  obtain ⟨h₃, hw⟩ := of_guard hw
  have hi : i < 4656 := Nat.le_of_ble_eq_true h₁
  have ha : a < 97 := Nat.le_of_ble_eq_true h₂
  have hq : q < 97 := Nat.le_of_ble_eq_true h₃
  rw [forceL_eq] at hw
  have hslot : slotN T (Nat.add 4656 i) = (heldoutSlot s.table ⟨i, hi⟩).val := by
    change slotN T (4656 + i) = _
    rw [hT, slotN_packF (orderFn_lt (by norm_num) s.table) (show 4656 + i < 9312 by omega)]
    exact orderFn_of_lt s.table _
  rw [hslot] at hw
  set slot := heldoutSlot s.table ⟨i, hi⟩
  rw [force_eq, force_eq] at hw
  obtain ⟨h₄, hw⟩ := of_guard hw
  have hquot := quotient_of_mul (slot := slot) ha (Nat.eq_of_beq_eq_true h₄)
  have hlt := rivalK_spec hnet (a := (Reference.operands slot).1) (b := (Reference.operands slot).2) (t := ⟨a, ha⟩) (q := ⟨q, hq⟩) hw
  have hp := hperf ⟨i, hi⟩
  change Grokking.Protocol.predict (logit s.weights (Reference.operands slot).1 (Reference.operands slot).2) = Reference.quotient (Reference.operands slot) at hp
  rw [hquot, Grokking.Protocol.predict_eq_iff] at hp
  exact absurd hlt (not_lt.2 (hp.1 ⟨q, hq⟩))

end

end Transformer.Rotate90.CapriNano
