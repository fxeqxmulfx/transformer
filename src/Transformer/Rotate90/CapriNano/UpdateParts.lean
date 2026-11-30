module

public import Transformer.Rotate90.CapriNano.Update

/-!
# The parts of an update's checks
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural

noncomputable section

private theorem un_spec {l : List ℕ} {k : ℕ → List ℕ → Bool} (h : un l k = true) : ∃ a t, l = a :: t ∧ k a t = true := by
  cases l with
  | nil => exact absurd h Bool.false_ne_true
  | cons a t => exact ⟨a, t, rfl, h⟩

theorem coordsK_spec {C : AdamConst} {E dmin qmax : ℕ} (Ws : List ℕ) : ∀ {Ms Xs gs Ws' Ms' Xs' : List ℕ},
    coordsK C E dmin qmax Ws Ms Xs gs Ws' Ms' Xs' = true → Ws.length ≤ gs.length ∧ ∀ i, i < Ws.length →
      momentK C (at' Ms i) (at' Xs i) (at' gs i) (at' Ms' i) (at' Xs' i) = true ∧
      weightK C E dmin qmax (at' Ws i) (at' Ms' i) (at' Xs' i) (at' Ws' i) = true := by
  induction Ws with
  | nil => exact fun _ => ⟨Nat.zero_le _, fun i hi => absurd hi (Nat.not_lt_zero i)⟩
  | cons W Ws ih =>
    intro Ms Xs gs Ws' Ms' Xs' h
    obtain ⟨M, Ms, rfl, h⟩ := un_spec h
    obtain ⟨X, Xs, rfl, h⟩ := un_spec h
    obtain ⟨g, gs, rfl, h⟩ := un_spec h
    obtain ⟨W', Ws', rfl, h⟩ := un_spec h
    obtain ⟨M', Ms', rfl, h⟩ := un_spec h
    obtain ⟨X', Xs', rfl, h⟩ := un_spec h
    obtain ⟨h₁, h⟩ := of_guard h
    obtain ⟨h₂, h⟩ := of_guard h
    obtain ⟨hl, hc⟩ := ih h
    refine ⟨Nat.succ_le_succ hl, fun i hi => ?_⟩
    cases i with
    | zero => exact ⟨h₁, h₂⟩
    | succ i => exact hc i (by simpa using hi)

private theorem zipAddK_le (xs : List ℕ) : ∀ {ys : List ℕ} {k : List ℕ → Bool}, zipAddK xs ys k = true → xs.length ≤ ys.length := by
  induction xs with
  | nil => exact fun _ => Nat.zero_le _
  | cons x xs ih =>
    intro ys k h
    cases ys with
    | nil => exact absurd h Bool.false_ne_true
    | cons y ys =>
      change force (Nat.add x y) (fun s => zipAddK xs ys fun l => k (List.cons s l)) = true at h
      rw [force_eq] at h
      exact Nat.succ_le_succ (ih h)

theorem gsumK_spec {n : ℕ} (f : GradData → List ℕ) (Gs : List GradData) : ∀ {k : List ℕ → Bool}, gsumK n f Gs k = true →
    ∃ out : List ℕ, (∀ i, i < out.length → at' out i = (Gs.map fun g => at' (f g) i).sum) ∧ k out = true := by
  induction Gs with
  | nil => exact fun h => ⟨_, fun i _ => (zerosL_spec n).2 i, h⟩
  | cons g Gs ih =>
    intro k h
    obtain ⟨acc, hacc, h⟩ := ih h
    have hle := zipAddK_le _ h
    obtain ⟨out, hl, ho, hk⟩ := zipAddK_spec _ h
    refine ⟨out, fun i hi => ?_, hk⟩
    rw [hl] at hi
    rw [ho i hi, hacc i (hi.trans_le hle), List.map_cons, List.sum_cons]

theorem radSum_eq (f : GradData → ℕ) (Gs : List GradData) : radSum f Gs = (Gs.map f).sum := by
  induction Gs with
  | nil => rfl
  | cons g Gs ih =>
    rw [List.map_cons, List.sum_cons, ← ih]
    rfl

theorem allK_spec {f : ℕ → Bool} {n : ℕ} (h : allK f n = true) : ∀ i, i < n → f i = true := by
  induction n with
  | zero => exact fun i hi => absurd hi (Nat.not_lt_zero i)
  | succ n ih =>
    obtain ⟨h₁, h⟩ := of_guard h
    intro i hi
    rcases Nat.lt_succ_iff_lt_or_eq.1 hi with hi | rfl
    · exact ih h i hi
    · exact h₁

theorem radiiK_spec {C : AdamConst} {c Rw Rm Rs Rg Rw' Rm' Rs' : ℕ} {H : Hint}
    (h : radiiK C c H Rw Rm Rs Rg Rw' Rm' Rs' = true) : c ≤ Rs' ∧
      RadiiOk C c Rw Rm Rs Rg Rw' Rm' (Rs' - c) H.dmin H.qmax H.dlow H.j1 H.j2 := by
  simp only [radiiK, force_eq] at h
  obtain ⟨h₁, h⟩ := of_guard h
  obtain ⟨h₂, h⟩ := of_guard h
  obtain ⟨h₃, h⟩ := of_guard h
  obtain ⟨h₄, h⟩ := of_guard h
  obtain ⟨h₅, h⟩ := of_guard h
  obtain ⟨h₆, h⟩ := of_guard h
  obtain ⟨h₇, h₈⟩ := of_guard h
  exact ⟨Nat.le_of_ble_eq_true h₁, Nat.le_of_ble_eq_true h₂, Nat.le_of_ble_eq_true h₃, Nat.le_of_ble_eq_true h₄,
    Nat.le_of_ble_eq_true h₅, Nat.le_of_ble_eq_true h₆, Nat.le_of_ble_eq_true h₇, Nat.le_of_ble_eq_true h₈⟩

private theorem rowsOkK_spec {p : ℕ} (A : List (List ℕ)) (h : rowsOkK p A = true) :
    ∀ r ∈ A, r.length = 32 ∧ Digits (p + 10) r := by
  induction A with
  | nil => exact fun r hr => absurd hr List.not_mem_nil
  | cons a A ih =>
    obtain ⟨h₁, h⟩ := of_guard h
    intro r hr
    rcases List.mem_cons.1 hr with rfl | hr
    · exact digitsOk_spec h₁
    · exact ih h r hr

private theorem matsOkK_spec {p : ℕ} (ls : List LayerData) (h : matsOkK p ls = true) : ∀ l ∈ ls, IsMat p 32 32 l.mat := by
  induction ls with
  | nil => exact fun l hl => absurd hl List.not_mem_nil
  | cons a ls ih =>
    obtain ⟨h₁, h⟩ := of_guard h
    obtain ⟨h₂, h⟩ := of_guard h
    intro l hl
    rcases List.mem_cons.1 hl with rfl | hl
    · have h₁ := Nat.eq_of_beq_eq_true h₁
      rw [length_rec] at h₁
      exact ⟨h₁, fun r hr => (rowsOkK_spec _ h₂ r hr).1, fun r hr => (rowsOkK_spec _ h₂ r hr).2⟩
    · exact ih h l hl

theorem shapeK_spec {p : ℕ} {d : NetData} (h : shapeK p d = true) :
    d.table.length = 97 ∧ d.layers.length = 4 ∧ ∀ l ∈ d.layers, IsMat p 32 32 l.mat := by
  obtain ⟨h₁, h⟩ := of_guard h
  obtain ⟨h₂, h⟩ := of_guard h
  have h₁ := Nat.eq_of_beq_eq_true h₁
  have h₂ := Nat.eq_of_beq_eq_true h₂
  rw [length_rec] at h₁ h₂
  exact ⟨h₁, h₂, matsOkK_spec _ h⟩

/-- The sums of the chunks' gradients, with the bias of each chunk. -/
theorem chunkSum_near {κ : Type*} [Fintype κ] {p : ℕ} (F : Fin 9312 → κ → ℝ) (δ : GradData → κ → ℕ) (ρ : GradData → ℕ)
    {Gs : List GradData} {ss : List (List (Fin 9312))}
    (h : List.Forall₂ (fun g s => nrm (fun k => (s.map fun slot => F slot k).sum - dec p (p + 10) (δ g k)) ≤ ρ g * ulp p) Gs ss) :
    nrm (fun k => (ss.flatten.map fun slot => F slot k).sum - sumDec p Gs.length (Gs.map fun g => δ g k).sum) ≤
      ((Gs.map ρ).sum : ℕ) * ulp p := by
  induction h with
  | nil =>
    have e : (fun k : κ => ((([] : List (List (Fin 9312))).flatten.map fun slot => F slot k).sum : ℝ) -
        sumDec p ([] : List GradData).length (([] : List GradData).map fun g => δ g k).sum) = fun _ => 0 := by
      funext k
      simp [sumDec]
    rw [e]
    simp [nrm]
  | @cons g s Gs ss hg _ ih =>
    have e : (fun k : κ => ((s :: ss).flatten.map fun slot => F slot k).sum -
        sumDec p (g :: Gs).length ((g :: Gs).map fun g => δ g k).sum) = fun k =>
          ((s.map fun slot => F slot k).sum - dec p (p + 10) (δ g k)) +
            ((ss.flatten.map fun slot => F slot k).sum - sumDec p Gs.length (Gs.map fun g => δ g k).sum) := by
      funext k
      rw [List.flatten_cons, List.map_append, List.sum_append, List.map_cons, List.sum_cons, List.length_cons]
      unfold sumDec dec ulp
      push_cast
      ring
    rw [e, List.map_cons, List.sum_cons, Nat.cast_add, add_mul]
    exact (nrm_add_le _ _).trans (add_le_add hg ih)

end

end Transformer.Rotate90.CapriNano
