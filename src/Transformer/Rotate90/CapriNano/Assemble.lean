module

public import Transformer.Rotate90.CapriNano.Finish
public import Transformer.Rotate90.CapriNano.Initial

/-!
# Checks in parts

The checks of an update are evaluated token by token and row by row; these
lemmas put the parts together. The last one ends the run.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Transformer.Grokking.FiniteRecovery.CapriMini

noncomputable section

private theorem guard_intro {a b : Bool} (ha : a = true) (hb : b = true) : guard a b = true := by
  rw [ha]
  exact hb

theorem allK_zero (f : ℕ → Bool) : allK f 0 = true := rfl

theorem allK_succ {f : ℕ → Bool} {n : ℕ} (h : f n = true) (hn : allK f n = true) : allK f (Nat.succ n) = true :=
  guard_intro h hn

/-- The radii of layer `l`. -/
def layerRadiiK (C : AdamConst) (Gs : List GradData) (Hs : List Hint) (S S' : State) (l : ℕ) : Bool :=
  force (radSum (fun g => nth 0 (GradData.layerRadii g) l) Gs) fun Rg =>
  radiiK C 32 (nth (Hint.mk 0 0 0 0 0) Hs l) (LayerData.radius (layerAt (State.net S) l)) (nth 0 (State.layerRm S) l)
    (nth 0 (State.layerRs S) l) Rg (LayerData.radius (layerAt (State.net S') l)) (nth 0 (State.layerRm S') l)
    (nth 0 (State.layerRs S') l)

theorem layerK_intro {C : AdamConst} {E : ℕ} {Gs : List GradData} {Hs : List Hint} {S S' : State} {l : ℕ}
    (h₁ : layerRadiiK C Gs Hs S S' l = true)
    (h₂ : allK (layerRowK C E Gs (nth (Hint.mk 0 0 0 0 0) Hs l) S S' l) 32 = true) : layerK C E Gs Hs S S' l = true := by
  unfold layerRadiiK at h₁
  unfold layerK
  rw [force_eq] at h₁ ⊢
  exact guard_intro h₁ h₂

/-- The checks of an update but those of its rows. -/
def updateHeadK (C : AdamConst) (E t : ℕ) (Gs : List GradData) (S' : State) : Bool :=
  guard (constK C E (Nat.succ t)) <|
  guard (Nat.beq (List.rec (motive := fun _ => ℕ) 0 (fun _ _ ih => Nat.succ ih) Gs) (AdamConst.chunks C)) <|
  shapeK (AdamConst.q C) (State.net S')

theorem updateK_intro {C : AdamConst} {E t : ℕ} {Gs : List GradData} {Ht Hl : List Hint} {S S' : State}
    (h₁ : updateHeadK C E t Gs S' = true) (h₂ : allK (tokenK C E Gs Ht S S') 97 = true)
    (h₃ : allK (layerK C E Gs Hl S S') 4 = true) : updateK C E t Gs Ht Hl S S' = true := by
  obtain ⟨g₁, g⟩ := of_guard h₁
  obtain ⟨g₂, g₃⟩ := of_guard g
  exact guard_intro g₁ (guard_intro g₂ (guard_intro g₃ (guard_intro h₂ h₃)))

theorem chunk_nil (p : ℕ) (net : Net) :
    List.Forall₂ (fun c g => ∃ ts, chunkK p 4 net c ts g = true) ([] : List (List ℕ)) ([] : List GradData) := List.Forall₂.nil

theorem chunk_cons {p : ℕ} {net : Net} {c ts : List ℕ} {g : GradData} {cs : List (List ℕ)} {Gs : List GradData}
    (h : chunkK p 4 net c ts g = true) (hs : List.Forall₂ (fun c g => ∃ ts, chunkK p 4 net c ts g = true) cs Gs) :
    List.Forall₂ (fun c g => ∃ ts, chunkK p 4 net c ts g = true) (c :: cs) (g :: Gs) :=
  List.Forall₂.cons ⟨ts, h⟩ hs

theorem held_nil (p : ℕ) (net : Net) : ∀ c ∈ ([] : List (List ℕ)), ∃ ts, heldK p net c ts = true :=
  fun _ hc => absurd hc List.not_mem_nil

theorem held_cons {p : ℕ} {net : Net} {c ts : List ℕ} {cs : List (List ℕ)} (h : heldK p net c ts = true)
    (hs : ∀ c ∈ cs, ∃ ts, heldK p net c ts = true) : ∀ c' ∈ c :: cs, ∃ ts, heldK p net c' ts = true := by
  intro c' hc
  rcases List.mem_cons.1 hc with rfl | hc
  · exact ⟨ts, h⟩
  · exact hs c' hc

theorem layers_mats {p : ℕ} {d : NetData} {A₀ A₁ A₂ A₃ : List (List ℕ)} (h₀ : SeedRows p 97 A₀) (h₁ : SeedRows p 129 A₁)
    (h₂ : SeedRows p 161 A₂) (h₃ : SeedRows p 193 A₃) (e₀ : (layerAt d 0).mat = A₀) (e₁ : (layerAt d 1).mat = A₁)
    (e₂ : (layerAt d 2).mat = A₂) (e₃ : (layerAt d 3).mat = A₃) :
    ∀ l, l < 4 → SeedRows p (97 + 32 * l) (layerAt d l).mat := by
  intro l hl
  match l with
  | 0 => rw [e₀]; exact h₀
  | 1 => rw [e₁]; exact h₁
  | 2 => rw [e₂]; exact h₂
  | 3 => rw [e₃]; exact h₃
  | l + 4 => omega

/-- The state after `t` updates answers all held-out rows. -/
def Solved (t : ℕ) : Prop := PerfectAt (fast 4 421) t

/-- No state before update `n` answers all held-out rows. -/
def NonePerfect (n : ℕ) : Prop := ∀ t, t < n → ¬ Solved t

theorem NonePerfect.zero : NonePerfect 0 := fun _ ht => absurd ht (Nat.not_lt_zero _)

theorem NonePerfect.succ {n : ℕ} (h : NonePerfect n) (hn : ¬ Solved n) : NonePerfect (Nat.succ n) := by
  intro t ht
  rcases Nat.lt_succ_iff_lt_or_eq.1 ht with ht | rfl
  · exact h t ht
  · exact hn

/-- The first perfect state. -/
theorem firstPerfect_of {n : ℕ} (hn : n ≤ 20000) (h : NonePerfect n) (hp : Solved n) :
    FirstPerfect (fast 4 421) n := ⟨hn, hp, h⟩

end

end Transformer.Rotate90.CapriNano
