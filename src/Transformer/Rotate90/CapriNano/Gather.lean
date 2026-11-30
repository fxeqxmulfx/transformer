module

public import Transformer.Rotate90.CapriNano.Dense
public import Transformer.Rotate90.CapriNano.BlockBack

/-!
# Sums of outer products on the grid

The sum over the rows of a chunk of `n ⊗ z` is one `linK` for each channel
of `n`, with that channel's digits over the rows as coefficients.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Finset Landscape.Neural

noncomputable section

/-- Equality of two lists of numerals. -/
def eqL (as : List ℕ) : List ℕ → Bool :=
  List.rec (motive := fun _ => List ℕ → Bool)
    (fun bs => List.rec (motive := fun _ => Bool) true (fun _ _ _ => false) bs)
    (fun a _ ih bs => List.rec (motive := fun _ => Bool) false (fun b bt _ => guard (Nat.beq a b) (ih bt)) bs) as

theorem eqL_spec (as : List ℕ) : ∀ {bs : List ℕ}, eqL as bs = true → as = bs := by
  induction as with
  | nil =>
    intro bs h
    cases bs with
    | nil => rfl
    | cons b bs => exact absurd h Bool.false_ne_true
  | cons a as ih =>
    intro bs h
    cases bs with
    | nil => exact absurd h Bool.false_ne_true
    | cons b bs =>
      obtain ⟨h₁, h₂⟩ := of_guard h
      rw [Nat.eq_of_beq_eq_true h₁, ih h₂]

/-- The combinations with the coefficient lists `cols` are the rows of `g`. -/
def combsK (p : ℕ) (Xs s : List ℕ) (cols : List (List ℕ)) : List (List ℕ) → Bool :=
  List.rec (motive := fun _ => List (List ℕ) → Bool)
    (fun g => List.rec (motive := fun _ => Bool) true (fun _ _ _ => false) g)
    (fun c _ ih g => List.rec (motive := fun _ => Bool) false (fun r gt _ =>
      guard (linK p (Nat.add p 10) (Nat.add (Nat.mul 2 p) 32) c Xs s fun out => eqL out r) (ih gt)) g) cols

private theorem combsK_spec {p m n : ℕ} {Z : List (List ℕ)} {Xs s : List ℕ} (hZ : IsMat p m n Z) (hP : Packed p n Z Xs s)
    (hm : m < 1024) (cols : List (List ℕ)) : ∀ {g : List (List ℕ)}, (∀ c ∈ cols, c.length = m ∧ Digits (p + 10) c) →
    combsK p Xs s cols g = true → IsMat p cols.length n g ∧
      ∀ i, i < cols.length → ∀ {ι κ : Type} [Fintype ι] [Fintype κ] [Enum ι n] [Enum κ m] (j : ι),
        |dense (matv p Z : κ → ι → ℝ) (vec p (row cols i)) j - vec p (row g i) j| ≤ ulp p := by
  induction cols with
  | nil =>
    intro g _ h
    cases g with
    | nil => exact ⟨⟨rfl, by simp, by simp⟩, fun i hi => absurd hi (Nat.not_lt_zero i)⟩
    | cons r g => exact absurd h Bool.false_ne_true
  | cons c cols ih =>
    intro g hc h
    cases g with
    | nil => exact absurd h Bool.false_ne_true
    | cons r g =>
      obtain ⟨h₁, h₂⟩ := of_guard h
      obtain ⟨hg, hv⟩ := ih (fun c hmem => hc c (List.mem_cons_of_mem _ hmem)) h₂
      obtain ⟨hcl, hcd⟩ := hc c List.mem_cons_self
      obtain ⟨out, hl, hd, -, he⟩ := linK_matv (κ := Fin m) (ι := Fin n) hZ hP hcl hcd hm h₁
      have hor := eqL_spec out he
      rw [hor] at hl hd
      refine ⟨⟨congrArg Nat.succ hg.length, ?_, ?_⟩, fun i hi => ?_⟩
      · intro x hx
        rcases List.mem_cons.1 hx with rfl | hx
        · exact hl
        · exact hg.width x hx
      · intro x hx
        rcases List.mem_cons.1 hx with rfl | hx
        · exact hd
        · exact hg.digits x hx
      · cases i with
        | zero =>
          intro ι κ _ _ _ _ j
          obtain ⟨out', -, -, hv', he'⟩ := linK_matv (κ := κ) (ι := ι) hZ hP hcl hcd hm h₁
          have := hv' j
          rwa [eqL_spec out' he'] at this
        | succ i => exact hv i (by simpa using hi)

theorem frob_le_of_abs_le {ι : Type*} [Fintype ι] [Enum ι 32] {A : ι → ι → ℝ} {c : ℝ} (hc : 0 ≤ c)
    (h : ∀ i j, |A i j| ≤ c) : frob A ≤ 32 * c := by
  have hs : ∑ i, ∑ j, A i j ^ 2 ≤ (32 * c) ^ 2 := by
    have h1 (i j : ι) : A i j ^ 2 ≤ c ^ 2 := sq_le_sq' (abs_le.1 (h i j)).1 (abs_le.1 (h i j)).2
    have h2 (i : ι) : ∑ j, A i j ^ 2 ≤ 32 * c ^ 2 := by
      have := sum_le_card_nsmul univ (fun j => A i j ^ 2) (c ^ 2) fun j _ => h1 i j
      rwa [card_univ, card_enum ι, nsmul_eq_mul] at this
    have h3 := sum_le_card_nsmul univ (fun i => ∑ j, A i j ^ 2) (32 * c ^ 2) fun i _ => h2 i
    rw [card_univ, card_enum ι, nsmul_eq_mul] at h3
    push_cast at h3
    nlinarith
  exact (Real.sqrt_le_sqrt hs).trans_eq (Real.sqrt_sq (by positivity))

private theorem frob_sum_le {ι κ : Type*} [Fintype ι] [Fintype κ] (f : κ → ι → ι → ℝ) :
    frob (fun i j => ∑ k, f k i j) ≤ ∑ k, frob (f k) := by
  classical
  induction (univ : Finset κ) using Finset.induction_on with
  | empty => simp [frob]
  | insert k s hk ih =>
    simp only [sum_insert hk]
    exact (frob_add_le _ _).trans (add_le_add_right ih _)

/-- The sum of outer products over the rows of a chunk. -/
theorem outers_near {p m : ℕ} {L Z C g : List (List ℕ)} {Xs s : List ℕ} {ρ : Fin m → ℕ} {n z : Fin m → Channel → ℝ}
    (hm : m < 1024) (hL : L.length = m) (hLd : ∀ r ∈ L, Digits (p + 10) r) (hC : C.length = 32)
    (hCL : ∀ j, j < 32 → (row C j).length = m ∧ ∀ i, i < m → at' (row C j) i = at' (row L i) j)
    (hZ : IsMat p m 32 Z) (hP : Packed p 32 Z Xs s)
    (hnear : ∀ r, frob (fun i j => n r i * z r j - vec p (row L r.val) i * vec p (row Z r.val) j) ≤ ρ r * ulp p)
    (h : combsK p Xs s C g = true) :
    IsMat p 32 32 g ∧ frob (fun i j => ∑ r, n r i * z r j - (matv p g : Channel → Channel → ℝ) i j) ≤
      ((∑ r, ρ r : ℕ) + 32) * ulp p := by
  have hu := ulp_pos p
  have hCm : ∀ c ∈ C, c.length = m ∧ Digits (p + 10) c := by
    intro c hc
    obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hc
    have hj32 : j < 32 := hC ▸ hj
    obtain ⟨h1, h2⟩ := hCL j hj32
    rw [row, List.getD_eq_getElem _ _ hj] at h1 h2
    refine ⟨h1, fun i => ?_⟩
    by_cases hi : i < m
    · rw [h2 i hi]
      have : row L i ∈ L := by
        rw [row, List.getD_eq_getElem _ _ (hL ▸ hi)]
        exact List.getElem_mem _
      exact hLd _ this j
    · rw [at', List.getD_eq_default _ _ (by omega)]
      positivity
  obtain ⟨hg, hv⟩ := combsK_spec hZ hP hm C hCm h
  rw [hC] at hg hv
  refine ⟨hg, ?_⟩
  have e : (fun i j => ∑ r, n r i * z r j - (matv p g : Channel → Channel → ℝ) i j) = fun i j =>
      (∑ r, (n r i * z r j - vec p (row L r.val) i * vec p (row Z r.val) j)) +
        ((∑ r : Fin m, vec p (row L r.val) i * vec p (row Z r.val) j) - (matv p g : Channel → Channel → ℝ) i j) := by
    funext i j
    rw [sum_sub_distrib]
    ring
  rw [e]
  refine (frob_add_le _ _).trans ?_
  have t₁ := (frob_sum_le fun (r : Fin m) i j => n r i * z r j - vec p (row L r.val) i * vec p (row Z r.val) j).trans
    (sum_le_sum fun r _ => hnear r)
  rw [← sum_mul] at t₁
  have t₂ := frob_le_of_abs_le (A := fun i j : Channel => (∑ r : Fin m, vec p (row L r.val) i * vec p (row Z r.val) j) -
    (matv p g : Channel → Channel → ℝ) i j) hu.le fun i j => by
      have := hv (idx i) (idx_lt i) (κ := Fin m) (ι := Channel) j
      have e2 : dense (matv p Z : Fin m → Channel → ℝ) (vec p (row C (idx i))) j =
          ∑ r : Fin m, vec p (row L r.val) i * vec p (row Z r.val) j := by
        refine sum_congr rfl fun r _ => ?_
        have hc := (hCL (idx i) (idx_lt i)).2 r.val r.isLt
        change dec p (p + 10) (at' (row C (idx i)) r.val) * _ = _
        rw [hc]
        rfl
      rwa [e2] at this
  push_cast
  linarith

end

end Transformer.Rotate90.CapriNano
