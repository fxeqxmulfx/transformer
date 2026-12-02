module

public import Transformer.Rotate90.CapriNano.Select

/-!
# The gradient of the tied table over a chunk of rows
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural

noncomputable section

/-- The radius of token `q`'s gradient: the rows' radii and six units for rounding. -/
def tokenRadius (q : ℕ) (Rs : List RowOut) : List ℕ → ℕ :=
  List.rec (motive := fun _ => List ℕ → ℕ) (fun _ => 6)
    (fun R _ ih as => List.rec (motive := fun _ => ℕ) 6 (fun a at' _ =>
      Nat.add (Nat.add (Nat.add (mulUp (Top.scale (RowOut.top R)) a) 17)
        (Nat.add (pick (Nat.beq (RowOut.left R) q) (RowOut.radius R) 0)
          (pick (Nat.beq (RowOut.right R) q) (RowOut.radius R) 0))) (ih at')) as) Rs

/-- The gradient rows `g` and radii `rs` of the tokens from `q` on. -/
def tokensK (p one : ℕ) (Rs : List RowOut) (Xs s : List ℕ) (ds : List (List ℕ)) :
    List (List ℕ) → List (List ℕ) → List ℕ → ℕ → Bool :=
  List.rec (motive := fun _ => List (List ℕ) → List (List ℕ) → List ℕ → ℕ → Bool) (fun _ _ _ _ => true)
    (fun d _ ih as gs rs q => List.rec (motive := fun _ => Bool) false (fun a at' _ =>
      List.rec (motive := fun _ => Bool) false (fun g gt _ => List.rec (motive := fun _ => Bool) false (fun r rt _ =>
        guard (selK p one q d Xs s Rs fun c Xs s =>
          linK p (Nat.add p 10) (Nat.add (Nat.mul 2 p) 32) c Xs s fun out => eqL out g) <|
        guard (Nat.ble (tokenRadius q Rs a) r) <| ih at' gt rt (Nat.succ q)) rs) gs) as) ds

/-- One row's radius for token `q`. -/
def rowRadius (q : ℕ) (R : RowOut) : ℕ :=
  mulUp R.top.scale (at' R.top.sizes q) + 17 + ((if R.left = q then R.radius else 0) + if R.right = q then R.radius else 0)

theorem tokenRadius_eq (q : ℕ) (Rs : List RowOut) : ∀ {as : List ℕ}, as.length = Rs.length →
    (∀ i, i < Rs.length → ∀ R, Rs[i]? = some R → at' as i = at' R.top.sizes q) →
    tokenRadius q Rs as = (Rs.map (rowRadius q)).sum + 6 := by
  induction Rs with
  | nil => exact fun _ _ => rfl
  | cons R Rs ih =>
    intro as hlen h
    cases as with
    | nil => simp at hlen
    | cons a as =>
      have h0 : a = at' R.top.sizes q := h 0 (by simp) R rfl
      have hih := ih (as := as) (by simpa using hlen) fun i hi R' hR' => h (i + 1) (by simpa using hi) R' hR'
      have hb (a : ℕ) : Nat.beq a q = true ↔ a = q := ⟨Nat.eq_of_beq_eq_true, fun h => h ▸ Nat.beq_refl a⟩
      change mulUp R.top.scale a + 17 + (pick (Nat.beq R.left q) R.radius 0 + pick (Nat.beq R.right q) R.radius 0) +
        tokenRadius q Rs as = _
      rw [hih, List.map_cons, List.sum_cons, h0, pick_eq, pick_eq, rowRadius]
      simp only [hb]
      omega

/-- What a row adds to the gradient of token `q`, on the grid. -/
def rowValue (p q : ℕ) (R : RowOut) (i : ℕ) : ℝ :=
  dec p (p + 10) (at' R.top.cotangent q) * dec p (p + 10) (at' R.top.hidden i) + inputValue p q R i

variable {depth : ℕ+}

private theorem rowValue_near {p : ℕ} {R : RowOut} {w : Paired.Weights 16 depth} {a b : Token} (h : RowNear p R w a b)
    (q : Token) : nrm (fun i : Channel => rowGradient w a b (.inl (q, i)) - rowValue p q.val R (idx i)) ≤
      rowRadius q.val R * ulp p := by
  obtain ⟨n, d, v, hT, hv, hvr, he⟩ := h.embedding
  have hu := ulp_pos p
  have hL : (R.left = q.val) ↔ q = a := by rw [h.left, Fin.ext_iff, eq_comm]
  have hB : (R.right = q.val) ↔ q = b := by rw [h.right, Fin.ext_iff, eq_comm]
  have e : (fun i : Channel => rowGradient w a b (.inl (q, i)) - rowValue p q.val R (idx i)) = fun i =>
      (n i * d q - vec p R.top.hidden i * (vec p R.top.cotangent : Token → ℝ) q) +
        ((if q = a then 1 else 0) * (v i - vec p R.input i) +
          (if q = b then 1 else 0) * (-rotate90 v i - vec p R.inputBack i)) := by
    funext i
    rw [he, rowValue, inputValue, inputAdjoint]
    simp only [hL, hB]
    change _ - ((vec p R.top.cotangent : Token → ℝ) q * (vec p R.top.hidden : Channel → ℝ) i +
      ((if q = a then (vec p R.input : Channel → ℝ) i else 0) + if q = b then (vec p R.inputBack : Channel → ℝ) i else 0)) = _
    split <;> split <;> ring
  rw [e]
  refine (nrm_add_le _ _).trans ((add_le_add (hT.near q) (nrm_add_le _ _)).trans ?_)
  have key (c : Prop) [Decidable c] {x : ℝ} (hx : x ≤ R.radius * ulp p) :
      |(if c then (1 : ℝ) else 0)| * x ≤ ((if c then R.radius else 0 : ℕ) : ℝ) * ulp p := by
    split
    · rwa [abs_one, one_mul]
    · rw [abs_zero, zero_mul, Nat.cast_zero, zero_mul]
  rw [nrm_mul, nrm_mul, rowRadius]
  simp only [hL, hB]
  refine (add_le_add le_rfl (add_le_add (key (q = a) hv.near) (key (q = b) hvr.near))).trans_eq ?_
  push_cast
  ring

theorem tokenRows_near {w : Paired.Weights 16 depth} {p : ℕ} (q : Token) {Rs : List RowOut} {slots : List (Fin 9312)}
    (h : List.Forall₂ (fun R slot => RowNear p R w (Reference.operands slot).1 (Reference.operands slot).2) Rs slots) :
    nrm (fun i : Channel => (slots.map fun slot =>
      rowGradient w (Reference.operands slot).1 (Reference.operands slot).2 (.inl (q, i))).sum -
        (Rs.map fun R => rowValue p q.val R (idx i)).sum) ≤ ((Rs.map (rowRadius q.val)).sum : ℕ) * ulp p := by
  induction h with
  | nil => simp [nrm]
  | @cons R slot Rs slots hR _ ih =>
    simp only [List.map_cons, List.sum_cons, add_sub_add_comm]
    refine (nrm_add_le _ _).trans ((add_le_add (rowValue_near hR q) ih).trans_eq ?_)
    push_cast
    ring

theorem sum_range_getD {α : Type*} (f : α → ℝ) (d : α) (l : List α) :
    ∑ k ∈ range l.length, f (l.getD k d) = (l.map f).sum := by
  induction l with
  | nil => simp
  | cons a l ih =>
    rw [List.length_cons, sum_range_succ', List.map_cons, List.sum_cons, ← ih, add_comm]
    rfl

/-- The gradient rows of all tokens. -/
theorem tokensK_spec {p : ℕ} {Rs : List RowOut} {H : List (List ℕ)} {Xs s : List ℕ} (hRs : Rs.length ≤ 256)
    (hH : IsMat p Rs.length 32 H) (hP : Packed p 32 H Xs s) (hok : ∀ R ∈ Rs, InputOk p R)
    (ds : List (List ℕ)) : ∀ {as gs : List (List ℕ)} {rs : List ℕ} {q : ℕ},
    (∀ d ∈ ds, d.length = Rs.length ∧ Digits (p + 10) d) →
    tokensK p (2 ^ (p + 10) + 2 ^ p) Rs Xs s ds as gs rs q = true →
    ∀ j, j < ds.length → (row gs j).length = 32 ∧ Digits (p + 10) (row gs j) ∧ j < gs.length ∧
      tokenRadius (q + j) Rs (row as j) ≤ at' rs j ∧
      ∀ i, i < 32 → |combR p (p + 10) (row ds j) H i + (Rs.map fun R => inputValue p (q + j) R i).sum -
        dec p (p + 10) (at' (row gs j) i)| ≤ ulp p := by
  induction ds with
  | nil => exact fun _ _ j hj => absurd hj (Nat.not_lt_zero j)
  | cons d ds ih =>
    intro as gs rs q hd h j hj
    rcases as with _ | ⟨a, as⟩
    · exact absurd h Bool.false_ne_true
    rcases gs with _ | ⟨g, gs⟩
    · exact absurd h Bool.false_ne_true
    rcases rs with _ | ⟨r, rs⟩
    · exact absurd h Bool.false_ne_true
    obtain ⟨h₁, h⟩ := of_guard h
    obtain ⟨h₂, h⟩ := of_guard h
    obtain ⟨hdl, hdd⟩ := hd d List.mem_cons_self
    cases j with
    | zero =>
      have hC : Combo p Rs.length d Xs s H :=
        ⟨by rw [hH.length]; exact hH, hP, hdl.trans hH.length.symm, hdd, hH.length.le⟩
      obtain ⟨as', Xs', s', M', hM', hc, hl⟩ := selK_spec hC Rs hok h₁
      obtain ⟨hgl, hgd, hgv⟩ := combo_row hM' (by omega) hl
      refine ⟨hgl, hgd, Nat.succ_pos _, Nat.le_of_ble_eq_true h₂, fun i hi => ?_⟩
      have := hgv i hi
      rw [hc] at this
      exact this
    | succ j =>
      obtain ⟨k₁, k₂, k₃, k₄, k₅⟩ := ih (fun d' hm => hd d' (List.mem_cons_of_mem _ hm)) h j (by simpa using hj)
      rw [show q + 1 + j = q + (j + 1) by ring] at k₄ k₅
      exact ⟨k₁, k₂, Nat.succ_lt_succ k₃, k₄, k₅⟩

end

end Transformer.Rotate90.CapriNano
