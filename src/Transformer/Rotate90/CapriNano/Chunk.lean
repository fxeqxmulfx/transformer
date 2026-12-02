module

public import Transformer.Rotate90.CapriNano.ChunkRows

/-!
# The gradient of a chunk of rows

`chunkK` checks claimed digits and radii of the sum of the rows' gradients.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural

noncomputable section

/-- Map the kept data of the rows. -/
def mapR {α : Type} (f : RowOut → α) (Rs : List RowOut) : List α :=
  List.rec (motive := fun _ => List α) [] (fun R _ ih => List.cons (f R) ih) Rs

/-- The factors of layer `l`. -/
def outerAt (l : ℕ) (R : RowOut) : Outer := nth (Outer.mk [] [] 0) (RowOut.outers R) l

/-- The radius of a layer's gradient, with 32 units for rounding. -/
def outerRadius (l : ℕ) (Rs : List RowOut) : ℕ :=
  List.rec (motive := fun _ => ℕ) 32 (fun R _ ih => Nat.add (Outer.radius (outerAt l R)) ih) Rs

/-- The gradients `gs` and radii `rs` of the layers from `l` on. -/
def layerGradsK (p : ℕ) (Rs : List RowOut) (gs : List (List (List ℕ))) : List ℕ → ℕ → Bool :=
  List.rec (motive := fun _ => List ℕ → ℕ → Bool) (fun _ _ => true)
    (fun g _ ih rs l => List.rec (motive := fun _ => Bool) false (fun r rt _ =>
      guard (packK p 32 (mapR (fun R => Outer.right (outerAt l R)) Rs) fun Xs s =>
        columnsK 32 (mapR (fun R => Outer.left (outerAt l R)) Rs) fun C => combsK p Xs s C g) <|
      guard (Nat.ble (outerRadius l Rs) r) <| ih rt (Nat.succ l)) rs) gs

/-- The gradient `g` and the radii `rs` of the table. -/
def tableGradK (p : ℕ) (Rs : List RowOut) (g : List (List ℕ)) (rs : List ℕ) : Bool :=
  packK p 32 (mapR (fun R => Top.hidden (RowOut.top R)) Rs) fun Xs s =>
  columnsK 97 (mapR (fun R => Top.cotangent (RowOut.top R)) Rs) fun ds =>
  columnsK 97 (mapR (fun R => Top.sizes (RowOut.top R)) Rs) fun as =>
  force (Nat.add (Nat.pow 2 (Nat.add p 10)) (Nat.pow 2 p)) fun one => tokensK p one Rs Xs s ds as g rs 0

/-- The claimed gradient of a chunk of rows. -/
structure GradData where
  table : List (List ℕ)
  tableRadii : List ℕ
  layers : List (List (List ℕ))
  layerRadii : List ℕ

/-- Check a chunk's gradient. -/
def chunkK (p depth : ℕ) (net : Net) (ss ts : List ℕ) (g : GradData) : Bool :=
  guard (Nat.ble (lenL ss) 256) <| rowsK p net ss ts fun Rs =>
  guard (tableGradK p Rs (GradData.table g) (GradData.tableRadii g)) <|
  guard (Nat.beq (List.rec (motive := fun _ => ℕ) 0 (fun _ _ ih => Nat.succ ih) (GradData.layers g)) depth) <|
  layerGradsK p Rs (GradData.layers g) (GradData.layerRadii g) 0

variable {depth : ℕ+}

/-- The claimed gradient is near the exact sum over the slots. -/
structure GradNear (p : ℕ) (g : GradData) (w : Paired.Weights 16 depth) (slots : List (Fin 9312)) : Prop where
  table : ∀ q : Token, nrm (fun i : Channel => (slots.map fun slot =>
    rowGradient w (Reference.operands slot).1 (Reference.operands slot).2 (.inl (q, i))).sum - tab p g.table q i) ≤
      at' g.tableRadii q.val * ulp p
  layers : ∀ l : Fin depth, frob (fun i j : Channel => (slots.map fun slot =>
    rowGradient w (Reference.operands slot).1 (Reference.operands slot).2 (.inr (l, i, j))).sum -
      matv p (nth [] g.layers l.val) i j) ≤ at' g.layerRadii l.val * ulp p

theorem mapR_eq {α : Type} (f : RowOut → α) (Rs : List RowOut) : mapR f Rs = Rs.map f := by
  induction Rs with
  | nil => rfl
  | cons R Rs ih =>
    rw [List.map_cons, ← ih]
    rfl

theorem outerRadius_eq (l : ℕ) (Rs : List RowOut) : outerRadius l Rs = (Rs.map fun R => (outerAt l R).radius).sum + 32 := by
  induction Rs with
  | nil => rfl
  | cons R Rs ih =>
    rw [List.map_cons, List.sum_cons, add_assoc, ← ih]
    rfl

private theorem RowNear.inputOk {p : ℕ} {R : RowOut} {w : Paired.Weights 16 depth} {a b : Token} (h : RowNear p R w a b) :
    InputOk p R := by
  obtain ⟨n, d, v, -, hv, hvr, -⟩ := h.embedding
  exact ⟨⟨hv.length, hv.digits⟩, hvr.length, hvr.digits⟩

private theorem RowNear.topOk {p : ℕ} {R : RowOut} {w : Paired.Weights 16 depth} {a b : Token} (h : RowNear p R w a b) :
    (R.top.hidden.length = 32 ∧ Digits (p + 10) R.top.hidden) ∧
      (R.top.cotangent.length = 97 ∧ Digits (p + 10) R.top.cotangent) ∧ R.top.sizes.length = 97 := by
  obtain ⟨n, d, v, hT, -⟩ := h.embedding
  exact ⟨hT.hidden, hT.cotangent, hT.sizes⟩

private theorem RowsNear.forall {p : ℕ} {w : Paired.Weights 16 depth} {Rs : List RowOut} {slots : List (Fin 9312)}
    (h : RowsNear p w Rs slots) {Q : RowOut → Prop} (hQ : ∀ {R : RowOut} {a b : Token}, RowNear p R w a b → Q R) :
    ∀ R ∈ Rs, Q R := by
  induction h with
  | nil => exact fun R hR => absurd hR List.not_mem_nil
  | cons hR _ ih =>
    intro R' hm
    rcases List.mem_cons.1 hm with rfl | hm
    · exact hQ hR
    · exact ih R' hm

theorem tableGrad_near {p : ℕ} {w : Paired.Weights 16 depth} {Rs : List RowOut} {slots : List (Fin 9312)}
    (h : RowsNear p w Rs slots) (hlen : Rs.length ≤ 256) {g : List (List ℕ)} {rs : List ℕ}
    (hk : tableGradK p Rs g rs = true) (q : Token) : nrm (fun i : Channel => (slots.map fun slot =>
      rowGradient w (Reference.operands slot).1 (Reference.operands slot).2 (.inl (q, i))).sum - tab p g q i) ≤ at' rs q.val * ulp p := by
  simp only [tableGradK, force_eq, mapR_eq] at hk
  obtain ⟨Xs, s, hH, hP, hk⟩ := packK_spec _ hk
  obtain ⟨ds, hds, hdv, hk⟩ := columnsK_spec 97 hk
  obtain ⟨as, has, hav, hk⟩ := columnsK_spec 97 hk
  rw [List.length_map] at hH hdv hav
  have hgetD {f : RowOut → List ℕ} {i : ℕ} (hi : i < Rs.length) : row (Rs.map f) i = f Rs[i] := by
    rw [row, List.getD_eq_getElem _ _ (by rwa [List.length_map]), List.getElem_map]
  have hdsd : ∀ d ∈ ds, d.length = Rs.length ∧ Digits (p + 10) d := by
    intro d hd
    obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hd
    obtain ⟨h1, h2⟩ := hdv j (hds ▸ hj)
    rw [row, List.getD_eq_getElem _ _ hj] at h1 h2
    refine ⟨h1, fun i => ?_⟩
    by_cases hi : i < Rs.length
    · rw [h2 i hi, hgetD hi]
      exact (RowsNear.forall h (fun hR => hR.topOk) _ (List.getElem_mem hi)).2.1.2 j
    · rw [at', List.getD_eq_default _ _ (by omega)]
      positivity
  obtain ⟨-, -, -, hr, hv⟩ := tokensK_spec hlen hH hP (RowsNear.forall h fun hR => hR.inputOk) ds hdsd hk
    q.val (by rw [hds]; exact q.isLt)
  rw [zero_add] at hr hv
  obtain ⟨ha1, ha2⟩ := hav q.val q.isLt
  rw [tokenRadius_eq q.val Rs ha1 fun i hi R hR => by
    rw [ha2 i hi, hgetD hi]
    rw [List.getElem?_eq_getElem hi, Option.some.injEq] at hR
    rw [hR]] at hr
  have hsum (i : ℕ) : combR p (p + 10) (row ds q.val) (Rs.map fun R => R.top.hidden) i +
      (Rs.map fun R => inputValue p q.val R i).sum = (Rs.map fun R => rowValue p q.val R i).sum := by
    have e : combR p (p + 10) (row ds q.val) (Rs.map fun R => R.top.hidden) i =
        (Rs.map fun R => dec p (p + 10) (at' R.top.cotangent q.val) * dec p (p + 10) (at' R.top.hidden i)).sum := by
      obtain ⟨h1, h2⟩ := hdv q.val q.isLt
      have hd0 : RowOut := ⟨0, 0, ⟨[], [], [], 0⟩, 0, [], [], []⟩
      rw [← sum_range_getD _ hd0, combR, h1]
      refine sum_congr rfl fun k hk => ?_
      have hk := mem_range.1 hk
      rw [h2 k hk, hgetD hk, List.getD_eq_getElem _ _ hk]
      change _ * dec p (p + 10) (at' (row (Rs.map fun R => R.top.hidden) k) i) = _
      rw [hgetD hk]
    rw [e, ← List.sum_map_add]
    rfl
  have t₁ := tokenRows_near q h
  have t₂ : nrm (fun i : Channel => (Rs.map fun R => rowValue p q.val R (idx i)).sum - tab p g q i) ≤ 6 * ulp p := by
    refine nrm_le_six (ulp_pos p).le fun i => ?_
    rw [← hsum]
    exact hv (idx i) (idx_lt i)
  have t := nrm_sub_le (fun i : Channel => (slots.map fun slot =>
    rowGradient w (Reference.operands slot).1 (Reference.operands slot).2 (.inl (q, i))).sum)
    (fun i => (Rs.map fun R => rowValue p q.val R (idx i)).sum) (tab p g q)
  refine (t.trans (add_le_add t₁ t₂)).trans ?_
  rw [← add_mul]
  refine mul_le_mul_of_nonneg_right ?_ (ulp_pos p).le
  exact_mod_cast hr

end

end Transformer.Rotate90.CapriNano
