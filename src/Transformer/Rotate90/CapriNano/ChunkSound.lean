module

public import Transformer.Rotate90.CapriNano.Chunk

/-!
# Soundness of a chunk's gradient
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural

noncomputable section

variable {depth : ℕ+}

private theorem layerGradsK_spec {p : ℕ} {Rs : List RowOut} (gs : List (List (List ℕ))) : ∀ {rs : List ℕ} {l : ℕ},
    layerGradsK p Rs gs rs l = true → ∀ j, j < gs.length →
    (packK p 32 (mapR (fun R => Outer.right (outerAt (l + j) R)) Rs) fun Xs s =>
      columnsK 32 (mapR (fun R => Outer.left (outerAt (l + j) R)) Rs) fun C => combsK p Xs s C (nth [] gs j)) = true ∧
    outerRadius (l + j) Rs ≤ at' rs j := by
  induction gs with
  | nil => exact fun _ j hj => absurd hj (Nat.not_lt_zero j)
  | cons g gs ih =>
    intro rs l h j hj
    cases rs with
    | nil => exact absurd h Bool.false_ne_true
    | cons r rs =>
      obtain ⟨h₁, h⟩ := of_guard h
      obtain ⟨h₂, h⟩ := of_guard h
      cases j with
      | zero => exact ⟨h₁, Nat.le_of_ble_eq_true h₂⟩
      | succ j =>
        have := ih h j (by simpa using hj)
        rw [show l + 1 + j = l + (j + 1) by ring] at this
        exact this

private theorem sum_slots {α : Type*} (f : α → ℝ) (d : α) (l : List α) : (l.map f).sum = ∑ r : Fin l.length, f (l.getD r.val d) := by
  rw [← sum_range_getD f d l]
  exact (Fin.sum_univ_eq_sum_range (fun k => f (l.getD k d)) l.length).symm

private theorem layerGrad_near {p : ℕ} {w : Paired.Weights 16 depth} {Rs : List RowOut} {slots : List (Fin 9312)}
    (h : RowsNear p w Rs slots) (hlen : Rs.length ≤ 256) {g : List (List ℕ)} {r : ℕ} (l : Fin depth)
    (hk : (packK p 32 (mapR (fun R => Outer.right (outerAt l.val R)) Rs) fun Xs s =>
      columnsK 32 (mapR (fun R => Outer.left (outerAt l.val R)) Rs) fun C => combsK p Xs s C g) = true)
    (hr : outerRadius l.val Rs ≤ r) : frob (fun i j : Channel => (slots.map fun slot =>
      rowGradient w (Reference.operands slot).1 (Reference.operands slot).2 (.inr (l, i, j))).sum - matv p g i j) ≤ r * ulp p := by
  simp only [mapR_eq] at hk
  obtain ⟨Xs, s, hZ, hP, hk⟩ := packK_spec _ hk
  obtain ⟨C, hC, hCL, hk⟩ := columnsK_spec 32 hk
  rw [List.length_map] at hZ hCL
  have hm : Rs.length = slots.length := h.length_eq
  have hgetD {f : RowOut → List ℕ} {i : ℕ} (hi : i < Rs.length) : row (Rs.map f) i = f Rs[i] := by
    rw [row, List.getD_eq_getElem _ _ (by rwa [List.length_map]), List.getElem_map]
  have hrow (k : Fin Rs.length) : ∃ n z : Channel → ℝ, OuterNear p (outerAt l.val Rs[k.val]) n z ∧
      ∀ i j, rowGradient w (Reference.operands (slots.getD k.val 0)).1 (Reference.operands (slots.getD k.val 0)).2 (.inr (l, i, j)) =
        n i * z j := by
    have hks : k.val < slots.length := hm ▸ k.isLt
    have hR := h.get k.isLt hks
    have hlt : l.val < Rs[k.val].outers.length := by
      rw [show Rs[k.val].outers.length = depth from hR.length]
      exact l.isLt
    obtain ⟨n, z, hnz, he⟩ := hR.matrices l hlt
    refine ⟨n, z, ?_, ?_⟩
    · rw [outerAt, nth_eq, List.getD_eq_getElem _ _ hlt]
      exact hnz
    · rw [List.getD_eq_getElem _ _ hks]
      exact he
  choose n z hnz he using hrow
  have hL : ∀ r ∈ Rs.map fun R => (outerAt l.val R).left, Digits (p + 10) r := by
    intro r hr
    obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hr
    rw [List.length_map] at hj
    rw [List.getElem_map]
    exact (hnz ⟨j, hj⟩).left.2
  obtain ⟨-, hf⟩ := outers_near (p := p) (m := Rs.length) (n := n) (z := z)
    (ρ := fun k => (outerAt l.val Rs[k.val]).radius) (by omega) (List.length_map _) hL hC hCL hZ hP (fun k => by
      rw [hgetD k.isLt, hgetD k.isLt]
      exact (hnz k).near) hk
  have hsum : ∑ k : Fin Rs.length, (outerAt l.val Rs[k.val]).radius = (Rs.map fun R => (outerAt l.val R).radius).sum := by
    rw [← Fin.sum_univ_getElem (Rs.map fun R => (outerAt l.val R).radius)]
    refine Fintype.sum_equiv (finCongr (List.length_map _).symm) _ _ fun k => ?_
    simp
  rw [hsum] at hf
  have e : (fun i j : Channel => (slots.map fun slot =>
      rowGradient w (Reference.operands slot).1 (Reference.operands slot).2 (.inr (l, i, j))).sum - matv p g i j) =
      fun i j => ∑ k, n k i * z k j - (matv p g : Channel → Channel → ℝ) i j := by
    funext i j
    rw [sum_slots _ 0 slots]
    congr 1
    refine Fintype.sum_equiv (finCongr hm.symm) _ _ fun k => ?_
    exact he (finCongr hm.symm k) i j
  rw [e]
  refine hf.trans (mul_le_mul_of_nonneg_right ?_ (ulp_pos p).le)
  rw [outerRadius_eq] at hr
  exact_mod_cast hr

theorem chunkK_spec {p : ℕ} {net : Net} {w : Paired.Weights 16 depth} (hnet : NetNear p net w) {slots : List (Fin 9312)}
    {ss ts : List ℕ} (hs : ss = slots.map Fin.val) {g : GradData} (h : chunkK p depth net ss ts g = true) :
    GradNear p g w slots := by
  unfold chunkK at h
  obtain ⟨h₁, h⟩ := of_guard h
  rw [hs] at h
  obtain ⟨Rs, hRs, h⟩ := rowsK_spec hnet slots h
  obtain ⟨h₂, h⟩ := of_guard h
  obtain ⟨h₃, h⟩ := of_guard h
  have hlen : Rs.length ≤ 256 := by
    have := Nat.le_of_ble_eq_true h₁
    rw [lenL_eq, hs, List.length_map, ← hRs.length_eq] at this
    exact this
  have hgl := Nat.eq_of_beq_eq_true h₃
  rw [length_rec] at hgl
  refine ⟨fun q => tableGrad_near hRs hlen h₂ q, fun l => ?_⟩
  obtain ⟨hk, hr⟩ := layerGradsK_spec g.layers h l.val (by rw [hgl]; exact l.isLt)
  rw [zero_add] at hk hr
  exact layerGrad_near hRs hlen l hk hr

end

end Transformer.Rotate90.CapriNano
