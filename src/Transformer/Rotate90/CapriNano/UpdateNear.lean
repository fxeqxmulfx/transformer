module

public import Transformer.Rotate90.CapriNano.UpdateSound

/-!
# The state after one update
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural Transformer.Grokking.AdamW

noncomputable section

private theorem cardBound_channel : CardBound Channel 6 := by
  have e : Fintype.card Channel = 32 := by decide
  rw [CardBound, e]
  norm_num

private theorem cardBound_square : CardBound (Channel × Channel) 32 := by
  have e : Fintype.card Channel = 32 := by decide
  rw [CardBound, Fintype.card_prod, e]
  norm_num

variable {C : AdamConst} {E p t : ℕ} {S S' : State} {Gs : List GradData} {Ht Hl : List Hint}
  {o : Paired.Coordinate 16 4 → ScalarState} {ss : List (List (Fin 9312))}

/-- The exact next state. -/
def nextScalar (C : AdamConst) (o : Paired.Coordinate 16 4 → ScalarState) (batch : List (Fin 9312))
    (i : Paired.Coordinate 16 4) : ScalarState :=
  scalarNativeStep (9 / 10) (98 / 100) (1 / 100000000) (1 / 10000) (C.a / 100) (o i)
    (Paired.batchGradient batch (fun i => (o i).parameter) i)

/-- The sum of the rows' gradients. -/
def gradSum (o : Paired.Coordinate 16 4 → ScalarState) (batch : List (Fin 9312)) (i : Paired.Coordinate 16 4) : ℝ :=
  (batch.map fun slot => rowGradient (fun i => (o i).parameter) (Reference.operands slot).1 (Reference.operands slot).2 i).sum

private theorem nextScalar_eq (hclock : ∀ i, (o i).clock = t) (batch : List (Fin 9312)) (hB : batch.length = C.batch)
    (i : Paired.Coordinate 16 4) :
    (nextScalar C o batch i).parameter = (1 - C.a / 1000000) * (o i).parameter - C.a / 100 *
        (1 / (1 - (9 / 10) ^ (t + 1)) * (9 / 10 * (o i).moment + 1 / 10 * (gradSum o batch i / C.batch)) /
        (1 / Real.sqrt (1 - (98 / 100) ^ (t + 1)) *
          Real.sqrt (98 / 100 * (o i).variance + 2 / 100 * (gradSum o batch i / C.batch) ^ 2) + 1 / 100000000)) ∧
      (nextScalar C o batch i).moment = 9 / 10 * (o i).moment + 1 / 10 * (gradSum o batch i / C.batch) ∧
      (nextScalar C o batch i).variance = 98 / 100 * (o i).variance + 2 / 100 * (gradSum o batch i / C.batch) ^ 2 := by
  have hg : Paired.batchGradient batch (fun i => (o i).parameter) i = gradSum o batch i / C.batch := by
    rw [← batchAdjoint_eq, ← hB]
    rfl
  have ho : o i = ⟨(o i).parameter, (o i).moment, (o i).variance, t⟩ := by
    rw [← hclock i]
  have := native_step_eq t C.batch C.a (o i).parameter (o i).moment (o i).variance (gradSum o batch i)
  rw [← ho] at this
  rw [nextScalar, hg]
  exact this

private theorem tokenK_near (hS : StateNear p S t o) (hG : List.Forall₂ (fun g s => GradNear p g (fun i => (o i).parameter) s) Gs ss)
    (hp : p = C.q + C.s) (hC : constK C E (t + 1) = true) (hn : Gs.length = C.chunks) (hB : ss.flatten.length = C.batch)
    (hT : ∀ r ∈ S.net.table, r.length = 32) (q : Token) (h : tokenK C E Gs Ht S S' q.val = true) :
    GroupNear C.q (at' S'.net.radii q.val) (at' S'.tableRm q.val) (at' S'.tableRs q.val)
      (fun i : Channel => at' (row S'.net.table q.val) (idx i)) (fun i => at' (row S'.tableM q.val) (idx i))
      (fun i => at' (row S'.tableX q.val) (idx i)) (fun i => (nextScalar C o ss.flatten (.inl (q, i))).parameter)
      (fun i => (nextScalar C o ss.flatten (.inl (q, i))).moment) fun i => (nextScalar C o ss.flatten (.inl (q, i))).variance := by
  obtain ⟨gs, hgs, h⟩ := gsumK_spec _ Gs h
  rw [force_eq] at h
  obtain ⟨hr, h⟩ := of_guard h
  obtain ⟨hle, hR⟩ := radiiK_spec hr
  obtain ⟨hgl, hc⟩ := coordsK_spec _ h
  obtain ⟨⟨hB0, hcb, ha⟩, hκ, hε⟩ := constK_spec hC
  simp only [nth_eq] at hc hgl hR hle hgs
  have hW : (S.net.table.getD q.val []).length = 32 := by
    rw [List.getD_eq_getElem _ _ (by rw [hS.length]; exact q.isLt)]
    exact hT _ (List.getElem_mem _)
  rw [hW] at hgl hc
  have hgrad : nrm (fun i : Channel => gradSum o ss.flatten (.inl (q, i)) - sumDec p C.chunks (at' gs (idx i))) ≤
      (radSum (fun g => at' g.tableRadii q.val) Gs : ℕ) * ulp p := by
    have hs := chunkSum_near (fun slot (i : Channel) => rowGradient (fun i => (o i).parameter) (Reference.operands slot).1
      (Reference.operands slot).2 (.inl (q, i))) (fun g i => at' (row g.table q.val) (idx i)) (fun g => at' g.tableRadii q.val)
      (hG.imp fun g s hgs => hgs.table q)
    rw [hn] at hs
    rw [radSum_eq]
    refine le_trans (le_of_eq ?_) hs
    congr 1
    funext i
    rw [hgs (idx i) ((idx_lt i).trans_le hgl)]
    rfl
  have hmain := (hS.table q).weights hp hB0 hcb ha cardBound_channel hgrad hR hκ hε
    (fun i => (hc (idx i) (idx_lt i)).1) fun i => (hc (idx i) (idx_lt i)).2
  rw [Nat.sub_add_cancel hle] at hmain
  have he (i : Channel) := nextScalar_eq hS.clock ss.flatten hB (.inl (q, i))
  simp only [he]
  exact hmain

private theorem layerK_near (hS : StateNear p S t o) (hG : List.Forall₂ (fun g s => GradNear p g (fun i => (o i).parameter) s) Gs ss)
    (hp : p = C.q + C.s) (hC : constK C E (t + 1) = true) (hn : Gs.length = C.chunks) (hB : ss.flatten.length = C.batch)
    (l : Fin (4 : ℕ+)) (h : layerK C E Gs Hl S S' l.val = true) :
    GroupNear C.q (layerAt S'.net l.val).radius (at' S'.layerRm l.val) (at' S'.layerRs l.val)
      (fun k : Channel × Channel => at' (row (layerAt S'.net l.val).mat (idx k.1)) (idx k.2))
      (fun k => at' (row (nth [] S'.layersM l.val) (idx k.1)) (idx k.2))
      (fun k => at' (row (nth [] S'.layersX l.val) (idx k.1)) (idx k.2))
      (fun k => (nextScalar C o ss.flatten (.inr (l, k.1, k.2))).parameter)
      (fun k => (nextScalar C o ss.flatten (.inr (l, k.1, k.2))).moment)
      fun k => (nextScalar C o ss.flatten (.inr (l, k.1, k.2))).variance := by
  unfold layerK at h
  rw [force_eq] at h
  obtain ⟨hr, h⟩ := of_guard h
  obtain ⟨hle, hR⟩ := radiiK_spec hr
  have hrows := allK_spec h
  obtain ⟨⟨hB0, hcb, ha⟩, hκ, hε⟩ := constK_spec hC
  have hmem : layerAt S.net l.val ∈ S.net.layers := by
    have hl : l.val < S.net.layers.length := by
      rw [hS.count]
      exact l.isLt
    rw [layerAt, nth_eq, List.getD_eq_getElem _ _ hl]
    exact List.getElem_mem _
  have hmat := hS.mats _ hmem
  have hrow (i : Channel) : ∃ gs : List ℕ, (∀ j : Channel, at' gs (idx j) =
        (Gs.map fun g => at' (row (nth [] g.layers l.val) (idx i)) (idx j)).sum) ∧ ∀ j : Channel,
      momentK C (at' (row (nth [] S.layersM l.val) (idx i)) (idx j)) (at' (row (nth [] S.layersX l.val) (idx i)) (idx j))
        (at' gs (idx j)) (at' (row (nth [] S'.layersM l.val) (idx i)) (idx j))
        (at' (row (nth [] S'.layersX l.val) (idx i)) (idx j)) = true ∧
      weightK C E (nth (Hint.mk 0 0 0 0 0) Hl l.val).dmin (nth (Hint.mk 0 0 0 0 0) Hl l.val).qmax
        (at' (row (layerAt S.net l.val).mat (idx i)) (idx j)) (at' (row (nth [] S'.layersM l.val) (idx i)) (idx j))
        (at' (row (nth [] S'.layersX l.val) (idx i)) (idx j)) (at' (row (layerAt S'.net l.val).mat (idx i)) (idx j)) = true := by
    have hi := hrows (idx i) (idx_lt i)
    obtain ⟨gs, hgs, hi⟩ := gsumK_spec _ Gs hi
    obtain ⟨hgl, hc⟩ := coordsK_spec _ hi
    have hW : (nth [] (layerAt S.net l.val).mat (idx i)).length = 32 := by
      have hl : idx i < (layerAt S.net l.val).mat.length := by
        rw [hmat.length]
        exact idx_lt i
      rw [nth_eq, List.getD_eq_getElem _ _ hl]
      exact hmat.width _ (List.getElem_mem _)
    rw [hW] at hgl hc
    refine ⟨gs, fun j => ?_, fun j => ?_⟩
    · rw [hgs (idx j) ((idx_lt j).trans_le hgl)]
      simp only [nth_eq]
    · have := hc (idx j) (idx_lt j)
      simp only [nth_eq] at this ⊢
      exact this
  choose gs hgs hcoord using hrow
  simp only [nth_eq 0] at hle hR
  have hgrad : nrm (fun k : Channel × Channel => gradSum o ss.flatten (.inr (l, k.1, k.2)) -
      sumDec p C.chunks (at' (gs k.1) (idx k.2))) ≤ (radSum (fun g => at' g.layerRadii l.val) Gs : ℕ) * ulp p := by
    have hs := chunkSum_near (fun slot (k : Channel × Channel) => rowGradient (fun i => (o i).parameter)
      (Reference.operands slot).1 (Reference.operands slot).2 (.inr (l, k.1, k.2)))
      (fun g k => at' (row (nth [] g.layers l.val) (idx k.1)) (idx k.2)) (fun g => at' g.layerRadii l.val)
      (hG.imp fun g s hgs => by
        have := hgs.layers l
        rw [frob_eq_nrm] at this
        exact this)
    rw [hn] at hs
    rw [radSum_eq]
    refine le_trans (le_of_eq ?_) hs
    congr 1
    funext k
    rw [hgs k.1 k.2]
    rfl
  have hmain := (hS.layers l).weights hp hB0 hcb ha cardBound_square hgrad hR hκ hε
    (fun k => (hcoord k.1 k.2).1) fun k => (hcoord k.1 k.2).2
  rw [Nat.sub_add_cancel hle] at hmain
  have he (k : Channel × Channel) := nextScalar_eq hS.clock ss.flatten hB (.inr (l, k.1, k.2))
  simp only [he]
  exact hmain

/-- The state after an update from the gradients of the chunks of its batch. -/
theorem updateK_near (hS : StateNear p S t o) (hG : List.Forall₂ (fun g s => GradNear p g (fun i => (o i).parameter) s) Gs ss)
    (hp : p = C.q + C.s) (hB : ss.flatten.length = C.batch) (hT : ∀ r ∈ S.net.table, r.length = 32)
    (h : updateK C E t Gs Ht Hl S S' = true) : StateNear C.q S' (t + 1) (nextScalar C o ss.flatten) := by
  obtain ⟨hC, h⟩ := of_guard h
  obtain ⟨hn, h⟩ := of_guard h
  obtain ⟨hsh, h⟩ := of_guard h
  obtain ⟨ht, hl⟩ := of_guard h
  have hlen := Nat.eq_of_beq_eq_true hn
  rw [length_rec] at hlen
  obtain ⟨h₁, h₂, h₃⟩ := shapeK_spec hsh
  refine ⟨fun i => ?_, fun q => tokenK_near hS hG hp hC hlen hB hT q (allK_spec ht q.val q.isLt),
    fun l => layerK_near hS hG hp hC hlen hB l (allK_spec hl l.val l.isLt), h₁, h₂, h₃⟩
  change (o i).clock + 1 = t + 1
  rw [hS.clock i]

end

end Transformer.Rotate90.CapriNano
