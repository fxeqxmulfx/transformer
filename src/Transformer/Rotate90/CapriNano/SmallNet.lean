module

public import Transformer.Rotate90.CapriNano.Assemble

/-!
# Closed instances on a small net

All weights are one, but the row of token 2 in the table is twice that. At 64
fractional bits the digits are exact, and the programs are evaluated.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural

noncomputable section

/-- The weights. -/
def smallWeights : Paired.Weights 16 4 := fun i => Sum.elim (fun k => if k.1.val = 2 then 2 else 1) (fun _ => 1) i

/-- A row of ones, in digits. -/
def oneRow : List ℕ := List.replicate 32 (2 ^ 74 + 2 ^ 64)

/-- The table, in digits. -/
def smallTable : List (List ℕ) := List.replicate 2 oneRow ++ List.replicate 32 (2 ^ 74 + 2 * 2 ^ 64) :: List.replicate 94 oneRow

/-- A layer, in digits. -/
def smallLayer : LayerData := ⟨List.replicate 32 oneRow, 0, 40 * 2 ^ 32⟩

/-- The data of the weights. -/
def smallData : NetData :=
  ⟨6521908912666391106, 1518500250, 8, 8, smallTable, List.replicate 97 0, 0, 12 * 2 ^ 32, List.replicate 4 smallLayer⟩

/-- The columns of a matrix. -/
def columnsOf (A : List (List ℕ)) : List (List ℕ) := (List.range 32).map fun j => A.map fun r => r.getD j 0

/-- The packed weights. -/
def smallNet : Net :=
  ⟨6521908912666391106, 1518500250, 8, 8, ⟨smallTable.map (pack 160), (columnsOf smallTable).map List.sum,
    (columnsOf smallTable).map (pack 160), smallTable.map List.sum, 0, 12 * 2 ^ 32⟩, smallTable, List.replicate 97 0,
    List.replicate 4 ⟨smallLayer.mat.map (pack 160), (columnsOf smallLayer.mat).map List.sum,
      (columnsOf smallLayer.mat).map (pack 160), smallLayer.mat.map List.sum, 0, 40 * 2 ^ 32⟩⟩

theorem small_dataK : dataK 64 smallData = true := by decide +kernel

theorem small_packedK : packedK 64 smallData smallNet = true := by decide +kernel

theorem small_rowK : rowK 64 smallNet 6 3 2 (fun _ => true) = true := by decide +kernel

theorem small_heldK : heldK 64 smallNet [578] [2] = true := by decide +kernel

private theorem dec_two : dec 64 (64 + 10) (2 ^ 74 + 2 * 2 ^ 64) = 2 := by
  norm_num [dec]

theorem dec_one_small : dec 64 (64 + 10) (2 ^ 74 + 2 ^ 64) = 1 := by
  norm_num [dec]

private theorem small_table (q : Token) (i : Channel) : at' (row smallTable (idx q)) (idx i) =
    if q.val = 2 then 2 ^ 74 + 2 * 2 ^ 64 else 2 ^ 74 + 2 ^ 64 := by
  have h : ∀ q : Fin 97, ∀ i : Fin 32, at' (row smallTable q.val) i.val =
      if q.val = 2 then 2 ^ 74 + 2 * 2 ^ 64 else 2 ^ 74 + 2 ^ 64 := by decide +kernel
  exact h q ⟨idx i, idx_lt i⟩

private theorem small_matrix (i j : Channel) : at' (row smallLayer.mat (idx i)) (idx j) = 2 ^ 74 + 2 ^ 64 := by
  have h : ∀ i j : Fin 32, at' (row smallLayer.mat i.val) j.val = 2 ^ 74 + 2 ^ 64 := by decide +kernel
  exact h ⟨idx i, idx_lt i⟩ ⟨idx j, idx_lt j⟩

theorem zero_nrm {ι : Type*} [Fintype ι] : nrm (fun _ : ι => (0 : ℝ)) = 0 := by simp [nrm]

private theorem small_mat : IsMat 64 32 32 smallLayer.mat := by
  have h : rowsOkK 64 smallLayer.mat = true := by decide +kernel
  exact (shapeK_spec (p := 64) (d := smallData) (by decide +kernel)).2.2 smallLayer (by simp [smallData])

theorem small_weightNear : WeightNear 64 smallData smallWeights := by
  have hr (q : Token) : at' smallData.radii q.val = 0 := by
    have h : ∀ q : Fin 97, at' smallData.radii q.val = 0 := by decide +kernel
    exact h q
  refine ⟨fun q => ?_, by decide +kernel, fun l hl => ?_, ?_⟩
  · have e : (fun i => embedding smallWeights q i - tab 64 smallData.table q i) = fun _ => 0 := by
      funext i
      change (if q.val = 2 then (2 : ℝ) else 1) - dec 64 (64 + 10) (at' (row smallTable (idx q)) (idx i)) = 0
      rw [small_table]
      split
      · rw [dec_two, sub_self]
      · rw [dec_one_small, sub_self]
    rw [e, zero_nrm, hr, Nat.cast_zero, zero_mul]
  · obtain rfl : l = smallLayer := List.eq_of_mem_replicate (n := 4) hl
    exact small_mat
  · have hl (t : Fin (4 : ℕ+)) : frob (fun i j => blockMatrix smallWeights t i j - (matv 64 smallLayer.mat i j : ℝ)) ≤
        smallLayer.radius * ulp 64 := by
      have e : (fun i j => blockMatrix smallWeights t i j - (matv 64 smallLayer.mat i j : ℝ)) = fun _ _ => 0 := by
        funext i j
        change (1 : ℝ) - dec 64 (64 + 10) (at' (row smallLayer.mat (idx i)) (idx j)) = 0
        rw [small_matrix, dec_one_small, sub_self]
      rw [e]
      simp [frob, smallLayer]
    exact List.Forall₂.cons (hl 0) (List.Forall₂.cons (hl 1) (List.Forall₂.cons (hl 2) (List.Forall₂.cons (hl 3) List.Forall₂.nil)))

theorem small_dataNear : DataNear 64 smallData smallWeights := dataK_spec small_weightNear small_dataK

theorem small_netNear : NetNear 64 smallNet smallWeights := packedK_spec small_dataNear small_packedK

/-- The table, the matrices and a row of the net. -/
example : ∃ net, NetNear 64 net smallWeights ∧ true = true :=
  netK_spec small_dataNear (k := fun _ => true) (by decide +kernel)

example : Near 64 (at' smallNet.radii 2) (row smallNet.rows 2) (embedding smallWeights 2) := embedding_near small_netNear 2

example : ∃ R, RowNear 64 R smallWeights 6 3 ∧ true = true :=
  rowK_spec small_netNear (a := 6) (b := 3) (t := 2)
    (quotient_of_mul (slot := 578) (by norm_num) (by decide)) (k := fun _ => true) small_rowK

example : Grokking.Protocol.predict (logit smallWeights (Reference.operands 578).1 (Reference.operands 578).2) =
    Reference.quotient (Reference.operands 578) := heldK_spec small_netNear [578] (ts := [2]) small_heldK 578 (by decide)

example : ∃ Rs, RowsNear 64 smallWeights Rs [578] ∧ true = true :=
  rowsK_spec small_netNear [578] (ts := [2]) (k := fun _ => true) (by decide +kernel)

example : Reference.quotient (Reference.operands 578) = ⟨2, by norm_num⟩ := quotient_of_mul (slot := 578) (by norm_num) (by decide)

end

end Transformer.Rotate90.CapriNano
