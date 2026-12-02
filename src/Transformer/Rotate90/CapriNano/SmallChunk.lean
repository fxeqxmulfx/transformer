module

public import Transformer.Rotate90.CapriNano.SmallRow
public import Transformer.Rotate90.CapriNano.SmallUpdate

/-!
# Closed instances on a chunk

Combinations of the vector of ones, one row of the small net, and a chunk
without rows.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural

noncomputable section

/-- A combination of one vector. -/
theorem small_combo : ∃ Xs s, Combo 64 1 [2 ^ 74 + 2 ^ 64] Xs s [oneRow] ∧
    linK 64 (Nat.add 64 10) (Nat.add (Nat.mul 2 64) 32) [2 ^ 74 + 2 ^ 64] Xs s (fun out => eqL out oneRow) = true ∧
      selK 64 (2 ^ (64 + 10) + 2 ^ 64) 6 [2 ^ 74 + 2 ^ 64] Xs s [⟨6, 3, ⟨[], [], [], 0⟩, 0, oneRow, oneRow, []⟩] (fun _ _ _ => true) = true := by
  obtain ⟨Xs, s, hM, hP, h⟩ := packK_spec [oneRow] (p := 64) (n := 32) (k := fun Xs s => guard
    (linK 64 (Nat.add 64 10) (Nat.add (Nat.mul 2 64) 32) [2 ^ 74 + 2 ^ 64] Xs s fun out => eqL out oneRow)
    (selK 64 (2 ^ (64 + 10) + 2 ^ 64) 6 [2 ^ 74 + 2 ^ 64] Xs s [⟨6, 3, ⟨[], [], [], 0⟩, 0, oneRow, oneRow, []⟩] fun _ _ _ => true))
    (by decide +kernel)
  obtain ⟨h₁, h₂⟩ := of_guard h
  exact ⟨Xs, s, ⟨hM, hP, rfl, (Digits.nil 74).cons (by norm_num), le_rfl⟩, h₁, h₂⟩

example : oneRow.length = 32 ∧ Digits (64 + 10) oneRow ∧
    ∀ i, i < 32 → |combR 64 (64 + 10) [2 ^ 74 + 2 ^ 64] [oneRow] i - dec 64 (64 + 10) (at' oneRow i)| ≤ ulp 64 := by
  obtain ⟨Xs, s, hM, h, -⟩ := small_combo
  exact combo_row hM (by norm_num) h

/-- The vectors of a row with the operands 6 and 3. -/
def smallOut : RowOut := ⟨6, 3, ⟨[], [], [], 0⟩, 0, oneRow, oneRow, []⟩

theorem small_inputOk : ∀ R ∈ [smallOut], InputOk 64 R := by
  intro R hR
  rw [List.mem_singleton.1 hR]
  exact ⟨⟨one_near.length, one_near.digits⟩, one_near.length, one_near.digits⟩

example : ∃ as' Xs' s' M', Combo 64 (1 + 2 * 1) as' Xs' s' M' ∧ (∀ i, combR 64 (64 + 10) as' M' i =
    combR 64 (64 + 10) [2 ^ 74 + 2 ^ 64] [oneRow] i + ([smallOut].map fun R => inputValue 64 6 R i).sum) ∧ true = true := by
  obtain ⟨Xs, s, hM, -, h⟩ := small_combo
  exact selK_spec hM [smallOut] small_inputOk h

example : tokenRadius 6 [smallOut] [0] = ([smallOut].map (rowRadius 6)).sum + 6 := by
  refine tokenRadius_eq 6 [smallOut] rfl fun i hi R hR => ?_
  obtain rfl : i = 0 := Nat.lt_one_iff.1 hi
  obtain rfl : smallOut = R := Option.some.inj hR
  rfl

/-- The outer product of ones. -/
example : frob (fun i j => ∑ _r : Fin 1, oneVec i * oneVec j - (matv 64 smallLayer.mat : Channel → Channel → ℝ) i j) ≤
    ((∑ _r : Fin 1, 0 : ℕ) + 32) * ulp 64 := by
  obtain ⟨C, hC, hCL, hk⟩ := columnsK_spec 32 (A := [oneRow])
    (k := fun C => packK 64 32 [oneRow] fun Xs s => combsK 64 Xs s C smallLayer.mat) (by decide +kernel)
  obtain ⟨Xs, s, hM, hP, h⟩ := packK_spec [oneRow] hk
  have h1 (r : Fin 1) : row [oneRow] r.val = oneRow := by rw [Fin.val_eq_zero]; rfl
  refine (outers_near (p := 64) (m := 1) (L := [oneRow]) (n := fun _ => oneVec) (z := fun _ => oneVec) (by norm_num) rfl
    (fun r hr => by rw [List.mem_singleton.1 hr]; exact one_near.digits) hC hCL hM hP (fun r => ?_) h).2
  have e : (fun i j : Channel => oneVec i * oneVec j - vec 64 (row [oneRow] r.val) i * vec 64 (row [oneRow] r.val) j) = fun _ _ => 0 := by
    funext i j
    have hv (i : Channel) : vec 64 oneRow i = oneVec i := by
      have := one_near.abs_le i
      rw [Nat.cast_zero, zero_mul, abs_nonpos_iff, sub_eq_zero] at this
      exact this.symm
    rw [h1, hv, hv, sub_self]
  rw [e]
  simp [frob]

/-! ## One row of the small net -/

example : ∃ Rs : List RowOut, nrm (fun i : Channel => ([578].map fun slot : Fin 9312 => rowGradient smallWeights (Reference.operands slot).1 (Reference.operands slot).2
    (.inl (2, i))).sum - (Rs.map fun R => rowValue 64 2 R (idx i)).sum) ≤ ((Rs.map (rowRadius 2)).sum : ℕ) * ulp 64 := by
  obtain ⟨Rs, h, -⟩ := rowsK_spec small_netNear [578] (ts := [2]) (k := fun _ => true) (by decide +kernel)
  exact ⟨Rs, tokenRows_near 2 h⟩

/-! ## A chunk without rows -/

/-- The gradient of no rows. -/
def emptyGrad : GradData :=
  ⟨List.replicate 97 (List.replicate 32 (2 ^ 74)), List.replicate 97 6, List.replicate 4 (List.replicate 32 (List.replicate 32 (2 ^ 74))),
    List.replicate 4 32⟩

theorem empty_chunkK : chunkK 64 4 smallNet [] [] emptyGrad = true := by decide +kernel

example : GradNear 64 emptyGrad smallWeights [] := chunkK_spec (depth := 4) small_netNear rfl empty_chunkK

example : List.Forall₂ (fun c g => ∃ ts, chunkK 64 4 smallNet c ts g = true) [[]] [emptyGrad] := chunk_cons empty_chunkK (chunk_nil 64 smallNet)

example (q : Token) : nrm (fun i : Channel => (([] : List (Fin 9312)).map fun slot => rowGradient smallWeights (Reference.operands slot).1
    (Reference.operands slot).2 (.inl (q, i))).sum - tab 64 emptyGrad.table q i) ≤ at' emptyGrad.tableRadii q.val * ulp 64 :=
  tableGrad_near List.Forall₂.nil (by norm_num) (by decide +kernel) q

end

end Transformer.Rotate90.CapriNano
