module

public import Transformer.Rotate90.CapriNano.SmallChunk

/-!
# Closed instances on the backward pass

The programs of the backward pass at the vector of ones and the small net, and
the orders of a table whose slots are all zero.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural Transformer.Rotate90.Reference Transformer.Grokking.FiniteRecovery.CapriMini

noncomputable section

/-! ## Norms -/

example : Digits 74 [2 ^ 74] := Digits.tail (D := 0) (((Digits.nil 74).cons (by norm_num)).cons (by norm_num))

example : ∃ r : ℕ, r * ulp 64 ≤ rms epsilon (vec 64 oneRow : Channel → ℝ) ∧ rms epsilon (vec 64 oneRow : Channel → ℝ) < (r + 1) * ulp 64 :=
  ⟨Nat.sqrt ((sumSq (64 + 10) oneRow + 32 * 2 ^ (64 + 64) / 100000) / 32), rms_bounds one_near.length rfl (Nat.sqrt_le _) (Nat.lt_succ_sqrt _)⟩

example : |-((2 ^ 64 : ℕ) * ulp 64 * ((∑ i : Channel, vec 64 oneRow i * vec 64 oneRow i) / 32)) -
    dec 64 (64 + 10) (coupling 64 (64 + 10) (2 ^ 64) oneRow oneRow)| ≤ ulp 64 :=
  coupling_spec one_near.length one_near.length (by decide +kernel)

example : ∃ I j ρn N, nrm (fun i => rmsTangent oneVec oneVec i - (I : ℕ) * ulp 64 * centered (vec 64 N) oneVec i) ≤
    fx j * (nrm (fun i => oneVec i - oneVec i) + 17 / 32 * ((ρn : ℕ) * ulp 64) * nrm oneVec) := by
  obtain ⟨I, j, ρn, N, h, -⟩ := one_site
  exact ⟨I, j, ρn, N, nrm_rmsTangent_sub_centered_le h oneVec oneVec⟩

/-! ## The moments' direction -/

example : ∃ t : ℝ, |t| = (smallAdam.a : ℝ) / 100 * |smallAdam.k1 * ulp smallAdam.q * dec smallAdam.q (smallAdam.q + 10) (2 ^ 50) /
    ((smallAdam.k2 * 0 + smallEps : ℕ) * (ulp smallAdam.q * ulp smallAdam.q))| := by
  obtain ⟨t, h, -⟩ := direction_bounds (C := smallAdam) (R := 1) (M' := 2 ^ 50) (x' := 0) (m' := 0) (s' := 0) (Q := 0)
    small_constants.2.1 small_radii.2.multipliers rfl small_constants.2.2
    (by rw [Nat.cast_zero, zero_mul, sub_zero, abs_zero]; exact mul_nonneg (Nat.cast_nonneg _) (ulp_pos _).le)
    (by rw [Nat.cast_zero, zero_mul]; norm_num) (by norm_num [dec, smallAdam]) (by decide +kernel) (by decide +kernel) (by decide +kernel)
  exact ⟨t, h⟩

/-! ## Blocks -/

/-- The factors of the outer product of ones. -/
theorem small_outer : OuterNear 64 ⟨oneRow, oneRow, 0⟩ oneVec oneVec := by
  refine ⟨⟨one_near.length, one_near.digits⟩, ⟨one_near.length, one_near.digits⟩, ?_⟩
  have hv (i : Channel) : vec 64 oneRow i = oneVec i := by
    have := one_near.abs_le i
    rw [Nat.cast_zero, zero_mul, abs_nonpos_iff, sub_eq_zero] at this
    exact this.symm
  have e : (fun i j : Channel => oneVec i * oneVec j - vec 64 oneRow i * vec 64 oneRow j) = fun _ _ => 0 := by
    funext i j
    rw [hv, hv, sub_self]
  change frob (fun i j : Channel => oneVec i * oneVec j - vec 64 oneRow i * vec 64 oneRow j) ≤ _
  rw [e]
  simp [frob]

example : ∃ n z : Channel → ℝ, OuterNear 64 ([(⟨oneRow, oneRow, 0⟩ : Outer)][0]) n z ∧
    ∀ i j, (0 + if (3 : ℕ) = 3 then oneVec i * oneVec j else 0) = n i * z j :=
  GradList.get (GradList.cons (l := 3) small_outer GradList.nil) (List.nodup_singleton 3) 0 Nat.one_pos Nat.one_pos

example : ∃ ρ' out g, Near 64 ρ' out (rmsTangent oneVec fun i => oneVec i + denseAdjoint (blockMatrix smallWeights (0 : Fin (4 : ℕ+)))
      (rmsTangent (dense (blockMatrix smallWeights 0) (rmsNorm epsilon oneVec)) fun i =>
        reluTangent (rmsNorm epsilon (dense (blockMatrix smallWeights 0) (rmsNorm epsilon oneVec)) i) (residualGain (4 : ℕ+) * oneVec i)) i) ∧
    OuterNear 64 g (rmsNorm epsilon oneVec) (rmsTangent (dense (blockMatrix smallWeights 0) (rmsNorm epsilon oneVec)) fun i =>
      reluTangent (rmsNorm epsilon (dense (blockMatrix smallWeights 0) (rmsNorm epsilon oneVec)) i) (residualGain (4 : ℕ+) * oneVec i)) := by
  obtain ⟨I, j, ρn, N, I', j', ρy, Y, ρ', X', hs, hs', hsign, -, h⟩ := blockK_spec small_gain small_layer one_near
    (k := fun I j ρn N I' j' ρy Y _ _ => blockBackK 64 6521908912666391106 1518500250 (smallNet.layers.headD ⟨[], [], [], [], 0, 0⟩)
      I j ρn N I' j' ρy Y 0 oneRow fun _ _ _ => true) (by decide +kernel)
  obtain ⟨ρ', out, g, hout, hg, -⟩ := blockBackK_spec (by norm_num) small_gain small_layer hs hs' hsign one_near h
  exact ⟨ρ', out, g, hout, hg⟩

example : ∃ T ρ' out gs, TopNear 64 T (rmsNorm epsilon (Scale.stack epsilon (residualGain (4 : ℕ+)) ((List.ofFn id).map (blockMatrix smallWeights)) oneVec))
      (cotangent (tiedReadout (embedding smallWeights)
        (rmsNorm epsilon (Scale.stack epsilon (residualGain (4 : ℕ+)) ((List.ofFn id).map (blockMatrix smallWeights)) oneVec))) 2) ∧
    Near 64 ρ' out (stackAdjoint (residualGain (4 : ℕ+)) (blockMatrix smallWeights) (finish (embedding smallWeights) 2) (List.ofFn id) oneVec).input ∧
    GradList 64 gs (List.ofFn id)
      (stackAdjoint (residualGain (4 : ℕ+)) (blockMatrix smallWeights) (finish (embedding smallWeights) 2) (List.ofFn id) oneVec).matrices ∧ true = true :=
  stackK_spec (by norm_num) small_gain (fin := fun ρ X ku => topK 64 8 8 smallNet.table 2 ρ X ku)
    (Q := fun T x => TopNear 64 T (rmsNorm epsilon x) (cotangent (tiedReadout (embedding smallWeights) (rmsNorm epsilon x)) 2))
    (fun hx h => topK_spec (N := 8) (s := 8) (t := (2 : Token)) (by norm_num) (by norm_num) small_netNear.taylor small_netNear.table hx h)
    small_netNear.layers one_near (k := fun _ _ _ _ => true) (by decide +kernel)

/-! ## Tokens -/

example : ∀ j, j < 1 → (row [oneRow] j).length = 32 ∧ Digits (64 + 10) (row [oneRow] j) ∧ j < 1 ∧
    tokenRadius (0 + j) [smallOut] (row [[0]] j) ≤ at' [24] j ∧
    ∀ i, i < 32 → |combR 64 (64 + 10) (row [[2 ^ 74 + 2 ^ 64]] j) [oneRow] i + ([smallOut].map fun R => inputValue 64 (0 + j) R i).sum -
      dec 64 (64 + 10) (at' (row [oneRow] j) i)| ≤ ulp 64 := by
  obtain ⟨Xs, s, hM, hP, h⟩ := packK_spec [oneRow] (p := 64) (n := 32)
    (k := fun Xs s => tokensK 64 (2 ^ (64 + 10) + 2 ^ 64) [smallOut] Xs s [[2 ^ 74 + 2 ^ 64]] [[0]] [oneRow] [24] 0) (by decide +kernel)
  refine tokensK_spec (Rs := [smallOut]) (by norm_num) hM hP small_inputOk [[2 ^ 74 + 2 ^ 64]] (fun d hd => ?_) h
  rw [List.mem_singleton.1 hd]
  exact ⟨rfl, (Digits.nil 74).cons (by norm_num)⟩

/-! ## Orders -/

/-- The table with the slot zero everywhere. -/
def zeroTable : Vector (Fin 9312) 9312 := Vector.replicate 9312 ⟨0, by norm_num⟩

theorem zero_packed {m : ℕ} (hm : 0 < m) : PackedOrder m 0 (Vector.replicate m (⟨0, hm⟩ : Fin m)) := by
  have h (i : ℕ) : orderFn (Vector.replicate m (⟨0, hm⟩ : Fin m)) i = 0 := by
    by_cases hi : i < m
    · rw [orderFn_of_lt _ hi]
      exact congrArg Fin.val (Vector.getElem_replicate (a := (⟨0, hm⟩ : Fin m)) hi)
    · simp [orderFn, hi]
  unfold PackedOrder packF
  simp [h]

theorem zeroTable_packed : PackedOrder 9312 0 zeroTable := zero_packed (m := 9312) (by norm_num)

/-- The order of the training rows with position zero everywhere. -/
def zeroOrder : Vector (Fin fullTraining.rows) fullTraining.rows := Vector.replicate _ ⟨0, by decide⟩

theorem zeroOrder_packed : PackedOrder fullTraining.rows 0 zeroOrder := zero_packed (m := fullTraining.rows) (by decide)

example : ∃ c ∈ List.replicate 97 (List.replicate 48 0), (heldoutSlot zeroTable 0).val ∈ c :=
  slotsK_spec (T := 0) (table := zeroTable) zeroTable_packed (by decide +kernel) 0

example : batchSlots fullTraining zeroTable ⟨421, zeroOrder⟩ 9 = ([List.replicate 48 0].map fun c => c.map toSlot).flatten ∧
    [List.replicate 48 0].flatten.length = 48 ∧ ∀ c ∈ [List.replicate 48 0], ∀ x ∈ c, x < 9312 :=
  batchK_spec (T := 0) (N := 0) zeroTable_packed zeroOrder_packed (by decide +kernel)

end

end Transformer.Rotate90.CapriNano
