module

public import Transformer.Rotate90.CapriNano.SmallNet

/-!
# Closed instances on the parts of a row

The programs of a row at the vector of ones and the small net.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural

noncomputable section

/-- The vector of ones. -/
def oneVec : Channel → ℝ := fun _ => 1

theorem one_near : Near 64 0 oneRow oneVec := by
  refine ⟨by decide, (digitsOk_spec (n := 32) (e := 74) (by decide +kernel)).2, ?_⟩
  have e : (fun i => oneVec i - vec 64 oneRow i) = fun _ : Channel => (0 : ℝ) := by
    funext i
    have h : ∀ i : Fin 32, at' oneRow i.val = 2 ^ 74 + 2 ^ 64 := by decide +kernel
    change (1 : ℝ) - dec 64 (64 + 10) (at' oneRow (idx i)) = 0
    rw [h ⟨idx i, idx_lt i⟩, dec_one_small, sub_self]
  rw [e, zero_nrm, Nat.cast_zero, zero_mul]

example (i : Channel) : |oneVec i - vec 64 oneRow i| ≤ (0 : ℕ) * ulp 64 := one_near.abs_le i

example : Near 64 5 oneRow oneVec := one_near.mono (by norm_num)

example : (sumSq (64 + 10) oneRow : ℝ) = (∑ i : Channel, vec 64 oneRow i ^ 2) * 2 ^ (2 * 64) := sumSq_vec (by decide)

example : ∃ U, nrm (vec 64 oneRow : Channel → ℝ) ≤ fx U ∧ true = true :=
  nrmUpK_spec (by norm_num) (by decide) (k := fun _ => true) (by decide +kernel)

/-- RMSNorm's site at the vector of ones. -/
theorem one_site : ∃ I j ρn N, Site 64 I j ρn N oneVec ∧ true = true :=
  normK_spec one_near (k := fun _ _ _ _ => true) (by decide +kernel)

example : rms epsilon oneVec ≤ 1025 := rms_le_of_abs_le fun i => by norm_num [oneVec]

example : 3 ≤ 5 ∧ 1 ≤ fx (2 ^ 31) * (((5 - 3 : ℕ) : ℝ) * ulp 0) := by
  obtain ⟨h₁, h₂⟩ := one_le_fx_mul (p := 0) (j := 2 ^ 31) (r := 5) (ρ := 3) (by norm_num)
  refine ⟨h₁, ?_⟩
  push_cast
  exact_mod_cast h₂

example : |1 - (2 : ℕ) * ulp 2 * 2| ≤ 1025 * ulp 2 :=
  mul_inv_bounds (p := 2) (r := 8) (I := 2) (j := 2 ^ 31) (R := 2) (by norm_num) (by norm_num) (by norm_num [fx])
    (by norm_num [fx, ulp]) (by norm_num [ulp]) (by norm_num [ulp]) (by norm_num)

example : ∃ F, Near 64 0 F (fun i => max (oneVec i) 0) ∧ (∀ i : Channel, 0 < vec 64 oneRow i ↔ 0 < oneVec i) ∧ true = true :=
  reluK_near one_near (k := fun _ => true) (by decide +kernel)

example : ∃ F, Near 64 0 F (fun i => reluTangent (oneVec i) (oneVec i)) ∧ true = true := by
  obtain ⟨-, -, hs, -⟩ := reluK_near one_near (k := fun _ => true) (by decide +kernel)
  exact gateK_near (by decide) one_near hs (k := fun _ => true) (by decide +kernel)

example : ∃ ρ' out, Near 64 ρ' out (rmsTangent oneVec oneVec) ∧ true = true := by
  obtain ⟨I, j, ρn, N, hs, h⟩ := normK_spec one_near
    (k := fun I j ρn N => backK 64 I j ρn N 0 (6 * 2 ^ 32) oneRow fun _ _ => true) (by decide +kernel)
  refine backK_spec hs one_near ?_ h
  refine (nrm_le_six zero_le_one fun i => ?_).trans (by norm_num [fx])
  have h : ∀ i : Fin 32, at' oneRow i.val = 2 ^ 74 + 2 ^ 64 := by decide +kernel
  change |dec 64 (64 + 10) (at' oneRow (idx i))| ≤ 1
  rw [h ⟨idx i, idx_lt i⟩, dec_one_small, abs_one]

example : ∃ X, Near 64 (0 + 0) X (fun i => oneVec i + rotate90 oneVec i) ∧ true = true :=
  input_near one_near one_near (k := fun _ => true) (by decide +kernel)

example : ∃ X, Near 64 0 X (fun i => -rotate90 oneVec i) ∧ true = true :=
  rotBack_near one_near (k := fun _ => true) (by decide +kernel)

example : ∃ out, Near 64 (0 + 0) out (fun i => oneVec i + oneVec i) ∧ true = true :=
  sum_near one_near one_near (k := fun _ => true) (by decide +kernel)

/-- The gain and the first layer. -/
theorem small_gain : GainNear 64 6521908912666391106 1518500250 (residualGain (4 : ℕ+)) := small_netNear.gain

theorem small_layer : LayerNear 64 (smallNet.layers.headD ⟨[], [], [], [], 0, 0⟩) (blockMatrix smallWeights (0 : Fin (4 : ℕ+))) :=
  (List.forall₂_iff_get.1 small_netNear.layers).2 0 (by decide) (by decide)

example : ∃ I j ρn N I' j' ρy Y ρ' X', Site 64 I j ρn N oneVec ∧
    Site 64 I' j' ρy Y (dense (blockMatrix smallWeights 0) (rmsNorm epsilon oneVec)) ∧
    (∀ i : Channel, 0 < (vec 64 Y : Channel → ℝ) i ↔ 0 < rmsNorm epsilon (dense (blockMatrix smallWeights 0) (rmsNorm epsilon oneVec)) i) ∧
    Near 64 ρ' X' (Scale.block epsilon (residualGain (4 : ℕ+)) (blockMatrix smallWeights 0) oneVec) ∧ true = true :=
  blockK_spec small_gain small_layer one_near (k := fun _ _ _ _ _ _ _ _ _ _ => true) (by decide +kernel)

example : ∃ ρ' X', Near 64 ρ' X' (Scale.stack epsilon (residualGain (4 : ℕ+)) ((List.ofFn id).map (blockMatrix smallWeights)) oneVec) ∧
    true = true :=
  forwardK_spec small_gain small_netNear.layers one_near (fin := fun _ _ => true) (by decide +kernel)

example : ∃ I j ρh H Z, ∃ ζ : ℕ, Site 64 I j ρh H oneVec ∧ Z.length = 97 ∧
    (∀ q : Token, |tiedReadout (embedding smallWeights) (rmsNorm epsilon oneVec) q - (vec 64 Z : Token → ℝ) q| ≤ ζ * ulp 64) ∧
      true = true :=
  logitsK_spec small_netNear.table one_near (k := fun _ _ _ _ _ _ => true) (by decide +kernel)

example : ∃ R ρu u, TopNear 64 R (rmsNorm epsilon oneVec) (cotangent (tiedReadout (embedding smallWeights) (rmsNorm epsilon oneVec)) 2) ∧
    Near 64 ρu u (finish (embedding smallWeights) 2 oneVec) ∧ true = true :=
  topK_spec (N := 8) (s := 8) (t := (2 : Token)) (by norm_num) (by norm_num) small_netNear.taylor small_netNear.table one_near
    (ku := fun _ _ _ => true) (by decide +kernel)

/-! ## Matrices -/

/-- A matrix of ones with its packed rows and columns. -/
theorem small_packs : ∃ Xs s Ys t C, IsMat 64 32 32 smallLayer.mat ∧ Packed 64 32 smallLayer.mat Xs s ∧ IsMat 64 32 32 C ∧
    Packed 64 32 C Ys t ∧ (∀ i j, i < 32 → j < 32 → at' (row C j) i = at' (row smallLayer.mat i) j) ∧
    linK 64 (64 + 10) (2 * 64 + 32) oneRow Xs s (fun _ => true) = true :=
  packBothK_spec (k := fun Xs s _ _ => linK 64 (64 + 10) (2 * 64 + 32) oneRow Xs s fun _ => true) (by decide +kernel)

example : ∃ Xs s, IsMat 64 32 32 smallLayer.mat ∧ Packed 64 32 smallLayer.mat Xs s ∧ true = true :=
  packK_spec smallLayer.mat (k := fun _ _ => true) (by decide +kernel)

example : ∃ cols, cols.length = 2 ∧ (∀ j, j < 2 → (row cols j).length = 1 ∧ ∀ i, i < 1 → at' (row cols j) i = at' (row [[3, 4]] i) j) ∧
    true = true := columnsK_spec 2 (A := [[3, 4]]) (k := fun _ => true) (by decide)

example : [3, 4].length = 2 ∧ Digits 2 [3, 4] := digitsOk_spec (by decide)

example : ∃ out : List ℕ, out.length = 1 ∧ (∀ i, i < 1 → at' out i = at' [3] i + at' [4] i) ∧ true = true :=
  zipAddK_spec [3] (ys := [4]) (k := fun _ => true) (by decide)

example : 97 * 2 ^ (2 * (64 + 10) + 2) < 2 ^ (2 * 64 + 32) := slot_bound 64 (by norm_num)

example : ∃ out, out.length = 32 ∧ Digits (64 + 10) out ∧
    (∀ i : Channel, |dense (matv 64 smallLayer.mat : Channel → Channel → ℝ) (vec 64 oneRow) i - vec 64 out i| ≤ ulp 64) ∧ true = true := by
  obtain ⟨Xs, s, -, -, -, hA, hP, -, -, -, h⟩ := small_packs
  exact linK_matv hA hP one_near.length one_near.digits (by norm_num) h

/-- The first matrix of the small net near its digits. -/
theorem small_matNear : MatNear 64 0 (40 * 2 ^ 32) smallLayer.mat (blockMatrix smallWeights (0 : Fin (4 : ℕ+))) := by
  have hl := (List.forall₂_iff_get.1 small_dataNear.layers).2 0 (by decide) (by decide)
  exact ⟨small_weightNear.mats smallLayer (by simp [smallData]), hl.1, hl.2.1, hl.2.2⟩

theorem nrm_oneVec : nrm oneVec ≤ 1449 / 256 := by
  refine le_trans ?_ (sqrt_card_le (ι := Channel))
  rw [nrm]
  simp [oneVec]

example : ∃ out, Near 64 (denseRadius 0 (40 * 2 ^ 32) 0) out (dense (blockMatrix smallWeights (0 : Fin (4 : ℕ+))) oneVec) ∧ true = true := by
  obtain ⟨Xs, s, -, -, -, -, hP, -, -, -, h⟩ := small_packs
  exact dense_near small_matNear hP one_near nrm_oneVec h

example : ∃ out, Near 64 (adjointRadius 0 (40 * 2 ^ 32) 0 (6 * 2 ^ 32)) out (denseAdjoint (blockMatrix smallWeights (0 : Fin (4 : ℕ+))) oneVec) ∧
    true = true := by
  obtain ⟨-, -, Ys, t, C, -, -, hC, hP, hT, h⟩ := packBothK_spec (p := 64) (m := 32) (n := 32) (A := smallLayer.mat)
    (k := fun _ _ Ys t => linK 64 (64 + 10) (2 * 64 + 32) oneRow Ys t fun _ => true) (by decide +kernel)
  refine denseAdjoint_near small_matNear hC hP (fun i j => ?_) one_near ?_ h
  · exact congrArg (dec 64 (64 + 10)) (hT (idx i) (idx j) (idx_lt i) (idx_lt j))
  · have e : (vec 64 oneRow : Channel → ℝ) = oneVec := by
      funext i
      have := one_near.abs_le i
      rw [Nat.cast_zero, zero_mul, abs_nonpos_iff, sub_eq_zero] at this
      exact this.symm
    rw [e]
    exact nrm_oneVec.trans (by norm_num [fx])

example : (97 : ℕ) / 2 ^ 5 * (3 : ℝ) ≤ ((Nat.shiftRight (97 * 3) 5 : ℕ) : ℝ) + 1 := by
  have := shift_mul_bound (c := 97) (R := 3) (s := 5)
  push_cast at this ⊢
  exact this

end

end Transformer.Rotate90.CapriNano
