module

public import Transformer.Rotate90.CapriMicro.Grid.Trained

/-!
# Closed instances of the grid steps

Source: the grid steps of `Transformer.Rotate90.CapriMicro.Grid`, used for the margin
statement `fourBlock_division97_positiveMargin`.

Each step lemma applied to small inputs at 12 fractional bits: the vector of ones
`oneRow12`, the matrix of ones `ones12`, and a table whose class `0` collects every channel.
The checks of the programs on them run in the kernel.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.Grid

open Transformer.Rotate90.CapriNano
open Transformer.Rotate90.CapriMini (epsilon residualGain)
open Landscape.Neural

noncomputable section

/-- The value `c` on 16 entries at 12 fractional bits. -/
def constRow12 (c : ℕ) : List ℕ := List.replicate 16 (2 ^ 22 + c * 2 ^ 12)

/-- The value `1` on 16 entries at 12 fractional bits. -/
def oneRow12 : List ℕ := constRow12 1

/-- The 16 × 16 matrix of ones at 12 fractional bits. -/
def ones12 : List (List ℕ) := List.replicate 16 oneRow12

/-- Sixteen channels that all score class `0`, and no other class, at 12 fractional bits. -/
def table12 : List (List ℕ) := List.replicate 16 ((2 ^ 22 + 2 ^ 12) :: List.replicate 96 (2 ^ 22))

theorem digits_constRow12 {c : ℕ} (hc : c < 1024) : Digits 22 (constRow12 c) := by
  intro i
  rcases Nat.lt_or_ge i 16 with hi | hi
  · rw [at', constRow12, List.getD_replicate _ hi]
    omega
  · rw [at', List.getD_eq_default _ _ (by rw [constRow12, List.length_replicate]; exact hi)]
    norm_num

theorem digits_oneRow12 : Digits 22 oneRow12 := digits_constRow12 (by norm_num)

theorem near_const {ι : Type*} [Fintype ι] [Enum ι 16] {c : ℕ} (hc : c < 1024) :
    Near 12 0 (constRow12 c) (fun _ : ι => (c : ℝ)) := by
  refine ⟨List.length_replicate .., digits_constRow12 hc, ?_⟩
  have e (i : ι) : (c : ℝ) - vec 12 (constRow12 c) i = 0 := by
    simp only [vec, at', constRow12, List.getD_replicate _ (idx_lt i), dec]
    push_cast
    field_simp
    ring
  simp only [e, nrm]
  norm_num

theorem near_one {ι : Type*} [Fintype ι] [Enum ι 16] : Near 12 0 oneRow12 (fun _ : ι => (1 : ℝ)) := by
  have h := near_const (ι := ι) (c := 1) (by norm_num)
  rw [Nat.cast_one] at h
  exact h

/-- The gain `1 / 2` is the digit `2 ^ 22 + 2 ^ 11`. -/
theorem half_gain : GainNear 12 (2 ^ 22 + 2 ^ 11) (1 / 2) := by
  refine ⟨by norm_num, by norm_num, ?_⟩
  simp only [dec, ulp]
  norm_num

example : nrm (fun _ : CapriMini.Paired.Channel 8 => (1 : ℝ)) ≤ 4 * 1 :=
  nrm_le_four zero_le_one fun _ => by norm_num

example (i : CapriMini.Paired.Channel 8) : |(vec 12 oneRow12 : CapriMini.Paired.Channel 8 → ℝ) i| ≤ 1024 :=
  abs_vec_le digits_oneRow12 i

example : nrm (vec 12 oneRow12 : CapriMini.Paired.Channel 8 → ℝ) ≤ 4096 :=
  nrm_vec_le digits_oneRow12

example : ∃ out, Near 12 0 out (fun _ : CapriMini.Paired.Channel 8 => max 0 (1 : ℝ)) ∧ true = true :=
  rectK_near near_one (k := fun _ => true) (by decide +kernel)

example : ∃ out, Near 12 (16 * 0 + 4) out
    (dense (matv 12 ones12 : CapriMini.Paired.Channel 8 → CapriMini.Projected.Inner 16 → ℝ)
      fun _ => 1) ∧ true = true := by
  obtain ⟨Xs, s, hM, hP, h⟩ := packK_spec ones12 (p := 12) (n := 16)
    (k := fun Xs s => guard (Nat.ble (sqSum (12 + 10) ones12) (16 * 16 * 2 ^ (2 * 12)))
      (linK 12 (12 + 10) (2 * 12 + 32) oneRow12 Xs s fun _ => true)) (by decide +kernel)
  obtain ⟨hF, h⟩ := of_guard h
  exact dense_near hM hP (frob_le hM hF) near_one h

example : ∃ Y, Near 12 (317 * 0 + 4100) Y (rmsNorm epsilon fun _ : CapriMini.Paired.Channel 8 => (1 : ℝ)) ∧
    true = true :=
  rmsK_near near_one (k := fun _ _ => true) (by decide +kernel)

example : ∃ out, Near 12 (0 + 0 + 4100) out
    (fun _ : CapriMini.Paired.Channel 8 => (1 : ℝ) + 1 / 2 * 1) ∧ true = true :=
  writeK_near near_one near_one half_gain.nonneg half_gain.le_one half_gain.near
    (k := fun _ => true) (by decide +kernel)

/-- The layer whose two matrices are `ones12`, packed, with Frobenius bound `16`. -/
theorem ones_stage {k : Stage → Bool}
    (h : packK 12 16 ones12 (fun Xs s => guard (Nat.ble (sqSum (12 + 10) ones12) (16 * 16 * 2 ^ (2 * 12)))
      (k ⟨Xs, s, 16, Xs, s, 16⟩)) = true) :
    ∃ s, StageNear 12 s (matv 12 ones12) (matv 12 ones12) ∧ k s = true := by
  obtain ⟨Xs, s, hM, hP, h⟩ := packK_spec ones12 h
  obtain ⟨hF, h⟩ := of_guard h
  have hM' : IsMat 12 16 16 ones12 := hM
  have hU : frob (matv 12 ones12 : CapriMini.Paired.Channel 8 → CapriMini.Projected.Inner 16 → ℝ) ≤
      (16 : ℕ) := frob_le hM' hF
  have hW : frob (matv 12 ones12 : CapriMini.Projected.Inner 16 → CapriMini.Paired.Channel 8 → ℝ) ≤
      (16 : ℕ) := frob_le hM' hF
  exact ⟨⟨Xs, s, 16, Xs, s, 16⟩, ⟨⟨ones12, hM', hP, hU, rfl⟩, ⟨ones12, hM', hP, hW, rfl⟩⟩, h⟩

example : ∃ s, StageNear 12 s (matv 12 ones12) (matv 12 ones12) ∧ true = true :=
  ones_stage (k := fun _ => true) (by decide +kernel)

example : ∃ ρ' X', Near 12 ρ' X' (blockMap (1 / 2) (fun _ => ((3 : ℕ) : ℝ)) ⟨matv 12 ones12, matv 12 ones12⟩) ∧
    true = true := by
  obtain ⟨s, hs, h⟩ := ones_stage
    (k := fun s => stepK 12 (2 ^ 22 + 2 ^ 11) s 0 (constRow12 3) fun _ _ => true) (by decide +kernel)
  exact stepK_near hs half_gain (near_const (by norm_num)) h

example : ∃ ρ' X', Near 12 ρ' X'
    ([⟨matv 12 ones12, matv 12 ones12⟩].foldl (blockMap (1 / 2)) fun _ => ((3 : ℕ) : ℝ)) ∧ true = true := by
  obtain ⟨s, hs, h⟩ := ones_stage
    (k := fun s => passK 12 (2 ^ 22 + 2 ^ 11) (fun _ _ => true) [s] 0 (constRow12 3)) (by decide +kernel)
  exact passK_near half_gain (List.Forall₂.cons hs List.Forall₂.nil) (near_const (by norm_num)) h

example : ∃ d, GainNear 12 d (residualGain 4) ∧ true = true :=
  gainK_spec (k := fun _ => true) (by decide +kernel)

example : at' (rotL 10 [1, 2, 3, 4]) (2 * 1) = 10 - at' [1, 2, 3, 4] (2 * 1 + 1) ∧
    at' (rotL 10 [1, 2, 3, 4]) (2 * 1 + 1) = at' [1, 2, 3, 4] (2 * 1) :=
  rotL_pair 10 1 [1, 2, 3, 4] (by decide)

example : dec 12 22 (2 ^ 23 - 5) = -dec 12 22 5 := dec_reflect (by norm_num)

example (i : CapriMini.Paired.Channel 8) :
    (vec 12 (rotL (2 ^ (12 + 11)) oneRow12) : CapriMini.Paired.Channel 8 → ℝ) i =
      rotate90 (vec 12 oneRow12) i :=
  vec_rotL (List.length_replicate ..) digits_oneRow12 i

example : ∃ X, Near 12 4 X (fun i : CapriMini.Paired.Channel 8 =>
    vec 12 oneRow12 i + rotate90 (vec 12 oneRow12) i) ∧ true = true :=
  inputK_near (List.length_replicate ..) (List.length_replicate ..) digits_oneRow12
    (k := fun _ => true) (by decide +kernel)

example : at' [1, 9, 2] 0 + 3 < 9 :=
  gapsK_spec (t := 1) (top := 9) (gap := 3) [1, 9, 2] (q := 0) (by decide) 0 (by decide) (by decide)

example : ((2 ^ 12 : ℕ) : ℝ) * ulp 12 ≤
    dense (matv 12 table12 : CapriMini.Paired.Channel 8 → Fin 97 → ℝ) (fun _ => 1) 0 -
      dense (matv 12 table12 : CapriMini.Paired.Channel 8 → Fin 97 → ℝ) (fun _ => 1) 1 := by
  obtain ⟨Xs, s, hM, hP, h⟩ := packK_spec table12 (p := 12) (n := 97)
    (k := fun Xs s => scoresK 12 Xs s (2 ^ 12) 0 0 oneRow12) (by decide +kernel)
  exact scoresK_margin (t := 0) hM hP near_one h 1 (by decide)

end

end Transformer.Rotate90.CapriMicro.Grid
