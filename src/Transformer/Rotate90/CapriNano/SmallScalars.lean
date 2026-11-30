module

public import Transformer.Rotate90.CapriNano.SmallNet

/-!
# Closed instances on exponentials, operator norms and data

The scalar programs and bounds at small numbers, and the certificates of the
small net's data.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural

noncomputable section

/-! ## Exponentials -/

example : (taylorN 10 (2 ^ 10) 4 512 4 : ℝ) ≤ 2 ^ 10 * taylorR 4 ((512 : ℕ) / 2 ^ 10) 4 ∧
    2 ^ 10 * taylorR 4 ((512 : ℕ) / 2 ^ 10) 4 ≤ taylorN 10 (2 ^ 10) 4 512 4 + 2 := taylorN_bounds (by norm_num) 4 le_rfl

example : taylorR 8 (1 / 2) 8 ≤ Real.exp (1 / 2) ∧ Real.exp (1 / 2) * 2 ^ 10 ≤ taylorR 8 (1 / 2) 8 * 2 ^ 10 + 2 :=
  taylorR_bounds (s := 1) (by norm_num) (by norm_num) (by decide)

example : (squareN 10 1024 3 : ℝ) ≤ Real.exp (2 ^ 3 * 0) * 2 ^ 10 ∧ Real.exp (2 ^ 3 * 0) * (2 ^ 10 - (2 ^ 3 * 5 - 1)) ≤ squareN 10 1024 3 :=
  squareN_bounds le_rfl (by norm_num) (by norm_num) 3

example : (expN 8 31 (2 ^ 31) 8 15 256 : ℝ) ≤ Real.exp ((256 : ℕ) * ulp 8) * 2 ^ 31 ∧
    Real.exp ((256 : ℕ) * ulp 8) * 2 ^ 31 * (1 - ulp 8 / 32) ≤ expN 8 31 (2 ^ 31) 8 15 256 :=
  expN_bounds (s := 8) (by norm_num) rfl rfl (by norm_num) (by decide)

example : ∃ es : List ℕ, es.length = 1 ∧ (∀ i, i < 1 → 0 ≤ at' [256] i ∧ at' [256] i - 0 ≤ 32768 ∧
    at' es i = expN 8 31 (2 ^ 31) 8 15 (at' [256] i - 0)) ∧ true = true :=
  expsK_spec [256] (k := fun _ => true) (by decide +kernel)

example : ∃ d : List ℕ, d.length = 2 ∧ (∀ i, i < 2 → at' d i = 2 ^ 18 + at' [3, 1] i * 2 ^ 8 / 4 - (if 0 + i = 1 then 2 ^ 8 else 0)) ∧
    true = true := softK_spec (p := 8) (G := 2 ^ 18) (S := 4) (t := 1) [3, 1] (k := fun _ => true) (by decide +kernel)

example : |(1 : ℝ) / 2 - 1 / 2| ≤ 2 * (1 / 4) :=
  soft_bounds (E := 1) (S := 2) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) le_rfl (by norm_num) le_rfl (by norm_num)
    (by norm_num) (by norm_num)

/-- Equal logits. -/
example : ∃ D, D.length = 97 ∧ Digits (64 + 10) D ∧ (∀ q : Token, |cotangent (fun _ => 0) 2 q - vec 64 D q| ≤
    (129 / 64 * (0 : ℕ) * |(vec 64 D : Token → ℝ) q| + 3) * ulp 64) ∧ true = true := by
  refine cotK_spec (N := 8) (s := 8) (ζ := 0) (t := (2 : Token)) (Z := List.replicate 97 (2 ^ 74)) (z := fun _ => 0) (by norm_num) (by decide)
    (by decide) (fun q => ?_) (k := fun _ => true) (by decide +kernel)
  have h : ∀ q : Fin 97, at' (List.replicate 97 (2 ^ 74)) q.val = 2 ^ 74 := by decide +kernel
  change |(0 : ℝ) - dec 64 (64 + 10) (at' (List.replicate 97 (2 ^ 74)) q.val)| ≤ _
  rw [h q, dec_bias 64 74]
  norm_num

example : ∃ a : List ℕ, a.length = 1 ∧ (∀ i, i < 1 → at' a i = ((at' [5] i - 4) + (4 - at' [5] i)) / 2 ^ 0 + 1) ∧ true = true :=
  sizesK_spec [5] (k := fun _ => true) (by decide)

example : |dec 32 (32 + 10) (2 ^ 42 + 5)| ≤ fx 6 := abs_dec_le_fx (p := 32) (D := 2 ^ 42 + 5) (a := 6) le_rfl (by norm_num)

/-! ## Operator norms -/

example : frob (fun _ _ : Channel => (2 : ℝ)) ≤ 32 * 2 := frob_le_of_abs_le (by norm_num) fun _ _ => by norm_num

example : OpBound (fun _ _ : Fin 2 => (0 : ℝ)) 0 := OpBound.of_right le_rfl fun u => by simp [nrm]

example : OpBound (fun _ _ : Fin 2 => (0 : ℝ)) 0 :=
  opBound_of_gram (M := fun _ _ => 0) (N := fun _ _ => 0) (fun _ _ => by simp) (fun _ _ => by simp) le_rfl (by simp)

example : OpBound (fun _ _ : Fin 2 => (0 : ℝ)) (frob (fun _ _ : Fin 2 => (0 : ℝ)) + 0) :=
  (frob_opBound _).add_frob (by simp [frob])

example : OpBound (fun _ _ : Fin 2 => (0 : ℝ)) (frob (fun _ _ : Fin 2 => (0 : ℝ)) + 5) := (frob_opBound _).mono (by norm_num)

example : OpBound (intv (List.replicate 32 (List.replicate 32 (2 ^ 100 + 1))) : Channel → Channel → ℝ) (32 : ℕ) :=
  gramK_spec (by decide) (by decide +kernel)

/-! ## Data -/

example : ∀ i, i < smallTable.length → nrm (vec 64 (row smallTable i) : Channel → ℝ) + at' (List.replicate 97 0) i * ulp 64 ≤ fx (12 * 2 ^ 32) :=
  sizesOkK_spec (by norm_num) smallTable (by decide +kernel)

example : at' [3, 5] 1 ≤ 7 := radiiOk_spec [3, 5] (by decide) 1

example : ∀ l ∈ smallData.layers, opOkK 64 l = true := opsOkK_spec smallData.layers (by decide +kernel)

example : OpBound (blockMatrix smallWeights (0 : Fin (4 : ℕ+))) (fx (40 * 2 ^ 32)) := by
  have hl := (List.forall₂_iff_get.1 small_weightNear.layers).2 0 (by decide) (by decide)
  exact (opOkK_spec (l := smallLayer) (by norm_num) (small_weightNear.mats smallLayer (by simp [smallData])) hl (by decide +kernel)).1

/-! ## Assembly -/

example : allK (fun i => Nat.ble i 5) 2 = true := allK_succ rfl (allK_succ rfl (allK_zero _))

example : ∀ c ∈ [[578]], ∃ ts, heldK 64 smallNet c ts = true := held_cons small_heldK (held_nil 64 smallNet)

example : [3, 4] = [3, 4] := eqL_spec [3, 4] (by decide)

end

end Transformer.Rotate90.CapriNano
