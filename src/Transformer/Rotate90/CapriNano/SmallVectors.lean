module

public import Transformer.Rotate90.CapriNano.Assemble

/-!
# Closed instances on small vectors

The theorems on norms, packed digits and the entrywise programs, at the
all-ones vector and at short lists. The programs are evaluated.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural

noncomputable section

/-! ## Norms -/

example : nrm (fun _ : Fin 2 => (1 : ℝ)) ≤ nrm fun _ : Fin 2 => (-2 : ℝ) := nrm_mono fun _ => by norm_num

example : nrm (fun _ : Fin 4 => (3 : ℝ)) ≤ Real.sqrt (Fintype.card (Fin 4)) * 3 :=
  nrm_le_of_abs_le (by norm_num) fun _ => by norm_num

example : 0 < rms 1 fun _ : Fin 2 => (0 : ℝ) := rms_pos one_pos _

example : rms 1 (fun _ : Fin 2 => (3 : ℝ)) ^ 2 = 1 + meanSquare fun _ : Fin 2 => (3 : ℝ) := rms_sq zero_le_one _

example : |rms 1 (fun _ : Fin 2 => (3 : ℝ)) - rms 1 fun _ : Fin 2 => (1 : ℝ)| ≤
    nrm (fun _ : Fin 2 => (3 : ℝ) - 1) / Real.sqrt (Fintype.card (Fin 2)) := abs_rms_sub_le one_pos _ _

example : nrm (rmsNorm 1 fun _ : Fin 2 => (3 : ℝ)) ≤ Real.sqrt (Fintype.card (Fin 2)) := nrm_rmsNorm_le one_pos _

example : nrm (fun i => rmsNorm 1 (fun _ : Fin 2 => (3 : ℝ)) i - rmsNorm 1 (fun _ : Fin 2 => 1) i) ^ 2 *
    (rms 1 (fun _ : Fin 2 => (3 : ℝ)) * rms 1 fun _ : Fin 2 => (1 : ℝ)) ≤ nrm (fun _ : Fin 2 => (3 : ℝ) - 1) ^ 2 :=
  sq_nrm_rmsNorm_sub_le one_pos _ _

example : nrm (centered (fun _ => 1) fun i : Fin 4 => (i : ℝ)) ≤ nrm fun i : Fin 4 => (i : ℝ) :=
  nrm_centered_le (by rw [nrm]; simp) _

example : |softmax (fun q : Fin 3 => (q : ℝ) + 1 / 256) 1 - softmax (fun q : Fin 3 => (q : ℝ)) 1| ≤
    129 / 64 * (1 / 256) * softmax (fun q : Fin 3 => (q : ℝ)) 1 :=
  abs_softmax_sub_le le_rfl (fun _ => by rw [add_sub_cancel_left, abs_of_pos (by norm_num)]) 1

example : |softmax (fun q : Fin 3 => (q : ℝ) + 1 / 256) 1 - softmax (fun q : Fin 3 => (q : ℝ)) 1| ≤
    129 / 64 * (1 / 256) * (1 - softmax (fun q : Fin 3 => (q : ℝ)) 1) :=
  abs_softmax_answer_sub_le le_rfl (fun _ => by rw [add_sub_cancel_left, abs_of_pos (by norm_num)]) 1

/-! ## Packed digits -/

example : guard true true = true ∧ true = true := ⟨rfl, (of_guard (c := true) rfl).2⟩

example : dotP [2, 3] [5, 7] = ∑ k ∈ range 2, at' [2, 3] k * at' [5, 7] k := dotP_eq [2, 3] [5, 7] rfl

example : packF 4 3 (fun i => i + 1) % 2 ^ 4 = 1 := packF_mod (b := 4) (n := 2) (f := fun i => i + 1) (by norm_num)

example : packF 4 3 (fun i => i + 1) >>> 4 = packF 4 2 fun i => i + 2 :=
  packF_shiftRight (b := 4) (n := 2) (f := fun i => i + 1) (by norm_num)

example : dotP [2, 3] ([[1, 4], [5, 6]].map (pack 8)) = packF 8 2 (comb [2, 3] [[1, 4], [5, 6]]) :=
  dotP_pack 8 2 [2, 3] [[1, 4], [5, 6]] rfl (by decide)

example : Digits 3 [7, 15] := ((Digits.nil 3).cons (by norm_num)).cons (by norm_num)

example : Digits 3 [15] := (((Digits.nil 3).cons (by norm_num : 15 < 2 ^ 4)).cons (by norm_num : 7 < 2 ^ 4)).tail

example : dec 2 2 5 ≤ (5 : ℝ) / 2 ^ (2 + 2) ∧ (5 : ℝ) / 2 ^ (2 + 2) < dec 2 2 5 + 1 / 2 ^ 2 :=
  floor_bounds (p := 2) (e := 2) (N := 21) (D := 5) (by norm_num) (by norm_num)

/-- `[1]` on the grid with no fractional bits and bias 2. -/
example : ∃ out : List ℕ, out.length = 1 ∧ Digits 1 out ∧ (∀ i, i < 1 → dec 0 1 (at' out i) ≤ combR 0 1 [3] [[3]] i ∧
    combR 0 1 [3] [[3]] i < dec 0 1 (at' out i) + 1 / 2 ^ 0) ∧ true = true :=
  linK_spec (p := 0) (e := 1) (b := 8) (n := 1) (as := [3]) (Xs := [3]) (SX := [3]) (xs := [[3]]) (k := fun _ => true)
    (by decide) rfl (by decide) rfl (fun i hi => by obtain rfl : i = 0 := Nat.lt_one_iff.1 hi; rfl)
    ((Digits.nil 1).cons (by norm_num)) (fun x hx => by rw [List.mem_singleton.1 hx]; exact (Digits.nil 1).cons (by norm_num))
    (by norm_num) (by decide)

example : ∃ out : List ℕ, out.length = 1 ∧ Digits 1 out ∧ (∀ i, i < 1 → true = true ∧ at' out i = at' [2] i) ∧ true = true :=
  mapK_spec (e := 1) (c := fun _ => true) (f := fun x => x) [2] (k := fun _ => true) (by decide)

example : ∃ out : List ℕ, out.length = 1 ∧ Digits 2 out ∧ (∀ i, i < 1 → true = true ∧ at' out i = at' [2] i + at' [3] i) ∧
    true = true := map2K_spec (e := 2) (c := fun _ _ => true) (f := fun x y => x + y) [2] (ys := [3]) (k := fun _ => true) (by decide)

example : ∃ out : List ℕ, out.length = 1 ∧ Digits 2 out ∧ (∀ i, i < 1 → dec 0 2 (at' out i) ≤ (2 : ℕ) / 2 ^ 0 * dec 0 2 (at' [5] i) ∧
    (2 : ℕ) / 2 ^ 0 * dec 0 2 (at' [5] i) < dec 0 2 (at' out i) + 1 / 2 ^ 0) ∧ true = true :=
  scaleK_spec (p := 0) (e := 2) (c := 2) (xs := [5]) (k := fun _ => true) (by decide)

example : ∃ out : List ℕ, out.length = 1 ∧ Digits 2 out ∧ (∀ i, i < 1 → dec 0 2 (at' out i) = dec 0 2 (at' [5] i) + dec 0 2 (at' [6] i)) ∧
    true = true := addK_spec (p := 0) (e := 2) (xs := [5]) (ys := [6]) (k := fun _ => true) (by decide)

example : ∃ out : List ℕ, out.length = 1 ∧ Digits 2 out ∧
    (∀ i, i < 1 → dec 0 2 (at' out i) ≤ (1 : ℕ) / 2 ^ 0 * dec 0 2 (at' [5] i) + dec 0 2 5 * dec 0 2 (at' [6] i) ∧
      (1 : ℕ) / 2 ^ 0 * dec 0 2 (at' [5] i) + dec 0 2 5 * dec 0 2 (at' [6] i) < dec 0 2 (at' out i) + 1 / 2 ^ 0) ∧ true = true :=
  lin2K_spec (p := 0) (e := 2) (c := 1) (d := 5) (xs := [5]) (ys := [6]) (k := fun _ => true) (by decide)

example : ∃ out : List ℕ, out.length = 1 ∧ Digits 2 out ∧ (∀ i, i < 1 → ((0 : ℕ) : ℝ) / 2 ^ 0 < |dec 0 2 (at' [6] i)| ∧
    dec 0 2 (at' out i) = max (dec 0 2 (at' [6] i)) 0) ∧ true = true :=
  reluK_spec (p := 0) (e := 2) (r := 0) (ys := [6]) (k := fun _ => true) (by decide)

example : ∃ out : List ℕ, out.length = 1 ∧ Digits 2 out ∧ (∀ i, i < 1 → dec 0 2 (at' out i) =
    if 0 < dec 0 2 (at' [6] i) then dec 0 2 (at' [5] i) else 0) ∧ true = true :=
  gateK_spec (p := 0) (e := 2) (ys := [6]) (ts := [5]) (k := fun _ => true) (by decide)

example : |dec 4 (4 + 10) 20000| ≤ 1024 := abs_dec_le (p := 4) (by norm_num)

example : fx 3 ≤ fx 5 := fx_mono (by norm_num)

example : nrm (fun _ : Channel => (2 : ℝ)) ≤ 6 * 2 := nrm_le_six (by norm_num) fun _ => by norm_num

example : |(1 / 2 : ℝ) - dec 0 (0 + 10) 1024| ≤ ulp 0 :=
  abs_floor (p := 0) (D := 1024) ⟨by norm_num [dec], by norm_num [dec]⟩

example : ∃ r, r * r ≤ 10 ∧ 10 < (r + 1) * (r + 1) ∧ true = true := rootK_spec (x := 8) (q := 10) (k := fun _ => true) (by decide)

end

end Transformer.Rotate90.CapriNano
