import Transformer.Rotate90.CapriNano.Heldout

/-!
# Lower-precision forward checks of a certified state

Reduce an already certified grid to fewer fractional bits and account
for the extra rounding. The forward-only routine exposes the logit
digits and radii from the same checked primitives as the run.
-/

namespace Transformer.Grokking.FiniteRecovery.CapriNano

open Transformer.Rotate90.CapriNano Transformer.Rotate90.CapriMini
open Transformer.Landscape.Neural

noncomputable section

/-- Dropping the last fractional bits costs at most one unit of the
coarser grid, including for values below the bias. -/
theorem truncate_digit_error (q shift digit : ℕ) :
    |dec (q + shift) (q + shift + 10) digit -
      dec q (q + 10) (digit >>> shift)| ≤ ulp q := by
  rw [Nat.shiftRight_eq_div_pow]
  have hlo : ((digit / 2 ^ shift : ℕ) : ℝ) * 2 ^ shift ≤ digit := by
    exact_mod_cast Nat.div_mul_le_self digit (2 ^ shift)
  have hhi : (digit : ℝ) ≤ (2 : ℝ) ^ shift * ((digit / 2 ^ shift : ℕ) + 1) := by
    exact_mod_cast (Nat.lt_mul_div_succ digit (show 0 < 2 ^ shift by positivity)).le
  have hid :
      dec (q + shift) (q + shift + 10) digit - dec q (q + 10) (digit / 2 ^ shift) =
        ((digit : ℝ) - ((digit / 2 ^ shift : ℕ) : ℝ) * 2 ^ shift) / (2 ^ q * 2 ^ shift) := by
    simp only [dec, pow_add]
    field_simp
    ring
  rw [hid, abs_of_nonneg (div_nonneg (sub_nonneg.mpr hlo) (by positivity)), ulp, div_le_div_iff₀
    (by positivity) (by positivity)]
  have hrem : (digit : ℝ) - ((digit / 2 ^ shift : ℕ) : ℝ) * 2 ^ shift ≤ 2 ^ shift := by
    linarith only [hhi]
  nlinarith only [mul_le_mul_of_nonneg_right hrem (show 0 ≤ (2 : ℝ) ^ q by positivity)]

example := truncate_digit_error 2 1 8187

/-- An archived Euclidean radius of at most one coarse grid unit gives
at most two coarse units of error per coordinate after truncation. -/
theorem truncated_coordinate_error {q shift radius : ℕ} (digit : ℕ) (x : ℝ)
    (hr : radius ≤ 2 ^ shift)
    (hx : |x - dec (q + shift) (q + shift + 10) digit| ≤ radius * ulp (q + shift)) :
    |x - dec q (q + 10) (digit >>> shift)| ≤ 2 * ulp q := by
  have hu : (radius : ℝ) * ulp (q + shift) ≤ ulp q := by
    calc
      _ ≤ (2 : ℝ) ^ shift * ulp (q + shift) :=
        mul_le_mul_of_nonneg_right (by exact_mod_cast hr) (ulp_pos _).le
      _ = _ := by simp only [ulp, pow_add]; field_simp
  have hb := abs_sub_le x (dec (q + shift) (q + shift + 10) digit)
    (dec q (q + 10) (digit >>> shift))
  linarith only [hb, hx.trans hu, truncate_digit_error q shift digit]

example : |(0 : ℝ) - dec 2 12 (8192 >>> 1)| ≤ 2 * ulp 2 := by
  apply truncated_coordinate_error (shift := 1) (radius := 0)
  all_goals norm_num [dec, ulp]

/-- Round every coordinate of a table row or layer without discarding
the certified old Euclidean radius. -/
theorem truncated_group_error {C : Type*} [Fintype C] {q shift radius : ℕ}
    (digits : C → ℕ) (x : C → ℝ) {size : ℝ}
    (hr : radius ≤ 2 ^ shift) (hs : Real.sqrt (Fintype.card C) ≤ size)
    (hw : nrm (fun i => x i - dec (q + shift) (q + shift + 10) (digits i)) ≤ radius * ulp (q + shift)) :
    nrm (fun i => x i - dec q (q + 10) (digits i >>> shift)) ≤ 2 * size * ulp q := by
  have hn : 0 ≤ 2 * ulp q := mul_nonneg (by norm_num) (ulp_pos _).le
  have hb := nrm_le_of_abs_le (c := 2 * ulp q) hn fun i =>
    truncated_coordinate_error (digits i) (x i) hr ((abs_le_nrm _ i).trans hw)
  exact hb.trans (by nlinarith only [mul_le_mul_of_nonneg_right hs hn])

example :
    nrm (fun _ : Fin 1 => (0 : ℝ) - dec 2 12 (8192 >>> 1)) ≤ 2 * 1 * ulp 2 := by
  apply truncated_group_error (shift := 1) (radius := 0) (fun _ => 8192) (fun _ => 0)
  all_goals norm_num [nrm, dec, ulp]

/-- Run the packed forward checker and pass its logit digits and
coordinate radius to the continuation. -/
def forwardLogitsK (p : ℕ) (net : Net) (a b : ℕ) (k : List ℕ → ℕ → Bool) : Bool :=
  rotK p (nth [] net.rows b) fun V => addK (Nat.add p 10) (nth [] net.rows a) V fun x =>
  force (Nat.add (nth 0 net.radii a) (nth 0 net.radii b)) fun ρ =>
  forwardK p net.gainGrid net.gainUp
    (fun ρ x => logitsK p net.table ρ x fun _ _ _ _ Z ζ => k Z ζ) net.layers ρ x

/-- The forward checker supplies intervals for the exact real logits
at the same operands without calculating gradients or an update. -/
theorem forwardLogitsK_spec {p : ℕ} {net : Net} {w : Paired.Weights 16 4}
    (hw : NetNear p net w) (a b : Token) {k : List ℕ → ℕ → Bool}
    (h : forwardLogitsK p net a.val b.val k = true) :
    ∃ (Z : List ℕ) (ζ : ℕ), Z.length = 97 ∧
      (∀ c : Token, |Paired.logit w a b c - (vec p Z : Token → ℝ) c| ≤ ζ * ulp p) ∧ k Z ζ = true := by
  simp only [forwardLogitsK, force_eq, nth_eq] at h
  obtain ⟨X, hX, h⟩ := input_near (embedding_near hw a) (embedding_near hw b) h
  obtain ⟨ρ, X', hX', h⟩ := forwardK_spec hw.gain hw.layers hX h
  obtain ⟨I, j, ρh, H, Z, ζ, -, hlen, hz, h⟩ := logitsK_spec hw.table hX' h
  have hmap : (List.ofFn id).map (Paired.blockMatrix w) = List.ofFn (Paired.blockMatrix w) := by
    rw [List.map_ofFn]
    rfl
  rw [hmap] at hz
  exact ⟨Z, ζ, hlen, hz, h⟩

/-- Require the forward error to fit in one output grid unit and
give the continuation only the truncated logit digits. -/
def roundedLogitsK (q shift : ℕ) (net : Net) (a b : ℕ) (k : List ℕ → Bool) : Bool :=
  forwardLogitsK (q + shift) net a b fun Z ζ =>
    guard (Nat.ble ζ (2 ^ shift)) (k (Z.map (· >>> shift)))

/-- The two-unit uncentered error covers both the forward calculation
and the final output truncation. -/
theorem roundedLogitsK_spec {q shift : ℕ} {net : Net} {w : Paired.Weights 16 4}
    (hw : NetNear (q + shift) net w) (a b : Token) {k : List ℕ → Bool}
    (h : roundedLogitsK q shift net a.val b.val k = true) :
    ∃ Z : List ℕ, Z.length = 97 ∧
      (∀ c : Token, |Paired.logit w a b c - (vec q Z : Token → ℝ) c| ≤ 2 * ulp q) ∧ k Z = true := by
  obtain ⟨Z, ζ, hlen, hz, hcheck⟩ := forwardLogitsK_spec hw a b h
  obtain ⟨hζ, hpass⟩ := of_guard hcheck
  refine ⟨Z.map (· >>> shift), by simpa only [List.length_map] using hlen, ?_, hpass⟩
  intro c
  have hd := List.getD_map (n := c.val) Z 0 (· >>> shift)
  have hd' : at' (Z.map (· >>> shift)) c.val = at' Z c.val >>> shift := by
    simpa only [Nat.zero_shiftRight] using hd
  change |Paired.logit w a b c - dec q (q + 10) (at' (Z.map (· >>> shift)) c.val)| ≤ 2 * ulp q
  rw [hd']
  exact truncated_coordinate_error (at' Z c.val) _ (Nat.le_of_ble_eq_true hζ) (hz c)

end

end Transformer.Grokking.FiniteRecovery.CapriNano
