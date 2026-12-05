module

public import Transformer.Quartet.Hadamard
public import Mathlib.Data.Rat.Cast.Order

/-!
# NVFP4 training arithmetic on one weight tile and one contraction

NVIDIA, *Pretraining Large Language Models with NVFP4*, arXiv:2509.25149v2,
§§4.2–4.4 and Appendices B–C. Scale arithmetic is exact. E4M3 scale casts
and E2M1 weight casts round ties to even. Training convergence is empirical.
-/

@[expose] public section

namespace Transformer.NvidiaNVFP4

/-- Nonnegative finite E4M3 code, Appendix B.2. Exponent zero is subnormal.
The last finite code (126) represents 448. -/
def scaleValue (code : ℕ) : ℚ :=
  if code / 8 = 0 then (code % 8 : ℕ) / (512 : ℚ)
  else ((8 + code % 8) * 2 ^ (code / 8 - 1) : ℕ) / (512 : ℚ)

/-- Nonnegative E2M1 code, §2, in increasing bit-pattern order. -/
def elementValue (code : ℕ) : ℚ :=
  ([0, 1/2, 1, 3/2, 2, 3, 4, 6] : List ℚ)[code]?.getD 6

/-- Round to the nearest finite magnitude, breaking ties by the low bit of
the encoded value. Searching the short codebooks also implements saturation. -/
def nearestEven (value : ℕ → ℚ) (count : ℕ) (x : ℚ) : ℚ :=
  value ((List.range count).foldl (fun best next =>
    let a := |x - value best|
    let b := |x - value next|
    if b < a ∨ (b = a ∧ next % 2 = 0) then next else best) 0)

/-- Product of the global and local decode scales in Appendix B, Eqs. 1–3.
An all-zero tensor has decoded scale zero. -/
def decodeScale (tensorPeak blockPeak : ℚ) : ℚ :=
  let globalScale := tensorPeak / (6 * 448)
  globalScale * nearestEven scaleValue 127 (blockPeak / (6 * globalScale))

/-- Decode a weight or activation after Eq. 4 with round-to-nearest-even. -/
def weight (scale x : ℚ) : ℚ :=
  let magnitude := scale * nearestEven elementValue 8 (|x| / scale)
  if x < 0 then -magnitude else magnitude

/-- FP4 stochastic rounding with a uniform coin in [0,1), §4.4 and Eq. 4.
The grid search saturates an out-of-range value at the endpoint. -/
def gradient (scale x coin : ℚ) : ℚ :=
  let z := |x| / scale
  let codes := (List.range 8).map elementValue
  let lo := (codes.filter (· ≤ z)).foldl max 0
  let hi := (codes.filter (z ≤ ·)).foldl min 6
  let magnitude := scale * (if coin * (hi - lo) < z - lo then hi else lo)
  if x < 0 then -magnitude else magnitude

/-- §4.4, corrected scope of unbiased gradient rounding. For a tensor peak
2688 and local peak 1542, Eq. 3 rounds the normal scale 257 down to 256.
Every draw maps the peak to 1536. Both peaks can occur in different blocks. -/
theorem normal_scale_clips (coin : ℚ) :
    decodeScale 2688 1542 = 256 ∧ gradient (decodeScale 2688 1542) 1542 coin = 1536 := by
  have hs : decodeScale 2688 1542 = 256 := by decide +kernel
  refine ⟨hs, ?_⟩
  rw [hs]
  have hlo : (((List.range 8).map elementValue).filter (· ≤ |(1542 : ℚ)| / 256)).foldl max 0 = 6 := by decide +kernel
  have hhi : (((List.range 8).map elementValue).filter (|(1542 : ℚ)| / 256 ≤ ·)).foldl min 6 = 6 := by decide +kernel
  simp only [gradient, hlo, hhi]
  norm_num

/-- Squared reconstruction error on the entries of a forward block, using the
fixed decode scale and deterministic E2M1 conversion (Appendix B.3). -/
def blockError (xs : List ℚ) (scale : ℚ) : ℚ :=
  (xs.map fun x => (weight scale x - x) ^ 2).sum

/-- Forward Four Over Six (Quartet II §4.2) compared to the NVIDIA cap-six
encoder (Appendix B). For the same block and tensor scale, the smaller-error
choice can only reduce squared reconstruction error. This statement is about
one forward operand, before multiplication. -/
theorem four_over_six_error_le (xs : List ℚ) (four six : ℚ) :
    blockError xs (if blockError xs four ≤ blockError xs six then four else six) ≤
      blockError xs six := by
  split_ifs with h
  · exact h
  · exact le_rfl

/-- Strict forward example for Quartet II §4.2 versus NVFP4 Appendix B.
At tensor peak 2688 the global decode scale is one. The 16-entry block has
peak four, so the cap-four and cap-six ideal E4M3 scales are 1 and 2/3. -/
theorem four_over_six_strict_block :
    let xs : List ℚ := [4, 3] ++ List.replicate 14 0
    blockError xs (nearestEven scaleValue 127 1) = 0 ∧
      blockError xs (decodeScale 2688 4) = 5/64 := by
  have h₄ : nearestEven scaleValue 127 1 = 1 := by decide +kernel
  have h₆ : decodeScale 2688 4 = 11/16 := by decide +kernel
  dsimp only
  rw [h₄, h₆]
  decide +kernel

/-- Exact two-neighbour mean used in §4.4 when the input lies between two
distinct decoded endpoints. -/
theorem bracket_mean (lo x hi : ℚ) (h₁ : lo ≤ x) (h₂ : x ≤ hi) (h : lo < hi) :
    let p := (x - lo) / (hi - lo)
    0 ≤ p ∧ p ≤ 1 ∧ (1 - p) * lo + p * hi = x := by
  dsimp
  have hd := sub_pos.mpr h
  refine ⟨div_nonneg (sub_nonneg.mpr h₁) hd.le, (div_le_one hd).2 (by linarith), ?_⟩
  field_simp
  ring

example : (4 : ℚ) ≤ 5 ∧ (5 : ℚ) ≤ 6 ∧ (4 : ℚ) < 6 := by norm_num

abbrev Tile := Fin 16 → Fin 16 → ℚ

/-- Largest magnitude in a 16×16 weight tile (§4.3). -/
def tilePeak (w : Tile) : ℚ :=
  Finset.univ.sup' Finset.univ_nonempty fun i =>
    Finset.univ.sup' Finset.univ_nonempty fun j => |w i j|

private theorem peak_swap_le (w : Tile) : tilePeak (fun i j => w j i) ≤ tilePeak w := by
  apply Finset.sup'_le
  intro i _
  apply Finset.sup'_le
  intro j _
  exact (Finset.le_sup' (fun a => |w j a|) (Finset.mem_univ i)).trans
    (Finset.le_sup' (fun b : Fin 16 => Finset.univ.sup' Finset.univ_nonempty (fun a : Fin 16 => |w b a|))
      (Finset.mem_univ j))

/-- §4.3: independently quantizing a transposed tile with the same tensor
peak gives the transpose of the forward quantization, including edge tiles
with zero padding. -/
theorem weight_transpose (w : Tile) (tensorPeak : ℚ) (i j : Fin 16) :
    weight (decodeScale tensorPeak (tilePeak (fun a b => w b a))) (w j i) =
      weight (decodeScale tensorPeak (tilePeak w)) (w j i) := by
  rw [le_antisymm (peak_swap_le w) (peak_swap_le (fun a b => w b a))]

/-- Appendix C, Eq. 6: sharing a 16-sign vector across both Wgrad inputs
preserves their exact product, including when the contraction spans several
independently transformed 16-entry blocks. This identity precedes rounding. -/
theorem wgrad_rotation {n : ℕ} (sign : Fin 16 → Bool) (a b : Fin n → Fin 16 → ℝ) :
    ∑ t, ∑ j, Quartet.rht 0 (fun _ => sign) (fun _ => a t) 0 j *
        Quartet.rht 0 (fun _ => sign) (fun _ => b t) 0 j =
      ∑ t, ∑ j, a t j * b t j := by
  apply Finset.sum_congr rfl
  intro t _
  simpa using Quartet.sum_rht_mul_rht (k := 0) (fun _ => sign) (fun _ => a t) (fun _ => b t)

end Transformer.NvidiaNVFP4
