module

public import Transformer.NvidiaNVFP4.Section4_Training

/-!
# Four Over Six forward and NVIDIA NVFP4 backward

This hybrid combines Quartet II (arXiv:2601.22813v2, §4.2) with NVIDIA
(arXiv:2509.25149v2, Fig. 5, §§4.2–4.4 and Appendix B). Dgrad reuses the
decoded forward weights. Wgrad applies a shared signed 16-point Hadamard
transform to the raw activation and incoming gradient, then rounds the former
to nearest and the latter stochastically. All scale arithmetic is exact.
-/

@[expose] public section

namespace Transformer.NvidiaNVFP4

/-- Fig. 5, Dgrad: for a frozen decoded weight column, exact coordinate means
of the rounded incoming gradient suffice for the correct linear adjoint in
expectation. No lane independence is needed. The identity is for arbitrary
finite masses, in particular for the law of the discrete rounded outputs. -/
theorem mean_dgrad_of_coordinate_means {n m : ℕ} (w g : Fin n → ℚ)
    (p : Fin m → ℚ) (draw : Fin m → Fin n → ℚ)
    (h : ∀ i, ∑ a, p a * draw a i = g i) :
    ∑ a, p a * (∑ i, w i * draw a i) = ∑ i, w i * g i := by
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro i _
  rw [← h i, Finset.mul_sum]
  exact Finset.sum_congr rfl fun a _ => by ring

example (g : Fin 16 → ℚ) : ∀ i, ∑ a : Fin 1, (1 : ℚ) * (fun _ => g i) a = g i := by simp

/-- Columns 0 and 1 of the normalized 16-point signed Walsh matrix, applied
to a vector supported on coordinates 0 and 1 (NVIDIA Appendix C, Eq. 6).
Column 0 is constant and column 1 alternates with the low bit. -/
def rotatePair (s₀ s₁ : Bool) (x₀ x₁ : ℚ) (j : Fin 16) : ℚ :=
  let a := if s₀ then -x₀ else x₀
  let b := if s₁ then -x₁ else x₁
  (a + (if j.val % 2 = 0 then b else -b)) / 4

/-- A single 1×16 block occupying one complete tensor, NVIDIA Appendix B. -/
def singleBlockScale (x : Fin 16 → ℚ) : ℚ :=
  let peak := Finset.univ.sup' Finset.univ_nonempty fun j => |x j|
  decodeScale peak peak

/-- One Wgrad output entry, Fig. 5, after rotating both operands. Each
gradient lane is given its own rounding coin. -/
def wgradBlock (x g : Fin 16 → ℚ) (coins : Fin 16 → ℚ) : ℚ :=
  ∑ j, weight (singleBlockScale x) (x j) * gradient (singleBlockScale g) (g j) (coins j)

/-- For the Wgrad witness, the rotated gradient has magnitude 1/4. Its scale
is 1/24 and its normalized magnitude is the exactly representable code 6.
Therefore the output is independent of the rounding coin (§4.4). -/
private theorem gradient_quarter (neg : Bool) (coin : ℚ) :
    gradient (1/24) (if neg then -1/4 else 1/4) coin = (if neg then -1/4 else 1/4) := by
  have hz : |(if neg then -1/4 else 1/4 : ℚ)| / (1/24) = 6 := by cases neg <;> decide +kernel
  have hlo : (((List.range 8).map elementValue).filter (· ≤ 6)).foldl max 0 = 6 := by decide +kernel
  have hhi : (((List.range 8).map elementValue).filter (6 ≤ ·)).foldl min 6 = 6 := by decide +kernel
  simp only [gradient, hz, hlo, hhi, ite_self]
  cases neg <;> norm_num

/-- **A biased Wgrad even when SR is exact** (Fig. 5 and §4.4).
Take a column of activations (1,1/8,0,…) and a column of incoming gradients
(0,1,0,…). The unrounded dot is 1/8. Every signed RHT and every possible
set of SR coins returns 3/16. The remaining fourteen input signs multiply
zero. The bias is entirely due to activation RTNE after rotation. -/
theorem wgrad_pair_bias (s₀ s₁ : Bool) (coins : Fin 16 → ℚ) :
    let x := rotatePair s₀ s₁ 1 (1/8)
    let g := rotatePair s₀ s₁ 0 1
    (∑ j, x j * g j) = 1/8 ∧ wgradBlock x g coins = 3/16 := by
  dsimp only
  have hx : ∀ a b, singleBlockScale (rotatePair a b 1 (1/8)) = 3/64 := by decide +kernel
  have hg : ∀ a b, singleBlockScale (rotatePair a b 0 1) = 1/24 := by decide +kernel
  have hsign : ∀ a b (j : Fin 16), rotatePair a b 0 1 j = -1/4 ∨ rotatePair a b 0 1 j = 1/4 := by
    decide +kernel
  have exactGrad (j : Fin 16) : gradient (1/24) (rotatePair s₀ s₁ 0 1 j) (coins j) =
      rotatePair s₀ s₁ 0 1 j := by
    rcases hsign s₀ s₁ j with h | h
    · rw [h]; exact gradient_quarter true _
    · rw [h]; exact gradient_quarter false _
  simp only [wgradBlock, hx, hg, exactGrad]
  cases s₀ <;> cases s₁ <;> decide +kernel

/-- Forward Four Over Six (§4.2) on a row with one nonzero magnitude and
fifteen zeros. The group peak is x and the tensor peak is one here. -/
def forwardSingleton (x : ℚ) : ℚ :=
  let xs := x :: List.replicate 15 0
  let four := nearestEven scaleValue 127 (x * 2688 / 4) / 2688
  let six := decodeScale 1 x
  weight (if blockError xs four ≤ blockError xs six then four else six) x

/-- The witness uses activations in separate sample rows of a 16×16 matrix
with one nonzero feature column. Even relative to the activations actually
used by the Four Over Six forward pass, its Wgrad target is exactly 1/8. -/
theorem forward_pair_exact : forwardSingleton 1 = 1 ∧ forwardSingleton (1/8) = 1/8 := by
  decide +kernel

/-- Layout obstruction to combining Quartet II §4.2 and NVIDIA §4.3 on packed
hardware. Two different forward rows at tensor peak 2688 can store 2688 and 6
exactly: their cap-six branch error is zero. After transposing them into one
group, the two magnitudes admit no common dequantization scale, even allowing
an arbitrary rational scale rather than only a product of E4M3 and FP32. -/
theorem incompatible_transposed_group :
    weight (decodeScale 2688 2688) 2688 = 2688 ∧ weight (decodeScale 2688 6) 6 = 6 ∧
    ¬ ∃ (s : ℚ) (a b : Fin 8), s * elementValue a = 2688 ∧ s * elementValue b = 6 := by
  refine ⟨by decide +kernel, by decide +kernel, ?_⟩
  rintro ⟨s, a, b, ha, hb⟩
  have hs : s ≠ 0 := by rintro rfl; norm_num at hb
  have hratio : elementValue a = 448 * elementValue b := by
    apply mul_left_cancel₀ hs
    calc
      s * elementValue a = 448 * (s * elementValue b) := by rw [ha, hb]; norm_num
      _ = s * (448 * elementValue b) := by ring
  have hzero : ∀ i j : Fin 8, elementValue i = 448 * elementValue j → elementValue j = 0 := by
    decide +kernel
  rw [hzero a b hratio] at hb
  norm_num at hb

end Transformer.NvidiaNVFP4
