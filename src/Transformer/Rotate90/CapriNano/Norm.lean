module

public import Transformer.Rotate90.CapriMini.Gradient
public import Mathlib.Analysis.InnerProductSpace.PiL2

/-!
# Euclidean error bounds for RMSNorm and its adjoint

The grid replay of capri-nano keeps one Euclidean error radius for each
vector of channels. RMSNorm with mean square `m` is the map
`x ↦ x / r x` with `r x = √(ε + m x)`. Its Lipschitz constant between two
points is `1 / √(r x · r y)`, with no factor for the radial direction.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

-- The names of the W32 model, also where those of any width are open.
export CapriMini (Channel embedding blockMatrix hidden logit)

open Transformer.Rotate90.CapriMini Landscape.Neural

variable {ι : Type*} [Fintype ι]

/-- The Euclidean norm of a finite real vector. -/
noncomputable def nrm (v : ι → ℝ) : ℝ := Real.sqrt (∑ i, v i ^ 2)

theorem nrm_nonneg (v : ι → ℝ) : 0 ≤ nrm v := Real.sqrt_nonneg _

theorem sum_sq_nonneg (v : ι → ℝ) : 0 ≤ ∑ i, v i ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _

theorem nrm_sq (v : ι → ℝ) : nrm v ^ 2 = ∑ i, v i ^ 2 := Real.sq_sqrt (sum_sq_nonneg v)

private theorem nrm_eq_norm (v : ι → ℝ) : nrm v = ‖(WithLp.toLp 2 v : EuclideanSpace ℝ ι)‖ := by
  rw [EuclideanSpace.norm_eq]
  simp only [nrm, Real.norm_eq_abs, sq_abs]

theorem nrm_add_le (v w : ι → ℝ) : nrm (fun i => v i + w i) ≤ nrm v + nrm w := by
  rw [nrm_eq_norm, nrm_eq_norm, nrm_eq_norm]
  exact norm_add_le (WithLp.toLp 2 v) (WithLp.toLp 2 w)

theorem nrm_mul (c : ℝ) (v : ι → ℝ) : nrm (fun i => c * v i) = |c| * nrm v := by
  unfold nrm
  simp only [mul_pow, ← Finset.mul_sum]
  rw [Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq_eq_abs]

theorem nrm_neg (v : ι → ℝ) : nrm (fun i => -v i) = nrm v := by
  simp only [nrm, neg_sq]

theorem nrm_sub_comm (v w : ι → ℝ) : nrm (fun i => v i - w i) = nrm (fun i => w i - v i) := by
  rw [← nrm_neg]
  simp only [neg_sub]

theorem nrm_sub_le (u v w : ι → ℝ) :
    nrm (fun i => u i - w i) ≤ nrm (fun i => u i - v i) + nrm (fun i => v i - w i) := by
  simpa only [sub_add_sub_cancel] using nrm_add_le (fun i => u i - v i) (fun i => v i - w i)

theorem nrm_le_add_sub (v w : ι → ℝ) : nrm v ≤ nrm w + nrm (fun i => v i - w i) := by
  simpa only [add_sub_cancel] using nrm_add_le w (fun i => v i - w i)

theorem nrm_mono {v w : ι → ℝ} (h : ∀ i, |v i| ≤ |w i|) : nrm v ≤ nrm w :=
  Real.sqrt_le_sqrt (Finset.sum_le_sum fun i _ => sq_le_sq.2 (h i))

theorem abs_le_nrm (v : ι → ℝ) (i : ι) : |v i| ≤ nrm v := by
  rw [← Real.sqrt_sq_eq_abs]
  exact Real.sqrt_le_sqrt (Finset.single_le_sum (f := fun i => v i ^ 2) (fun _ _ => sq_nonneg _) (Finset.mem_univ i))

theorem nrm_le_of_abs_le {v : ι → ℝ} {c : ℝ} (hc : 0 ≤ c) (h : ∀ i, |v i| ≤ c) :
    nrm v ≤ Real.sqrt (Fintype.card ι) * c := by
  have hs : ∑ i, v i ^ 2 ≤ Fintype.card ι * c ^ 2 := by
    rw [← nsmul_eq_mul]
    exact Finset.sum_le_card_nsmul _ _ _ fun i _ => sq_le_sq' (abs_le.1 (h i)).1 (abs_le.1 (h i)).2
  refine (Real.sqrt_le_sqrt hs).trans_eq ?_
  rw [Real.sqrt_mul (Nat.cast_nonneg _), Real.sqrt_sq hc]

theorem abs_inner_le (v w : ι → ℝ) : |∑ i, v i * w i| ≤ nrm v * nrm w := by
  apply abs_le_of_sq_le_sq _ (mul_nonneg (nrm_nonneg v) (nrm_nonneg w))
  rw [mul_pow, nrm_sq, nrm_sq]
  exact Finset.sum_mul_sq_le_sq_mul_sq _ v w

theorem abs_nrm_sub_le (v w : ι → ℝ) : |nrm v - nrm w| ≤ nrm (fun i => v i - w i) := by
  rw [abs_le]
  constructor
  · have h := nrm_le_add_sub w v
    rw [nrm_sub_comm] at h
    linarith
  · linarith [nrm_le_add_sub v w]

/-- The divisor of RMSNorm. -/
noncomputable def rms (eps : ℝ) (v : ι → ℝ) : ℝ := Real.sqrt (eps + meanSquare v)

private theorem rmsNorm_eq (eps : ℝ) (v : ι → ℝ) (i : ι) : rmsNorm eps v i = v i / rms eps v := rfl

private theorem meanSquare_nonneg (v : ι → ℝ) : 0 ≤ meanSquare v :=
  div_nonneg (sum_sq_nonneg v) (Nat.cast_nonneg _)

theorem rms_pos {eps : ℝ} (heps : 0 < eps) (v : ι → ℝ) : 0 < rms eps v :=
  Real.sqrt_pos.2 (add_pos_of_pos_of_nonneg heps (meanSquare_nonneg v))

theorem rms_sq {eps : ℝ} (heps : 0 ≤ eps) (v : ι → ℝ) : rms eps v ^ 2 = eps + meanSquare v :=
  Real.sq_sqrt (add_nonneg heps (meanSquare_nonneg v))

variable [Nonempty ι]

theorem card_pos : (0 : ℝ) < Fintype.card ι := Nat.cast_pos.2 Fintype.card_pos

private theorem sum_sq_eq {eps : ℝ} (heps : 0 ≤ eps) (v : ι → ℝ) :
    ∑ i, v i ^ 2 = Fintype.card ι * (rms eps v ^ 2 - eps) := by
  rw [rms_sq heps, meanSquare, add_sub_cancel_left, mul_div_cancel₀ _ (card_pos (ι := ι)).ne']

theorem abs_rms_sub_le {eps : ℝ} (heps : 0 < eps) (v w : ι → ℝ) :
    |rms eps v - rms eps w| ≤ nrm (fun i => v i - w i) / Real.sqrt (Fintype.card ι) := by
  have hd := Real.sqrt_pos.2 (card_pos (ι := ι))
  have hv := rms_pos heps v
  have hw := rms_pos heps w
  have scaled (u : ι → ℝ) : nrm u ^ 2 = Fintype.card ι * (rms eps u ^ 2 - eps) := by
    rw [nrm_sq, sum_sq_eq heps.le]
  have bound (u : ι → ℝ) : nrm u ≤ Real.sqrt (Fintype.card ι) * rms eps u := by
    apply le_of_sq_le_sq _ (mul_nonneg hd.le (rms_pos heps u).le)
    rw [mul_pow, Real.sq_sqrt (card_pos (ι := ι)).le, scaled]
    exact mul_le_mul_of_nonneg_left (by linarith) (card_pos (ι := ι)).le
  rw [le_div_iff₀ hd]
  have key : |rms eps v - rms eps w| * (rms eps v + rms eps w) * Real.sqrt (Fintype.card ι) ≤
      nrm (fun i => v i - w i) * (rms eps v + rms eps w) := by
    have e : (rms eps v - rms eps w) * (rms eps v + rms eps w) * Fintype.card ι =
        (nrm v - nrm w) * (nrm v + nrm w) := by
      have h₁ := scaled v
      have h₂ := scaled w
      linear_combination h₂ - h₁
    have hs : Real.sqrt (Fintype.card ι) * Real.sqrt (Fintype.card ι) = Fintype.card ι :=
      Real.mul_self_sqrt (card_pos (ι := ι)).le
    have ha := congrArg abs e
    rw [abs_mul, abs_mul, abs_mul, abs_of_pos (add_pos hv hw), abs_of_pos (card_pos (ι := ι)),
      abs_of_nonneg (add_nonneg (nrm_nonneg v) (nrm_nonneg w))] at ha
    have hb : |nrm v - nrm w| * (nrm v + nrm w) ≤
        nrm (fun i => v i - w i) * (Real.sqrt (Fintype.card ι) * (rms eps v + rms eps w)) :=
      mul_le_mul (abs_nrm_sub_le v w) (by linarith [bound v, bound w])
        (add_nonneg (nrm_nonneg v) (nrm_nonneg w)) (nrm_nonneg _)
    rw [← ha] at hb
    generalize Real.sqrt (Fintype.card ι) = s at hs hb hd ⊢
    rw [← hs] at hb
    refine le_of_mul_le_mul_right ?_ hd
    linarith
  have hsum := add_pos hv hw
  nlinarith [abs_nonneg (rms eps v - rms eps w)]

theorem nrm_rmsNorm_le {eps : ℝ} (heps : 0 < eps) (v : ι → ℝ) :
    nrm (rmsNorm eps v) ≤ Real.sqrt (Fintype.card ι) := by
  apply Real.sqrt_le_sqrt
  have hr := rms_pos heps v
  simp only [rmsNorm_eq, div_pow, ← Finset.sum_div]
  rw [sum_sq_eq heps.le, div_le_iff₀ (by positivity)]
  nlinarith [card_pos (ι := ι)]

/-- RMSNorm moves two points at most `1 / √(r x · r y)` times as far apart. -/
theorem sq_nrm_rmsNorm_sub_le {eps : ℝ} (heps : 0 < eps) (v w : ι → ℝ) :
    nrm (fun i => rmsNorm eps v i - rmsNorm eps w i) ^ 2 * (rms eps v * rms eps w) ≤
      nrm (fun i => v i - w i) ^ 2 := by
  have hv := rms_pos heps v
  have hw := rms_pos heps w
  rw [nrm_sq, nrm_sq]
  simp only [rmsNorm_eq]
  have expand : ∑ i, (v i / rms eps v - w i / rms eps w) ^ 2 =
      (∑ i, v i ^ 2) / rms eps v ^ 2 - 2 * (∑ i, v i * w i) / (rms eps v * rms eps w) +
        (∑ i, w i ^ 2) / rms eps w ^ 2 := by
    rw [Finset.sum_div, Finset.sum_div, Finset.mul_sum, Finset.sum_div, ← Finset.sum_sub_distrib,
      ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    field_simp
    ring
  have expand' : ∑ i, (v i - w i) ^ 2 = ∑ i, v i ^ 2 - 2 * ∑ i, v i * w i + ∑ i, w i ^ 2 := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [expand, expand', sum_sq_eq heps.le v, sum_sq_eq heps.le w]
  have hd := card_pos (ι := ι)
  generalize (Fintype.card ι : ℝ) = d at hd ⊢
  generalize rms eps v = r at hv ⊢
  generalize rms eps w = s at hw ⊢
  generalize ∑ i, v i * w i = c
  have e : (d * (r ^ 2 - eps) / r ^ 2 - 2 * c / (r * s) + d * (s ^ 2 - eps) / s ^ 2) * (r * s) =
      d * (r ^ 2 - eps) - 2 * c + d * (s ^ 2 - eps) - d * (r - s) ^ 2 * (1 + eps / (r * s)) := by
    field_simp
    ring
  rw [e]
  have : 0 ≤ d * (r - s) ^ 2 * (1 + eps / (r * s)) := by positivity
  linarith

end Transformer.Rotate90.CapriNano
