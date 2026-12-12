module

public import Transformer.CapriCenti.V3.Block
public import Transformer.CapriMilli.V1.StackDerivative

/-!
# Capri-Centi v4: the attention write

Source: the capri_centi notes, `model_v4.md`, its opening and §3, at revision `fca8582`. v4 takes
the norms of Capri-Milli v2, attention mask `26 = 8 + 16 + 2`. Head `h` of the projected queries
and head `h` of the projected keys of a row each go over their own RMS (`ε = 10⁻⁵`, the mean
over the head's `d_h` channels), then LeRoPE turns them as in v3 (`turnedHead`). The scores
`r_u = q̂·k̂[u]` enter SSMax without a norm: on sequence row `t` the weights are
`softmax(κ_h·ln(t + e)·r/√d_h)`, and the write is `rms(att·W_O)` (`attentionWrite`). v3's joint
divisor of `Q` and `K` (bit 4096) and its score RMSNorm (bit 8192) are gone.

LeRoPE keeps the length of a head (`sum_sq_rotateHeadAt`), and its RMS leaves it a squared length
below `d_h` (`sum_sq_rmsNorm_lt`). So `r/√d_h` lies strictly between `−√d_h` and `√d_h`
(`abs_score_div_lt`): between `−4` and `4` at `d_h = 16`, and only the SSMax factor stretches it.
The scores see only differences of positions (`attentionWrite_shift`), and the write is
differentiable in all weights along differentiable rows (`attentionWrite_differentiable`).

The notes compute in BF16, with FP32 sums and FP32 master weights in the optimizer (§2, §7, §9).
This is the model in real arithmetic, where every rounding is exact and the masters are the
parameters.
-/

@[expose] public section

namespace Transformer.CapriCenti.V4

open Capri
open CapriMilli.V1 (rotateHeadAt embeddingRow embeddingRow_differentiable rmsNorm_differentiable)
open Landscape.Neural (meanSquare rmsNorm rmsNorm_radicand_pos)
open Rotate90.CapriNano (softmax)
open V3 (shape)

variable {s : Shape}

/-- §3: head `h` of the projection `role` of row `x` (`0` for `W_q`, `1` for `W_k`), over its own
RMS (`ε = 10⁻⁵`, the mean over the head's `d_h` channels), turned by LeRoPE at `position`. -/
noncomputable def turnedHead (w : Weights s) (l : Layer s) (role : MatrixRole) (h : Head s)
    (position : Band s → ℝ) (x : Row s ℝ) : HeadChannel s → ℝ :=
  rotateHeadAt (pairedBaseFrequency s) w position
    (rmsNorm rowEps (project realOps x (fun i j => w (.matrix l role i (h, j)))))

/-- §3: the attention write of row `t` over the visible rows `0..t` at their positions,
`rms(concat_h(Σ_u a_u·v[u, h])·W_O)`, with `r_u = q̂[t, h]·k̂[u, h]` and
`a = softmax(κ_h·ln(t + e)·r/√d_h)`. -/
noncomputable def attentionWrite (w : Weights s) (l : Layer s) (t : ℕ)
    (position : Fin (t + 1) → Band s → ℝ) (x : Row s ℝ) (visible : Fin (t + 1) → Row s ℝ) :
    Row s ℝ :=
  let value (u : Fin (t + 1)) := project realOps (visible u) (fun i j => w (.matrix l 2 i j))
  let mix : Row s ℝ := fun (h, i) =>
    let q := turnedHead w l 0 h (position (Fin.last t)) x
    let r (u : Fin (t + 1)) := dot realOps q (turnedHead w l 1 h (position u) (visible u))
    let a := softmax fun u => w (.scoreScale l h) * ssmaxRowLog t * r u / Real.sqrt s.headWidth
    ∑ u, a u * value u (h, i)
  rmsNorm rowEps (project realOps mix (fun i j => w (.matrix l 3 i j)))

/-- §3: LeRoPE turns the pair of each band and keeps the squared length of a head. -/
theorem sum_sq_rotateHeadAt (base : Band s → ℝ) (w : Weights s) (position : Band s → ℝ)
    (x : HeadChannel s → ℝ) : ∑ i, rotateHeadAt base w position x i ^ 2 = ∑ i, x i ^ 2 := by
  simp only [Fintype.sum_prod_type, Fin.sum_univ_two, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  simp only [rotateHeadAt, ↓reduceIte, Fin.isValue, one_ne_zero]
  linear_combination (x (0, j) ^ 2 + x (1, j) ^ 2) *
    Real.cos_sq_add_sin_sq (position j * (base j * Real.exp (w (.frequency j))))

/-- §2: with `ε > 0`, `rms` leaves a vector of `n > 0` entries a squared length below `n`. -/
theorem sum_sq_rmsNorm_lt {W : Type*} [Fintype W] [Nonempty W] {eps : ℝ} (heps : 0 < eps)
    (v : W → ℝ) : ∑ i, rmsNorm eps v i ^ 2 < Fintype.card W := by
  have hpos := rmsNorm_radicand_pos heps v
  have hn : (0 : ℝ) < Fintype.card W := by exact_mod_cast Fintype.card_pos
  have hm : ∑ i, v i ^ 2 = Fintype.card W * meanSquare v := by
    unfold meanSquare
    field_simp
  simp only [rmsNorm, div_pow, Real.sq_sqrt hpos.le, ← Finset.sum_div, hm]
  rw [div_lt_iff₀ hpos]
  nlinarith [mul_pos hn heps]

example (v : Fin 3 → ℝ) : ∑ i, rmsNorm (1 / 100000) v i ^ 2 < 3 := by
  simpa using sum_sq_rmsNorm_lt (by norm_num : (0 : ℝ) < 1 / 100000) v

theorem headWidth_pos (s : Shape) : (0 : ℝ) < s.headWidth := by
  unfold Shape.headWidth
  exact_mod_cast Nat.mul_pos two_pos s.bands.pos

/-- §3: a query or a key of v4 has a squared length below `d_h`: unit RMS, less `ε`. -/
theorem sum_sq_turnedHead_lt (w : Weights s) (l : Layer s) (role : MatrixRole) (h : Head s)
    (position : Band s → ℝ) (x : Row s ℝ) :
    ∑ i, turnedHead w l role h position x i ^ 2 < s.headWidth := by
  have : Nonempty (HeadChannel s) := ⟨(0, ⟨0, s.bands.pos⟩)⟩
  rw [turnedHead, sum_sq_rotateHeadAt]
  convert sum_sq_rmsNorm_lt (W := HeadChannel s) (by norm_num [rowEps] : (0 : ℝ) < rowEps) _
  simp [Shape.headWidth]

/-- §3: without a score norm, `r/√d_h` lies strictly between `−√d_h` and `√d_h`, for any weights,
rows and positions. -/
theorem abs_score_div_lt (w : Weights s) (l : Layer s) (h : Head s) (a b : Band s → ℝ)
    (x y : Row s ℝ) :
    |dot realOps (turnedHead w l 0 h a x) (turnedHead w l 1 h b y) / Real.sqrt s.headWidth| <
      Real.sqrt s.headWidth := by
  have hd := headWidth_pos s
  have hq := sum_sq_turnedHead_lt w l 0 h a x
  have hk := sum_sq_turnedHead_lt w l 1 h b y
  have hr : |dot realOps (turnedHead w l 0 h a x) (turnedHead w l 1 h b y)| < s.headWidth := by
    refine abs_lt_of_sq_lt_sq ?_ hd.le
    calc dot realOps (turnedHead w l 0 h a x) (turnedHead w l 1 h b y) ^ 2
        ≤ (∑ i, turnedHead w l 0 h a x i ^ 2) * ∑ i, turnedHead w l 1 h b y i ^ 2 :=
          Finset.sum_mul_sq_le_sq_mul_sq _ _ _
      _ < (s.headWidth : ℝ) ^ 2 := by
          rw [sq]
          exact mul_lt_mul'' hq hk (Finset.sum_nonneg fun _ _ => sq_nonneg _)
            (Finset.sum_nonneg fun _ _ => sq_nonneg _)
  have hs := Real.sqrt_pos.2 hd
  rw [abs_div, abs_of_pos hs, div_lt_iff₀ hs, Real.mul_self_sqrt hd.le]
  exact hr

/-- §3 at `d_h = 16`, the SD19 shape: `r/4` lies between `−4` and `4`. -/
example (w : Weights shape) (l : Layer shape) (h : Head shape) (a b : Band shape → ℝ)
    (x y : Row shape ℝ) :
    |dot realOps (turnedHead w l 0 h a x) (turnedHead w l 1 h b y) / 4| < 4 := by
  have e : Real.sqrt shape.headWidth = 4 := by
    rw [show (shape.headWidth : ℝ) = 4 ^ 2 by norm_num [shape, Shape.headWidth]]
    exact Real.sqrt_sq (by norm_num)
  simpa only [e] using abs_score_div_lt w l h a b x y

/-- §2–§3: moving every position by the same `c` keeps the attention write. -/
theorem attentionWrite_shift (w : Weights s) (l : Layer s) (t : ℕ)
    (position : Fin (t + 1) → Band s → ℝ) (c : Band s → ℝ) (x : Row s ℝ)
    (visible : Fin (t + 1) → Row s ℝ) :
    attentionWrite w l t (fun u j => position u j + c j) x visible =
      attentionWrite w l t position x visible := by
  simp only [attentionWrite, turnedHead, V3.dot_rotateHeadAt_shift]

theorem turnedHead_differentiable (l : Layer s) (role : MatrixRole) (h : Head s)
    (position : Band s → ℝ) {x : Weights s → Row s ℝ} (hx : ∀ i, Differentiable ℝ (fun w => x w i))
    (i : HeadChannel s) : Differentiable ℝ (fun w => turnedHead w l role h position (x w) i) := by
  have hn (k : HeadChannel s) : Differentiable ℝ (fun w =>
      rmsNorm rowEps (project realOps (x w) (fun a b => w (.matrix l role a (h, b)))) k) := by
    refine rmsNorm_differentiable (by norm_num [rowEps]) (fun k => ?_) k
    unfold project realOps
    fun_prop
  rcases i with ⟨side, j⟩
  have hw : Differentiable ℝ (fun w : Weights s => w (.frequency j)) := differentiable_apply _
  unfold turnedHead rotateHeadAt
  by_cases e : side = 0
  · simp only [e, ite_true]
    fun_prop
  · simp only [e, ite_false]
    fun_prop

example (l : Layer s) (h : Head s) (tok : Token s) (i : HeadChannel s) :
    Differentiable ℝ (fun w => turnedHead w l 0 h (fun _ => 0) (embeddingRow w tok) i) :=
  turnedHead_differentiable l 0 h _ (embeddingRow_differentiable tok) i

/-- §3: the attention write is differentiable in all weights along a differentiable query row and
differentiable visible rows. -/
theorem attentionWrite_differentiable (l : Layer s) (t : ℕ) (position : Fin (t + 1) → Band s → ℝ)
    {x : Weights s → Row s ℝ} {v : Weights s → Fin (t + 1) → Row s ℝ}
    (hx : ∀ i, Differentiable ℝ (fun w => x w i)) (hv : ∀ u i, Differentiable ℝ (fun w => v w u i))
    (j : Channel s) : Differentiable ℝ (fun w => attentionWrite w l t position (x w) (v w) j) := by
  let z (h : Head s) (w : Weights s) (u : Fin (t + 1)) := w (.scoreScale l h) * ssmaxRowLog t *
    dot realOps (turnedHead w l 0 h (position (Fin.last t)) (x w)) (turnedHead w l 1 h (position u) (v w u)) /
      Real.sqrt s.headWidth
  have dz (h : Head s) (u : Fin (t + 1)) : Differentiable ℝ (fun w => z h w u) := by
    have hq (i) := turnedHead_differentiable l 0 h (position (Fin.last t)) hx i
    have hk (i) := turnedHead_differentiable l 1 h (position u) (hv u) i
    have hf : Differentiable ℝ (fun w : Weights s => w (.scoreScale l h)) := differentiable_apply _
    unfold z dot realOps
    fun_prop
  have da (h : Head s) (u : Fin (t + 1)) : Differentiable ℝ (fun w => softmax (z h w) u) := by
    have hd : Differentiable ℝ (fun w => ∑ i, Real.exp (z h w i)) :=
      Differentiable.fun_sum fun i _ => (dz h i).exp
    simp only [softmax, div_eq_mul_inv]
    exact ((dz h u).exp).mul (hd.fun_inv fun w =>
      (Finset.sum_pos (fun i _ => Real.exp_pos (z h w i)) Finset.univ_nonempty).ne')
  have dv (u) (i : Channel s) : Differentiable ℝ
      (fun w => project realOps (v w u) (fun a b => w (.matrix l 2 a b)) i) := by
    have := hv u
    unfold project realOps
    fun_prop
  unfold attentionWrite
  refine rmsNorm_differentiable (by norm_num [rowEps]) (fun i => ?_) j
  have hm (k : Channel s) : Differentiable ℝ (fun w => ∑ u, softmax (z k.1 w) u *
      project realOps (v w u) (fun a b => w (.matrix l 2 a b)) k) :=
    Differentiable.fun_sum fun u _ => (da k.1 u).mul (dv u k)
  change Differentiable ℝ (fun w => ∑ k, (∑ u, softmax (z k.1 w) u *
    project realOps (v w u) (fun a b => w (.matrix l 2 a b)) k) * w (.matrix l 3 k i))
  exact Differentiable.fun_sum fun k _ => (hm k).mul (differentiable_apply _)

example (l : Layer s) (tok : Token s) (j : Channel s) :
    Differentiable ℝ (fun w => attentionWrite w l 0 (fun _ _ => 0) (embeddingRow w tok)
      (fun _ => embeddingRow w tok) j) :=
  attentionWrite_differentiable l 0 _ (embeddingRow_differentiable tok)
    (fun _ => embeddingRow_differentiable tok) j

end Transformer.CapriCenti.V4
