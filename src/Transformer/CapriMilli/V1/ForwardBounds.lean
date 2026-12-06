module

public import Transformer.CapriMilli.V1
public import Mathlib.Analysis.Normed.Lp.PiLp

/-!
# Forward bounds for Capri-Milli v1

Field Notes “Capri-Milli v1”, “Where does a token go?”. Each of the
block's two writes has RMS at most the depth gain. Replayed messages
contribute at every middle block, and the tied readout obeys Cauchy–Schwarz.
-/

@[expose] public section

namespace Transformer.CapriMilli.V1

open Capri (Shape Weights Token Row Layer Channel MiddlePasses addWrite dot gain realOps rowEps)
open Landscape.Neural (meanSquare rmsNorm rmsNorm_radicand_pos)

variable {s : Shape} {document : ℕ+}

private theorem channel_card (s : Shape) : Fintype.card (Channel s) = s.width := by
  simp [Capri.Shape.width, Capri.Shape.headWidth]

private theorem width_pos (s : Shape) : 0 < (s.width : ℝ) := by
  exact_mod_cast Nat.mul_pos s.heads.pos (Nat.mul_pos (by decide : 0 < 2) s.bands.pos)

private theorem gain_nonneg (s : Shape) : 0 ≤ gain s := by
  unfold gain
  positivity

/-- Root mean square of one residual row of the v1 model. -/
noncomputable def rowRMS (x : Row s ℝ) : ℝ :=
  ‖(WithLp.toLp 2 x : EuclideanSpace ℝ (Channel s))‖ / Real.sqrt s.width

private theorem normSq (x : Row s ℝ) :
    ‖(WithLp.toLp 2 x : EuclideanSpace ℝ (Channel s))‖ ^ 2 = ∑ i, x i ^ 2 := by
  rw [EuclideanSpace.norm_eq, Real.sq_sqrt (by positivity)]
  simp [Real.norm_eq_abs]

private theorem rms_row_le_one (x : Row s ℝ) : rowRMS (rmsNorm rowEps x) ≤ 1 := by
  have hmean : meanSquare x =
      ‖(WithLp.toLp 2 x : EuclideanSpace ℝ (Channel s))‖ ^ 2 / s.width := by
    rw [meanSquare, channel_card, normSq]
  have hpos : 0 < rowEps + meanSquare x := rmsNorm_radicand_pos (by norm_num [rowEps]) x
  have hrs : 0 < Real.sqrt (rowEps + meanSquare x) := Real.sqrt_pos.mpr hpos
  have hwidth : 0 < Real.sqrt (s.width : ℝ) := Real.sqrt_pos.mpr (width_pos s)
  have hscale : rmsNorm rowEps x = (Real.sqrt (rowEps + meanSquare x))⁻¹ • x := by
    funext i
    simp [rmsNorm, div_eq_mul_inv, mul_comm]
  rw [hscale, rowRMS, WithLp.toLp_smul, norm_smul, Real.norm_eq_abs,
    abs_of_nonneg (inv_nonneg.mpr hrs.le), inv_mul_eq_div, div_div, div_le_one (mul_pos hrs hwidth)]
  apply le_of_sq_le_sq _ (mul_nonneg hrs.le hwidth.le)
  rw [mul_pow, Real.sq_sqrt hpos.le, Real.sq_sqrt (width_pos s).le, hmean,
    add_mul, div_mul_cancel₀ _ (width_pos s).ne']
  exact le_add_of_nonneg_left (by unfold rowEps; positivity)

private theorem rowRMS_addWrite_le (x y : Row s ℝ) :
    rowRMS (addWrite realOps (gain s) x y) ≤ rowRMS x + gain s * rowRMS y := by
  change rowRMS (x + gain s • y) ≤ _
  rw [rowRMS, rowRMS, rowRMS, WithLp.toLp_add, WithLp.toLp_smul]
  calc
    _ ≤ (‖(WithLp.toLp 2 x : EuclideanSpace ℝ (Channel s))‖ +
        ‖gain s • (WithLp.toLp 2 y : EuclideanSpace ℝ (Channel s))‖) /
        Real.sqrt s.width :=
      div_le_div_of_nonneg_right (norm_add_le _ _) (Real.sqrt_nonneg _)
    _ = _ := by rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (gain_nonneg s), add_div]; ring

/-- Each block can add at most two depth gains to the RMS at any query token. -/
theorem block_rowRMS_le (w : Weights s) (l : Layer s)
    (x : Fin (document : ℕ) → Row s ℝ) (t : Fin (document : ℕ)) :
    rowRMS (block w l x t) ≤ rowRMS (x t) + 2 * gain s := by
  unfold block blockAt blockAtWith blockAtWithGain
  dsimp only
  apply (rowRMS_addWrite_le _ _).trans
  have ha := rowRMS_addWrite_le (x t)
    (attentionWrite w l t.val (x t) (fun u => x (u.castLE t.isLt)))
  have hwrite : rowRMS (attentionWrite w l t.val (x t) (fun u => x (u.castLE t.isLt))) ≤ 1 :=
    rms_row_le_one _
  have hffn : rowRMS (ffnWrite w l
      (addWrite realOps (gain s) (x t)
        (attentionWrite w l t.val (x t) (fun u => x (u.castLE t.isLt))))) ≤ 1 :=
    rms_row_le_one _
  dsimp only [attentionWrite, Fin.castLE] at ha hwrite hffn ⊢
  linarith [mul_le_mul_of_nonneg_left hwrite (gain_nonneg s),
    mul_le_mul_of_nonneg_left hffn (gain_nonneg s)]

private theorem fold_middle_le (w : Weights s) (layers : List (Layer s))
    (x : Fin (document : ℕ) → Row s ℝ) (message : Fin (document : ℕ) → Option (Row s ℝ))
    (a b : ℝ) (hx : ∀ t, rowRMS (x t) ≤ a) (hb : 0 ≤ b)
    (hm : ∀ t y, message t = some y → rowRMS y ≤ b) :
    ∀ t, rowRMS (layers.foldl (fun x l => block w l (Capri.addMessage realOps x message)) x t) ≤
      a + layers.length * (2 * gain s + gain s * b) := by
  induction layers generalizing x a with
  | nil => simpa using hx
  | cons l ls ih =>
    have hstep : ∀ t, rowRMS (block w l (Capri.addMessage realOps x message) t) ≤
        a + (2 * gain s + gain s * b) := by
      intro t
      apply (block_rowRMS_le w l _ t).trans
      unfold Capri.addMessage
      cases h : message t with
      | none => linarith [hx t, mul_nonneg (gain_nonneg s) hb]
      | some y =>
        linarith [hx t, rowRMS_addWrite_le (x t) y,
          mul_le_mul_of_nonneg_left (hm t y h) (gain_nonneg s)]
    intro t
    simp only [List.foldl_cons, List.length_cons, Nat.cast_add, Nat.cast_one]
    linarith only [ih _ _ hstep t]

private theorem middleLength (s : Shape) : (Capri.middleLayers s).length = (s.layers : ℕ) - 2 := by
  simp only [Capri.middleLayers, List.length_take, List.length_drop, List.length_finRange]
  omega

/-- RMS cap after the first middle pass and `extra` further passes. The
coefficient of the previous cap counts one replay write per middle block. -/
noncomputable def middleRMSBound (s : Shape) : ℕ → ℝ
  | 0 => 1 + 2 * gain s * (1 + ((s.layers : ℕ) - 2 : ℕ))
  | n + 1 => middleRMSBound s 0 +
      (((s.layers : ℕ) - 2 : ℕ) : ℝ) * gain s * middleRMSBound s n

private theorem middleRMSBound_nonneg (s : Shape) (n : ℕ) : 0 ≤ middleRMSBound s n := by
  have hg := gain_nonneg s
  induction n with
  | zero => unfold middleRMSBound; positivity
  | succ n ih => rw [middleRMSBound, middleRMSBound]; positivity

private theorem replay_rowRMS_le (w : Weights s) (start : Fin (document : ℕ) → Row s ℝ)
    (hstart : ∀ t, rowRMS (start t) ≤ 1 + 2 * gain s) (n : ℕ) :
    ∀ t, rowRMS (InklingLoop.passes (Capri.middleWith realOps (block w)) id start n t)
      ≤ middleRMSBound s n := by
  induction n with
  | zero =>
    intro t
    rw [InklingLoop.passes, Capri.middleWith, middleRMSBound]
    have h := fold_middle_le w (Capri.middleLayers s) start (fun _ => none)
      (1 + 2 * gain s) 0 hstart le_rfl (by simp) t
    rw [middleLength] at h
    linarith only [h]
  | succ n ih =>
    intro t
    rw [InklingLoop.passes, Capri.middleWith, middleRMSBound, middleRMSBound]
    simp only [id_eq]
    have h := fold_middle_le w (Capri.middleLayers s) start
      (fun j => some (InklingLoop.passes (Capri.middleWith realOps (block w)) id start n j))
      (1 + 2 * gain s) (middleRMSBound s n) hstart (middleRMSBound_nonneg s n)
      (by intro j y h; cases h; exact ih j) t
    rw [middleLength] at h
    linarith only [h]

/-- Residual RMS cap at the tied readout. With one stored block there is no
second boundary. With two, the middle stack is empty. -/
noncomputable def finalRMSBound (s : Shape) (passes : MiddlePasses) : ℝ :=
  if (s.layers : ℕ) = 1 then 1 + 2 * gain s
  else middleRMSBound s ((passes : ℕ) - 1) + 2 * gain s

private theorem final_rowRMS_le (w : Weights s) (tokens : Fin (document : ℕ) → Token s)
    (passes : MiddlePasses) (t : Fin (document : ℕ)) :
    rowRMS (Capri.runStack realOps (block w) id passes (fun i => embeddingRow w (tokens i)) t)
      ≤ finalRMSBound s passes := by
  let start := block w (Capri.firstLayer s) (fun i => embeddingRow w (tokens i))
  have hstart (j : Fin (document : ℕ)) : rowRMS (start j) ≤ 1 + 2 * gain s :=
    (block_rowRMS_le _ _ _ _).trans (add_le_add (rms_row_le_one _) le_rfl)
  unfold Capri.runStack finalRMSBound
  by_cases h : (s.layers : ℕ) = 1
  · simpa only [ite_eq_left h] using hstart t
  rw [ite_eq_right h, ite_eq_right h]
  apply (block_rowRMS_le w _ _ t).trans
  refine add_le_add ?_ le_rfl
  split
  · exact replay_rowRMS_le w start hstart _ t
  · next htwo =>
    have hn : (s.layers : ℕ) - 2 = 0 := by omega
    have hb (n : ℕ) : middleRMSBound s n = 1 + 2 * gain s := by
      cases n <;> simp [middleRMSBound, hn]
    rw [hb]
    exact hstart t

/-- Both signed endpoints for every tied logit at the given replay budget. -/
theorem forward_abs_le (w : Weights s) (tokens : Fin (document : ℕ) → Token s)
    (passes : MiddlePasses) (t : Fin (document : ℕ)) (q : Token s) :
    |forward passes w tokens t q| ≤ s.width * finalRMSBound s passes := by
  let x := Capri.runStack realOps (block w) id passes (fun i => embeddingRow w (tokens i)) t
  let y := embeddingRow w q
  have hr : 0 < Real.sqrt (s.width : ℝ) := Real.sqrt_pos.mpr (width_pos s)
  have hx := (div_le_iff₀ hr).1 (final_rowRMS_le w tokens passes t)
  change ‖(WithLp.toLp 2 x : EuclideanSpace ℝ (Channel s))‖ ≤
    finalRMSBound s passes * Real.sqrt s.width at hx
  have hy := (div_le_iff₀ hr).1 (rms_row_le_one (s := s) (Capri.embedRow w q))
  have hdot := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ x y
  rw [← normSq x, ← normSq y] at hdot
  have habs : |forward passes w tokens t q| ≤
      ‖(WithLp.toLp 2 x : EuclideanSpace ℝ (Channel s))‖ *
      ‖(WithLp.toLp 2 y : EuclideanSpace ℝ (Channel s))‖ := by
    apply le_of_sq_le_sq _ (by positivity)
    simpa [forward, forwardAt, forwardAtWith, block, blockAt, x, y, dot, realOps, mul_pow] using hdot
  refine habs.trans ?_
  calc
    _ ≤ (finalRMSBound s passes * Real.sqrt s.width) * (1 * Real.sqrt s.width) :=
      mul_le_mul hx hy (norm_nonneg _) ((norm_nonneg _).trans hx)
    _ = _ := by
      rw [one_mul, mul_assoc, ← pow_two, Real.sq_sqrt (width_pos s).le, mul_comm]

/-- The zero checkpoint attains zero logit magnitude at every pass budget. -/
theorem forward_zero_weights (passes : MiddlePasses)
    (tokens : Fin (document : ℕ) → Token s) (t : Fin (document : ℕ)) (q : Token s) :
    forward passes (fun _ => 0) tokens t q = 0 := by
  simp [forward, forwardAt, forwardAtWith, embeddingRow, Capri.embedRow, rmsNorm, dot, realOps]

end Transformer.CapriMilli.V1
