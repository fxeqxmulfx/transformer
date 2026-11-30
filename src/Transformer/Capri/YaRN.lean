module

public import Transformer.Capri.Forward
public import Transformer.RoPE.LeRoPE.SectionD2_NTKByParts
public import Transformer.RoPE.YaRN.Section3_Temperature

/-!
# Full YaRN inference in Capri

Karypis et al., arXiv:2607.10134v1, §7 and Appendix D.2, apply
NTK-by-parts to the learned LeRoPE frequencies, then sharpen the
attention logits before softmax. Both factors use the full document
length. The weight view below realizes both effects through the shared
Capri decoder. The learned checkpoint remains the input to inference.
Source: `experiments/capri/src/engine/yarn.rs` and `forward_yarn`.
-/

@[expose] public section

namespace Transformer.Capri

open Transformer.RoPE.YaRN

variable {s : Shape}

/-- LeRoPE Appendix D.2 uses the pre-softmax logit multiplier
`(1 + c * log(max(1, L_doc / L_train)))²`. -/
noncomputable def yarnLogitGain (training document : ℕ+) (c : ℝ) : ℝ :=
  (1 + c * Real.log (contextScale (training : ℕ) (document : ℕ))) ^ 2

/-- LeRoPE Appendix D.2 with `c = 0.1` uses YaRN's original fitted gain
(Peng et al., arXiv:2309.00071v3, §3.3, Eqs. (14)–(15)). -/
theorem yarnLogitGain_default (training document : ℕ+) :
    yarnLogitGain training document (1 / 10) =
      logitGain (contextScale (training : ℕ) (document : ℕ)) := by
  unfold yarnLogitGain logitGain lengthGain
  ring

/-- The scaled log-frequency offsets and SSMax head scales used for the
current document. Every other coordinate is read directly from the checkpoint. -/
noncomputable def yarnInferenceWeights (training document : ℕ+) (c : ℝ)
    (w : Weights s) : Weights s
  | .frequency j =>
    let φ := frequency realOps .leRoPE w j
    let ψ := yarnFrequency φ (contextScale (training : ℕ) (document : ℕ)) (training : ℕ)
    w (.frequency j) + Real.log (ψ / φ)
  | .scoreScale l h => yarnLogitGain training document c * w (.scoreScale l h)
  | i => w i

private theorem learnedFrequency_pos (w : Weights s) (j : Band s) :
    0 < frequency realOps .leRoPE w j :=
  mul_pos (Real.rpow_pos_of_pos (by norm_num) _) (Real.exp_pos _)

/-- In LeRoPE Appendix D.2 the band rotation count uses the learned
frequency. The transformed log-offset produces exactly its NTK-by-parts frequency. -/
theorem frequency_yarn (training document : ℕ+) (c : ℝ) (w : Weights s) (j : Band s) :
    frequency realOps .leRoPE (yarnInferenceWeights training document c w) j =
      yarnFrequency (frequency realOps .leRoPE w j)
        (contextScale (training : ℕ) (document : ℕ)) (training : ℕ) := by
  let φ := frequency realOps .leRoPE w j
  let ψ := yarnFrequency φ (contextScale (training : ℕ) (document : ℕ)) (training : ℕ)
  have hφ : 0 < φ := learnedFrequency_pos w j
  have hψ : 0 < ψ := yarn_frequency_positive hφ (context_scale_ge_one _ _) _
  change baseFrequency s j * Real.exp (w (.frequency j) + Real.log (ψ / φ)) = ψ
  rw [Real.exp_add, Real.exp_log (div_pos hψ hφ), ← mul_assoc]
  change φ * (ψ / φ) = ψ
  rw [← mul_div_assoc, mul_div_cancel_left₀ _ hφ.ne']

/-- The adapted Capri frequency uses LeRoPE Appendix D.2's explicit
NTK-by-parts multiplier on the checkpoint frequency. -/
theorem frequency_yarn_eq_ntk (training document : ℕ+) (c : ℝ) (w : Weights s) (j : Band s) :
    frequency realOps .leRoPE (yarnInferenceWeights training document c w) j =
      RoPE.LeRoPE.ntkMultiplier (training : ℕ) (document : ℕ)
        (frequency realOps .leRoPE w j) * frequency realOps .leRoPE w j := by
  rw [frequency_yarn, RoPE.LeRoPE.ntkMultiplier_mul_eq_yarnFrequency
    (by exact_mod_cast training.pos) (by exact_mod_cast document.pos)]

/-- At each head and visible key, the full LeRoPE Appendix D.2 recipe
multiplies the frequency-only SSMax logit by the YaRN gain before softmax. -/
theorem headScores_yarn (training document : ℕ+) (c : ℝ) (w : Weights s)
    (l : Layer s) (h : Head s) (t : ℕ) (query : Row s ℝ)
    (visible : Fin (t + 1) → Row s ℝ) (u : Fin (t + 1)) :
    headScores realOps .leRoPE (yarnInferenceWeights training document c w) l h t query visible u =
      yarnLogitGain training document c *
        headScores realOps .leRoPE (yarnInferenceWeights training document 0 w) l h t query visible u := by
  have positioned (i : ℕ) (x : HeadChannel s → ℝ) :
      positionedHead realOps .leRoPE (yarnInferenceWeights training document c w) i x =
        positionedHead realOps .leRoPE (yarnInferenceWeights training document 0 w) i x := by
    funext ⟨side, band⟩
    simp only [positionedHead, frequency_yarn]
  simp only [headScores, reduceCtorEq, ite_false]
  rw [positioned, positioned]
  simp only [yarnInferenceWeights, realOps]
  rw [show yarnLogitGain training document 0 = 1 by simp [yarnLogitGain], one_mul]
  ring

/-- When the document fits the training window, LeRoPE Appendix D.2
sets both inference factors to one. -/
theorem yarnInferenceWeights_of_le (training document : ℕ+) (c : ℝ) (w : Weights s)
    (h : (document : ℕ) ≤ (training : ℕ)) : yarnInferenceWeights training document c w = w := by
  have scale : contextScale (training : ℕ) (document : ℕ) = 1 :=
    context_scale_unextended (by exact_mod_cast training.pos) (by exact_mod_cast h)
  funext i
  cases i <;> try rfl
  · simp [yarnInferenceWeights, yarnLogitGain, scale]
  · simp [yarnInferenceWeights, scale, yarn_frequency_one, (learnedFrequency_pos w _).ne']

/-- Capri inference with Appendix D.2's full, per-document YaRN recipe
at a position in the document. The same factors reach every block application. -/
noncomputable def forwardYarn (w : Weights s) (tokens : ℕ → Token s)
    (training document : ℕ+) (t : Fin (document : ℕ))
    (passes : MiddlePasses := trainedPasses) (c : ℝ := 1 / 10) : Token s → ℝ :=
  logits realOps .leRoPE passes (yarnInferenceWeights training document c w) tokens t.val

/-- The Appendix D.2 inference path preserves the original Capri logits
throughout documents within the training window. -/
theorem forwardYarn_of_le (w : Weights s) (tokens : ℕ → Token s)
    (training document : ℕ+) (t : Fin (document : ℕ)) (passes : MiddlePasses) (c : ℝ)
    (h : (document : ℕ) ≤ (training : ℕ)) :
    forwardYarn w tokens training document t passes c =
      logits realOps .leRoPE passes w tokens t.val := by
  unfold forwardYarn
  rw [yarnInferenceWeights_of_le training document c w h]

/-- With the document length fixed, Appendix D.2's factors preserve the
causal dependence of Capri logits on the token prefix at any replay budget. -/
theorem forwardYarn_agree (w : Weights s) (x y : ℕ → Token s)
    (training document : ℕ+) (t : Fin (document : ℕ)) (passes : MiddlePasses) (c : ℝ)
    (h : InklingLoop.Agree t.val x y) :
    forwardYarn w x training document t passes c = forwardYarn w y training document t passes c :=
  logits_agree realOps .leRoPE passes (yarnInferenceWeights training document c w) t.val x y h
    t.val (Nat.le_refl _)

example : yarnLogitGain 8 128 (1 / 10) = logitGain 16 := by
  rw [yarnLogitGain_default]
  norm_num [contextScale]

private def tiny : Shape := ⟨2, 1, 1, 3, 128, none⟩

example (w : Weights tiny) : yarnInferenceWeights 8 4 (1 / 10) w = w :=
  yarnInferenceWeights_of_le 8 4 (1 / 10) w (by decide)

example (w : Weights tiny) (tokens : ℕ → Token tiny) :
    forwardYarn w tokens 8 4 3 2 = logits realOps .leRoPE 2 w tokens 3 :=
  forwardYarn_of_le w tokens 8 4 3 2 _ (by decide)

example (w : Weights tiny) :
    forwardYarn w (fun _ => 0) 8 128 0 2 =
      forwardYarn w (fun i => if i = 0 then 0 else 1) 8 128 0 2 := by
  apply forwardYarn_agree
  intro i hi
  change i ≤ 0 at hi
  have : i = 0 := by omega
  simp [this]

end Transformer.Capri
