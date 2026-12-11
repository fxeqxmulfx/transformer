module

public import Transformer.CapriCenti.V3.Model
public import Transformer.CapriCenti.V3.Targets
public import Transformer.CapriCenti.V2.Loss

/-!
# Capri-Centi v3: the losses

Source: the capri_centi notes, `model_v3.md` §5 and §7 at revision `20f247b`. Every row with
something to predict adds a cross-entropy over the whole vocabulary, `ce`, against every row of
`Ê` (`ce_zero`): main row `t` its `target` (from pass 2 in the two-pass model, from pass 3 in the
three-pass one); row `k < 80` of the branch of a tile its pixel `k + 1`; and the row of the
branch's last pixel what the tile's row predicts, its own pixel or END_IMAGE (`branchTerm`). The
targets are the same in both models. `losses` splits the terms by their target: a text token goes
to `L_text`, all others to `L_img` (`loss_eq`). At the zero checkpoint every prediction costs
`ln 272`: an SD19 example in either order costs `ln 272` of text and `23,703 ln 272` of image,
five control tokens, `289·81 + 288` pixels and END_IMAGE once more.
-/

@[expose] public section

namespace Transformer.CapriCenti.V3

open Capri
open V2 (Image Pos pair sum_ite_countP)
open Landscape.Neural (crossEntropy rmsNorm)

section Ce

variable {s : Shape}

/-- §7, `ce(o, tok) = ln Σ_u e^{z_u} − z_tok` with the logits `z = o·Êᵀ` over the whole vocabulary. -/
noncomputable def ce (w : Weights s) (o : Row s ℝ) (tok : Token s) : ℝ :=
  crossEntropy (tiedLogit w o) tok

theorem tiedLogit_zero (h : Row s ℝ) (q : Token s) : tiedLogit (0 : Weights s) h q = 0 := by
  simp [tiedLogit, dot, realOps, CapriMilli.V1.embeddingRow, embedRow, rmsNorm]

/-- With all weights zero every logit is zero, and every prediction is uniform over the
vocabulary. -/
theorem ce_zero (o : Row s ℝ) (tok : Token s) : ce (0 : Weights s) o tok = Real.log (s.vocab : ℕ) := by
  rw [ce, show tiedLogit 0 o = fun _ => 0 from funext (tiedLogit_zero o)]
  simp only [crossEntropy, Real.exp_zero, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul, mul_one, sub_zero]

end Ce

variable (stack : StackConfig) (w : Weights shape)

/-- §7: `ce(o, tok)`, kept when `keep` holds of whether `tok` is a text token. -/
noncomputable def keptCe (keep : Bool → Bool) (o : Row shape ℝ) (tok : Token shape) : ℝ :=
  if keep (isText tok) then ce w o tok else 0

/-- §7: the term of main row `t`, its `target` if it has one. -/
noncomputable def mainTerm (passes : Passes) (keep : Bool → Bool) (X : List (Slot × Pos)) (t : ℕ) : ℝ :=
  ((target (X.map Prod.fst) t).map (keptCe w keep (mainHidden stack w passes X t))).getD 0

/-- §5, §7: the terms of the branch of row `t`, if it holds a tile `T`: branch row `k < 80`
predicts pixel `k + 1`, and the row of the last pixel the target of the tile's row. -/
noncomputable def branchTerm (keep : Bool → Bool) (X : List (Slot × Pos)) (t : ℕ) : ℝ :=
  match X[t]? with
  | some (.tile T, _) =>
    ∑ k : Fin 80, keptCe w keep (branchHidden stack w X t T k) (pixelToken (T k.succ).1) +
      ((target (X.map Prod.fst) t).map (keptCe w keep (branchHidden stack w X t T 80))).getD 0
  | _ => 0

/-- §7: the sum of the kept terms over all rows of `X`. -/
noncomputable def lossWith (passes : Passes) (keep : Bool → Bool) (X : List (Slot × Pos)) : ℝ :=
  ((List.range X.length).map fun t => mainTerm stack w passes keep X t + branchTerm stack w keep X t).sum

/-- §7, `loss`: all targets of the main stream and of the branches. -/
noncomputable def loss (passes : Passes) (X : List (Slot × Pos)) : ℝ := lossWith stack w passes (fun _ => true) X

/-- §7, `losses`: `L_text`, the terms whose target is a text token. -/
noncomputable def textLoss (passes : Passes) (X : List (Slot × Pos)) : ℝ := lossWith stack w passes id X

/-- §7, `losses`: `L_img`, all other terms: pixels and control tokens. -/
noncomputable def imageLoss (passes : Passes) (X : List (Slot × Pos)) : ℝ := lossWith stack w passes (!·) X

theorem keptCe_split (o : Row shape ℝ) (tok : Token shape) :
    keptCe w (fun _ => true) o tok = keptCe w id o tok + keptCe w (!·) o tok := by
  unfold keptCe
  cases isText tok <;> simp

/-- §7: the two parts add up to the loss. -/
theorem loss_eq (passes : Passes) (X : List (Slot × Pos)) :
    loss stack w passes X = textLoss stack w passes X + imageLoss stack w passes X := by
  have opt (o : Row shape ℝ) (y : Option (Token shape)) : (y.map (keptCe w (fun _ => true) o)).getD 0 =
      (y.map (keptCe w id o)).getD 0 + (y.map (keptCe w (!·) o)).getD 0 := by
    rcases y with _ | tok
    · simp
    · simp only [Option.map_some, Option.getD_some, keptCe_split]
  unfold loss textLoss imageLoss lossWith
  rw [← List.sum_map_add]
  refine congrArg List.sum (List.map_congr_left fun t _ => ?_)
  simp only [mainTerm, branchTerm, opt]
  rcases X[t]? with _ | ⟨_ | T, p⟩
  · simp only
    ring
  · simp only
    ring
  · simp only [keptCe_split, Finset.sum_add_distrib]
    ring

theorem ce_zero_shape (o : Row shape ℝ) (tok : Token shape) : ce (0 : Weights shape) o tok = Real.log 272 := by
  rw [ce_zero]
  norm_num [shape]

theorem mainTerm_zero (passes : Passes) (keep : Bool → Bool) (X : List (Slot × Pos)) :
    mainTerm stack 0 passes keep X =
      fun t => if ((target (X.map Prod.fst) t).map isText).any keep then Real.log 272 else 0 := by
  funext t
  unfold mainTerm keptCe
  rcases target (X.map Prod.fst) t with _ | tok
  · simp
  · simp only [Option.map_some, Option.getD_some, Option.any_some, ce_zero_shape]

theorem branchTerm_zero (keep : Bool → Bool) (X : List (Slot × Pos)) :
    branchTerm stack 0 keep X = fun t =>
      (if (isTile (X.map Prod.fst) t && keep false) then 80 * Real.log 272 else 0) +
        if (isTile (X.map Prod.fst) t && ((target (X.map Prod.fst) t).map isText).any keep) then
          Real.log 272 else 0 := by
  funext t
  unfold branchTerm isTile keptCe
  rw [List.map_map, List.getElem?_map]
  rcases X[t]? with _ | ⟨_ | T, p⟩
  · simp
  · simp only [Option.map_some, Function.comp_apply, Slot.kind]
    split_ifs <;> simp_all
  · rcases target (X.map Prod.fst) t with _ | tok <;>
      simp [Slot.kind, ce_zero_shape]

/-- §7 at the zero checkpoint: an SD19 example costs `ln 272` of text, the digit's prediction;
no branch row predicts a text token. -/
theorem textLoss_zero (passes : Passes) (img : Image) (c : Fin 10) (i : ℕ) :
    textLoss stack 0 passes (read (pair img c i)) = Real.log 272 := by
  obtain ⟨hl, h1, -, -, -, h0⟩ := targets_pair img c i
  simp only [rowsOf] at h1 h0
  simp only [textLoss, lossWith, hl, mainTerm_zero, branchTerm_zero, List.sum_map_add,
    sum_ite_countP, id, Bool.and_false, h1, h0]
  simp

/-- §7 at the zero checkpoint: 294 predictions of the main stream, five control tokens and the
pixels the 289 tiles start with; 289·80 of branch rows before the last pixel; and 289 of the
rows of the last pixels, 288 pixels and END_IMAGE. -/
theorem imageLoss_zero (passes : Passes) (img : Image) (c : Fin 10) (i : ℕ) :
    imageLoss stack 0 passes (read (pair img c i)) = 23703 * Real.log 272 := by
  obtain ⟨hl, -, h294, h289, h289', -⟩ := targets_pair img c i
  simp only [rowsOf] at h294 h289 h289'
  simp only [imageLoss, lossWith, hl, mainTerm_zero, branchTerm_zero, List.sum_map_add,
    sum_ite_countP, Bool.not_false, Bool.and_true, h294, h289, h289']
  push_cast
  ring

theorem loss_zero (passes : Passes) (img : Image) (c : Fin 10) (i : ℕ) :
    loss stack 0 passes (read (pair img c i)) = 23704 * Real.log 272 := by
  rw [loss_eq, textLoss_zero, imageLoss_zero]
  ring

end Transformer.CapriCenti.V3
