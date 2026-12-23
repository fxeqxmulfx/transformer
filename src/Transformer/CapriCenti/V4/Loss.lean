module

public import Transformer.CapriCenti.V4.Model
public import Transformer.CapriCenti.V3.Loss

/-!
# Capri-Centi v4: the losses

Source: the capri_centi notes, `model_v4.md` §5 and §7 at revision `fca8582`. The terms are those
of v3 over v4's rows. Every row with something to predict adds a cross-entropy over the whole
vocabulary, `V3.ce`, against every row of `Ê`: main row `t` its `target` (from pass 2 in the
two-pass model, from pass 3 in the three-pass one); row `k < 80` of the branch of a tile its pixel
`k + 1`; and the row of the branch's last pixel what the tile's row predicts, its own pixel or
END_IMAGE (`branchTerm`). `losses` splits the terms by their target: a text token goes to
`L_text`, all others to `L_img` (`loss_eq`). At the zero checkpoint every prediction costs
`ln 272`: an SD19 example in either order costs `ln 272` of text and `23,703 ln 272` of image.
The notes sum the logits in FP32 (`Logits`); in real arithmetic they are `o·Êᵀ`.
-/

@[expose] public section

namespace Transformer.CapriCenti.V4

open Capri
open V2 (Image Pos pair sum_ite_countP)
open V3 (shape Slot Passes read target isText isTile rowsOf targets_pair keptCe keptCe_split
  ce_zero_shape)

variable (activation : ℝ → ℝ) (w : Weights shape)

/-- §7: the term of main row `t`, its `target` if it has one. -/
noncomputable def mainTerm (passes : Passes) (keep : Bool → Bool) (X : List (Slot × Pos)) (t : ℕ) :
    ℝ :=
  ((target (X.map Prod.fst) t).map (keptCe w keep (mainHidden activation w passes X t))).getD 0

/-- §5, §7: the terms of the branch of row `t`, if it holds a tile `T`: branch row `k < 80`
predicts pixel `k + 1`, and the row of the last pixel the target of the tile's row. -/
noncomputable def branchTerm (keep : Bool → Bool) (X : List (Slot × Pos)) (t : ℕ) : ℝ :=
  match X[t]? with
  | some (.tile T, _) =>
    ∑ k : Fin 80, keptCe w keep (branchHidden activation w X t T k) (V3.pixelToken (T k.succ).1) +
      ((target (X.map Prod.fst) t).map (keptCe w keep (branchHidden activation w X t T 80))).getD 0
  | _ => 0

/-- §7: the sum of the kept terms over all rows of `X`. -/
noncomputable def lossWith (passes : Passes) (keep : Bool → Bool) (X : List (Slot × Pos)) : ℝ :=
  ((List.range X.length).map fun t => mainTerm activation w passes keep X t +
    branchTerm activation w keep X t).sum

/-- §7, `loss`: all targets of the main stream and of the branches. -/
noncomputable def loss (passes : Passes) (X : List (Slot × Pos)) : ℝ :=
  lossWith activation w passes (fun _ => true) X

/-- §7, `losses`: `L_text`, the terms whose target is a text token. -/
noncomputable def textLoss (passes : Passes) (X : List (Slot × Pos)) : ℝ :=
  lossWith activation w passes id X

/-- §7, `losses`: `L_img`, all other terms: pixels and control tokens. -/
noncomputable def imageLoss (passes : Passes) (X : List (Slot × Pos)) : ℝ :=
  lossWith activation w passes (!·) X

/-- §7: the two parts add up to the loss. -/
theorem loss_eq (passes : Passes) (X : List (Slot × Pos)) :
    loss activation w passes X = textLoss activation w passes X +
      imageLoss activation w passes X := by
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

theorem mainTerm_zero (passes : Passes) (keep : Bool → Bool) (X : List (Slot × Pos)) :
    mainTerm activation 0 passes keep X =
      fun t => if ((target (X.map Prod.fst) t).map isText).any keep then Real.log 272 else 0 := by
  funext t
  unfold mainTerm keptCe
  rcases target (X.map Prod.fst) t with _ | tok
  · simp
  · simp only [Option.map_some, Option.getD_some, Option.any_some, ce_zero_shape]

theorem branchTerm_zero (keep : Bool → Bool) (X : List (Slot × Pos)) :
    branchTerm activation 0 keep X = fun t =>
      (if (isTile (X.map Prod.fst) t && keep false) then 80 * Real.log 272 else 0) +
        if (isTile (X.map Prod.fst) t && ((target (X.map Prod.fst) t).map isText).any keep) then
          Real.log 272 else 0 := by
  funext t
  unfold branchTerm isTile keptCe
  rw [List.map_map, List.getElem?_map]
  rcases X[t]? with _ | ⟨_ | T, p⟩
  · simp
  · simp only [Option.map_some, Function.comp_apply, V3.Slot.kind]
    split_ifs <;> simp_all
  · rcases target (X.map Prod.fst) t with _ | tok <;>
      simp [V3.Slot.kind, ce_zero_shape]

/-- §7 at the zero checkpoint: an SD19 example costs `ln 272` of text, the digit's prediction;
no branch row predicts a text token. -/
theorem textLoss_zero (passes : Passes) (img : Image) (c : Fin 10) (i : ℕ) :
    textLoss activation 0 passes (read (pair img c i)) = Real.log 272 := by
  obtain ⟨hl, h1, -, -, -, h0⟩ := targets_pair img c i
  simp only [rowsOf] at h1 h0
  simp only [textLoss, lossWith, hl, mainTerm_zero, branchTerm_zero, List.sum_map_add,
    sum_ite_countP, id, Bool.and_false, h1, h0]
  simp

/-- §7 at the zero checkpoint: 294 predictions of the main stream, five control tokens and the
pixels the 289 tiles start with; 289·80 of branch rows before the last pixel; and 289 of the
rows of the last pixels, 288 pixels and END_IMAGE. -/
theorem imageLoss_zero (passes : Passes) (img : Image) (c : Fin 10) (i : ℕ) :
    imageLoss activation 0 passes (read (pair img c i)) = 23703 * Real.log 272 := by
  obtain ⟨hl, -, h294, h289, h289', -⟩ := targets_pair img c i
  simp only [rowsOf] at h294 h289 h289'
  simp only [imageLoss, lossWith, hl, mainTerm_zero, branchTerm_zero, List.sum_map_add,
    sum_ite_countP, Bool.not_false, Bool.and_true, h294, h289, h289']
  push_cast
  ring

theorem loss_zero (passes : Passes) (img : Image) (c : Fin 10) (i : ℕ) :
    loss activation 0 passes (read (pair img c i)) = 23704 * Real.log 272 := by
  rw [loss_eq, textLoss_zero, imageLoss_zero]
  ring

end Transformer.CapriCenti.V4
