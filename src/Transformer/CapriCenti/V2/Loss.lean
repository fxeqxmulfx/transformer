module

public import Transformer.CapriCenti.V2.Model

/-!
# Capri-Centi v2: the losses

Source: the capri_centi notes, `model_v2.md` §6 and §7. Every row with something to predict adds
a cross-entropy over the whole vocabulary: main-stream row `t` its `target`, and row `k < 80` of
the fork of a tile its pixel `k + 1`, padding and pixels shared with earlier tiles included.
`losses` splits the terms by their target: a text token goes to `L_text`, all others to `L_img`.
Every pixel of every tile is a target once: pixel 0 of the row before the tile, pixel `k ≥ 1` of
fork row `k − 1`. At the zero checkpoint every prediction costs `ln 271`: an SD19 example in
either order costs `ln 271` of text and `(4 + 289·81) ln 271` of image.
-/

@[expose] public section

namespace Transformer.CapriCenti.V2

open Capri
open CapriMilli.V1 (embeddingRow)
open Landscape.Neural (crossEntropy rmsNorm)

variable (stack : StackConfig) (w : Weights shape)

/-- §6–§7: the main-stream term of row `t`, kept when `keep` holds of whether its target is a
text token. -/
noncomputable def mainTerm (keep : Bool → Bool) (X : List (Slot × Pos)) (t : ℕ) : ℝ :=
  match target (X.map Prod.fst) t with
  | some tok => if keep (isText tok) then ce w (mainHidden stack w X t) tok else 0
  | none => 0

/-- §6: the fork terms of row `t`: if it holds the tile `T`, fork row `k < 80` predicts pixel `k + 1`. -/
noncomputable def forkTerm (X : List (Slot × Pos)) (t : ℕ) : ℝ :=
  match X[t]? with
  | some (.tile T, _) => ∑ k : Fin 80, ce w (forkHidden stack w X t T k) (pixelToken (T k.succ).1)
  | _ => 0

noncomputable def mainLoss (keep : Bool → Bool) (X : List (Slot × Pos)) : ℝ :=
  ((List.range X.length).map (mainTerm stack w keep X)).sum

noncomputable def forkLoss (X : List (Slot × Pos)) : ℝ :=
  ((List.range X.length).map (forkTerm stack w X)).sum

/-- §6, `loss`: all targets of the main stream and of the forks. -/
noncomputable def loss (X : List (Slot × Pos)) : ℝ := mainLoss stack w (fun _ => true) X + forkLoss stack w X

/-- §7, `losses`: `L_text`, the terms whose target is a text token. -/
noncomputable def textLoss (X : List (Slot × Pos)) : ℝ := mainLoss stack w id X

/-- §7, `losses`: `L_img`, all other terms: pixels and control tokens. -/
noncomputable def imageLoss (X : List (Slot × Pos)) : ℝ := mainLoss stack w (!·) X + forkLoss stack w X

/-- §7: the two parts add up to the loss of §6; a fork target is a pixel, never a text token. -/
theorem loss_eq (X : List (Slot × Pos)) : loss stack w X = textLoss stack w X + imageLoss stack w X := by
  have h : mainLoss stack w (fun _ => true) X = mainLoss stack w id X + mainLoss stack w (!·) X := by
    unfold mainLoss
    rw [← List.sum_map_add]
    congr 1
    refine List.map_congr_left fun t _ => ?_
    unfold mainTerm
    rcases target (X.map Prod.fst) t with _ | tok
    · simp
    · cases h : isText tok <;> simp [h]
  rw [loss, textLoss, imageLoss, h]
  ring

theorem tiedLogit_zero (h : Row shape ℝ) (q : Token shape) : tiedLogit 0 h q = 0 := by
  simp [tiedLogit, dot, realOps, embeddingRow, embedRow, rmsNorm]

/-- At the zero checkpoint every prediction is uniform over the 271 tokens. -/
theorem ce_zero (o : Row shape ℝ) (tok : Token shape) : ce 0 o tok = Real.log 271 := by
  rw [ce, show tiedLogit 0 o = fun _ => 0 from funext (tiedLogit_zero o)]
  simp only [crossEntropy, Real.exp_zero, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    nsmul_eq_mul, mul_one, sub_zero]
  norm_num [shape]

theorem mainTerm_zero (keep : Bool → Bool) (X : List (Slot × Pos)) :
    mainTerm stack 0 keep X =
      fun t => if ((target (X.map Prod.fst) t).map isText).any keep then Real.log 271 else 0 := by
  funext t
  unfold mainTerm
  rcases target (X.map Prod.fst) t with _ | tok
  · simp
  · simp only [Option.map_some, Option.any_some, ce_zero]

theorem forkTerm_zero (X : List (Slot × Pos)) :
    forkTerm stack 0 X =
      fun t => if (X.map (Slot.kind ∘ Prod.fst))[t]? == some .tile then 80 * Real.log 271 else 0 := by
  funext t
  unfold forkTerm
  rw [List.getElem?_map]
  rcases X[t]? with _ | ⟨_ | T, p⟩
  · rfl
  · simp [Slot.kind]
    split_ifs <;> simp
  · simp [Slot.kind, ce_zero]

theorem sum_ite_countP (l : List ℕ) (p : ℕ → Bool) (c : ℝ) :
    (l.map fun t => if p t then c else 0).sum = l.countP p * c := by
  induction l with
  | nil => simp
  | cons a l ih =>
    rw [List.map_cons, List.sum_cons, ih, List.countP_cons]
    cases p a
    · simp
    · simp only [ite_true, Nat.cast_add, Nat.cast_one]
      ring

/-- §7 at the zero checkpoint: an SD19 example costs `ln 271` of text, the digit's prediction. -/
theorem textLoss_zero (img : Image) (c : Fin 10) (i : ℕ) :
    textLoss stack 0 (read (pair img c i)) = Real.log 271 := by
  obtain ⟨hl, h1, -, -⟩ := targets_pair img c i
  simp only [textLoss, mainLoss, hl, mainTerm_zero, sum_ite_countP, h1, Nat.cast_one, one_mul]

/-- §7 at the zero checkpoint: 293 predictions of the main stream, four control tokens and the
first pixels of the 289 tiles, and 23,120 fork predictions. -/
theorem imageLoss_zero (img : Image) (c : Fin 10) (i : ℕ) :
    imageLoss stack 0 (read (pair img c i)) = 23413 * Real.log 271 := by
  obtain ⟨hl, -, h293, h289⟩ := targets_pair img c i
  simp only [imageLoss, mainLoss, forkLoss, hl, mainTerm_zero, forkTerm_zero, sum_ite_countP, h293, h289]
  push_cast
  ring

theorem loss_zero (img : Image) (c : Fin 10) (i : ℕ) :
    loss stack 0 (read (pair img c i)) = 23414 * Real.log 271 := by
  rw [loss_eq, textLoss_zero, imageLoss_zero]
  ring

end Transformer.CapriCenti.V2
