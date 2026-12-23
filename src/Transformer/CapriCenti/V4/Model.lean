module

public import Transformer.CapriCenti.V4.Block
public import Transformer.CapriCenti.V3.Model

/-!
# Capri-Centi v4: passes 2 and 3 and recognition

Source: the capri_centi notes, `model_v4.md` §4–§6 and §10 at revision `fca8582`. The passes are
those of v3 over v4's stack. A token enters as its row of `Ê`, a pixel as the row of its token,
at its position (`V2.pixelPoint`). In pass 2 the stream reads a token as its row and a tile as
its pass-1 row `enc(T)` at the position of its center (`streamHidden`). The branch of the tile at
row `t` reads the stream rows `0..t − 1`, not the tile's own row (`branchHidden_congr`), and then
all 81 pixels, pixel `k` at sequence row `t + k` (`branchHidden`). The two-pass model predicts
from the stream of pass 2. The three-pass model puts the clean row `rms(branch(t)[80])` in place
of each tile row and runs the stack again (`cleanInput`); the rows before the first tile are the
same in both (`mainHidden_three_eq_two`). As in §5, a branch runs the causal stack over the
stream rows again: the code's cache of those rows, one per block, is §3's lemma that this gives
the same rows. A main row reads only the rows up to it, in either model (`mainHidden_congr`), so
recognition reads the TEXT row of an example in recognition order (`recognize_eq`).
-/

@[expose] public section

namespace Transformer.CapriCenti.V4

open Capri
open CapriMilli.V1 (embeddingRow)
open Landscape.Neural (rmsNorm)
open V2 (Image Pos Tile pair pixelPoint)
open V3 (shape Slot Passes read mainPoint pixelInput imageRows readFrom_image imageRows_length
  readFrom_text)

variable (activation : ℝ → ℝ) (w : Weights shape)

/-- §4, `stream`: a token enters as its row of `Ê`, a tile as `enc(T)`. -/
noncomputable def rowInput : Slot → Row shape ℝ
  | .token tok => embeddingRow w tok
  | .tile T => enc activation w T

/-- §4, `stream`: the rows of the stream of pass 2. -/
noncomputable def streamInput (X : List (Slot × Pos)) (i : ℕ) : Row shape ℝ :=
  (X[i]?.map (rowInput activation w ∘ Prod.fst)).getD 0

/-- §5: the output row `OUT[t]` of the stream of pass 2. -/
noncomputable def streamHidden (X : List (Slot × Pos)) (t : ℕ) : Row shape ℝ :=
  hiddenAt activation w t (mainPoint X) (streamInput activation w X)

/-- §5, `branch(t)`: the output row of pixel `k ≤ 80` of the branch of the tile `T` at row `t`. It
sees the stream rows `0..t − 1` and the tile's pixels `0..k`. -/
noncomputable def branchHidden (X : List (Slot × Pos)) (t : ℕ) (T : Tile) (k : ℕ) : Row shape ℝ :=
  hiddenAt activation w (t + k)
    (fun i => if i < t then mainPoint X i else pixelPoint T (i - t))
    (fun i => if i < t then streamInput activation w X i else pixelInput w T (i - t))

/-- §6: the stream of pass 3, a tile row replaced by its clean row `rms(branch(t)[s² − 1])`. -/
noncomputable def cleanInput (X : List (Slot × Pos)) (i : ℕ) : Row shape ℝ :=
  match X[i]? with
  | some (.tile T, _) => rmsNorm rowEps (branchHidden activation w X i T 80)
  | _ => streamInput activation w X i

/-- §5–§6: the main stream, whose rows predict `target`: that of pass 2 in the two-pass model,
that of pass 3 in the three-pass one. -/
noncomputable def mainHidden : Passes → List (Slot × Pos) → ℕ → Row shape ℝ
  | .two, X, t => streamHidden activation w X t
  | .three, X, t => hiddenAt activation w t (mainPoint X) (cleanInput activation w X)

/-- §5: the branch of the tile at row `t` reads only the rows before it, not the tile's own row. -/
theorem branchHidden_congr {X X' : List (Slot × Pos)} {t : ℕ} (T : Tile) (k : ℕ)
    (h : ∀ i < t, X[i]? = X'[i]?) : branchHidden activation w X t T k =
      branchHidden activation w X' t T k :=
  hiddenAt_congr activation w
    (fun i _ => by split_ifs with hi; exacts [by simp only [mainPoint, h i hi], rfl])
    (fun i _ => by split_ifs with hi; exacts [by simp only [streamInput, h i hi], rfl])

example (rest : List (Slot × Pos)) (T T' : Tile) (p : Pos) :
    branchHidden activation w ((.tile T', p) :: rest) 0 T 80 =
      branchHidden activation w [] 0 T 80 :=
  branchHidden_congr activation w T 80 (fun _ hi => absurd hi (Nat.not_lt_zero _))

/-- §10: row `t` of the main stream reads only the rows `0..t` of the context, in either model. -/
theorem mainHidden_congr (passes : Passes) {X X' : List (Slot × Pos)} {t : ℕ}
    (h : ∀ i ≤ t, X[i]? = X'[i]?) : mainHidden activation w passes X t =
      mainHidden activation w passes X' t := by
  have hp (i : ℕ) (hi : i ≤ t) : mainPoint X i = mainPoint X' i := by simp only [mainPoint, h i hi]
  have hs (i : ℕ) (hi : i ≤ t) : streamInput activation w X i = streamInput activation w X' i := by
    simp only [streamInput, h i hi]
  cases passes with
  | two => exact hiddenAt_congr activation w hp hs
  | three =>
    refine hiddenAt_congr activation w hp (fun i hi => ?_)
    have hb (T : Tile) : branchHidden activation w X i T 80 = branchHidden activation w X' i T 80 :=
      branchHidden_congr activation w T 80 (fun j hj => h j (by omega))
    unfold cleanInput
    rw [h i hi]
    split <;> simp only [hb, hs i hi]

example (a b : Slot × Pos) : mainHidden activation w .three [a, b] 0 =
    mainHidden activation w .three [a] 0 :=
  mainHidden_congr activation w .three (fun i hi => by rw [Nat.le_zero.1 hi]; rfl)

/-- §6: the rows up to the first tile are tokens, and there the two models have the same output. -/
theorem mainHidden_three_eq_two {X : List (Slot × Pos)} {t : ℕ}
    (h : ∀ i ≤ t, ∀ T p, X[i]? ≠ some (.tile T, p)) :
    mainHidden activation w .three X t = mainHidden activation w .two X t := by
  refine hiddenAt_congr activation w (fun _ _ => rfl) (fun i hi => ?_)
  unfold cleanInput
  split
  · next T p e => exact absurd e (h i hi T p)
  · rfl

example (tok : Token shape) (rest : List (Slot × Pos)) :
    mainHidden activation w .three ((.token tok, (0, 0)) :: rest) 0 =
      mainHidden activation w .two ((.token tok, (0, 0)) :: rest) 0 :=
  mainHidden_three_eq_two activation w (fun i hi T p => by rw [Nat.le_zero.1 hi]; simp)

/-- §10, `recognize`: the distribution of the token after the TEXT row that follows an image;
the probability of digit `c` is its entry at `D_c`. -/
noncomputable def recognize (passes : Passes) (img : Image) (tok : Token shape) : ℝ :=
  let X := read [.image img, .text []]
  let z := tiedLogit w (mainHidden activation w passes X (X.length - 2))
  Real.exp (z tok) / ∑ u, Real.exp (z u)

/-- §10: the TEXT row sees only the rows before it, so recognition reads the same row as the
recognition-order example of any digit, in either model. -/
theorem recognize_eq (passes : Passes) (img : Image) (c : Fin 10) (tok : Token shape) :
    recognize activation w passes img tok =
      Real.exp (tiedLogit w (mainHidden activation w passes (read (pair img c 0)) 292) tok) /
        ∑ u, Real.exp (tiedLogit w (mainHidden activation w passes
          (read (pair img c 0)) 292) u) := by
  have agree (i : ℕ) (hi : i ≤ 292) :
      (read [.image img, .text []])[i]? = (read (pair img c 0))[i]? := by
    simp only [V3.read, V2.pair, Nat.zero_mod, ite_true, readFrom_image]
    rcases Nat.lt_or_ge i 292 with h | h
    · rw [List.getElem?_append_left (by rw [imageRows_length]; exact h),
        List.getElem?_append_left (by rw [imageRows_length]; exact h)]
    · rw [List.getElem?_append_right (by rw [imageRows_length]; exact h),
        List.getElem?_append_right (by rw [imageRows_length]; exact h), imageRows_length,
        show i - 292 = 0 by omega, readFrom_text, readFrom_text]
  have hlen : (read [.image img, .text []]).length - 2 = 292 := by
    simp only [V3.read, V3.readFrom, List.length_append, List.length_ofFn, List.length_mapIdx,
      List.length_cons, List.length_nil, List.map_nil]
  simp only [recognize, hlen, mainHidden_congr activation w passes agree]

end Transformer.CapriCenti.V4
