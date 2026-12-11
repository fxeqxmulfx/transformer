module

public import Transformer.CapriCenti.V3.Block

/-!
# Capri-Centi v3: passes 2 and 3 and recognition

Source: the capri_centi notes, `model_v3.md` §4–§6 and §10 at revision `20f247b`. A token enters
as its row of `Ê`, a pixel as the row of its token, at its position (`V2.pixelPoint`). In pass 2
the stream reads a token as its row and a tile as its pass-1 row `enc(T)` at the position of its
center (`streamHidden`); the branch of the tile at row `t` reads the stream rows
`0..t − 1`, not the tile's own row (`branchHidden_congr`), and then all 81 pixels, pixel `k` at
sequence row `t + k` (`branchHidden`). The two-pass model predicts from the stream of pass 2. The
three-pass model puts the clean row `rms(branch(t)[80])` in place of each tile row and runs the
stack again (`cleanInput`); the rows before the first tile are the same in both
(`mainHidden_three_eq_two`). As in §5, a branch runs the causal stack over the stream rows again:
the code's cache of those rows is §3's lemma that this gives the same rows. A main row reads only
the rows up to it, in either model (`mainHidden_congr`), so recognition reads the TEXT row of an
example in recognition order (`recognize_eq`).
-/

@[expose] public section

namespace Transformer.CapriCenti.V3

open Capri
open CapriMilli.V1 (embeddingRow)
open Landscape.Neural (rmsNorm)
open V2 (Image Pos Tile tileOf pair point pixelPoint)

variable (stack : StackConfig) (w : Weights shape)

/-- §4, `stream`: a token enters as its row of `Ê`, a tile as `enc(T)`. -/
noncomputable def rowInput : Slot → Row shape ℝ
  | .token tok => embeddingRow w tok
  | .tile T => enc stack w T

/-- §4, `stream`: the positions and rows of the stream of pass 2. -/
def mainPoint (X : List (Slot × Pos)) (i : ℕ) : AxialPoint 2 :=
  point ((X[i]?.map Prod.snd).getD (0, 0))

noncomputable def streamInput (X : List (Slot × Pos)) (i : ℕ) : Row shape ℝ :=
  (X[i]?.map (rowInput stack w ∘ Prod.fst)).getD 0

/-- §5: the output row `OUT[t]` of the stream of pass 2. -/
noncomputable def streamHidden (X : List (Slot × Pos)) (t : ℕ) : Row shape ℝ :=
  hiddenAt stack w t (mainPoint X) (streamInput stack w X)

/-- §5, `branch(t)`: the output row of pixel `k ≤ 80` of the branch of the tile `T` at row `t`. It
sees the stream rows `0..t − 1` and the tile's pixels `0..k`. -/
noncomputable def branchHidden (X : List (Slot × Pos)) (t : ℕ) (T : Tile) (k : ℕ) : Row shape ℝ :=
  hiddenAt stack w (t + k)
    (fun i => if i < t then mainPoint X i else pixelPoint T (i - t))
    (fun i => if i < t then streamInput stack w X i else pixelInput w T (i - t))

/-- §6: the stream of pass 3, a tile row replaced by its clean row `rms(branch(t)[s² − 1])`. -/
noncomputable def cleanInput (X : List (Slot × Pos)) (i : ℕ) : Row shape ℝ :=
  match X[i]? with
  | some (.tile T, _) => rmsNorm rowEps (branchHidden stack w X i T 80)
  | _ => streamInput stack w X i

/-- §6, `passes`: the two-pass or the three-pass model. -/
inductive Passes where
  | two
  | three

/-- §5–§6: the main stream, whose rows predict `target`: that of pass 2 in the two-pass model,
that of pass 3 in the three-pass one. -/
noncomputable def mainHidden : Passes → List (Slot × Pos) → ℕ → Row shape ℝ
  | .two, X, t => streamHidden stack w X t
  | .three, X, t => hiddenAt stack w t (mainPoint X) (cleanInput stack w X)

/-- §5: the branch of the tile at row `t` reads only the rows before it, not the tile's own row. -/
theorem branchHidden_congr {X X' : List (Slot × Pos)} {t : ℕ} (T : Tile) (k : ℕ)
    (h : ∀ i < t, X[i]? = X'[i]?) : branchHidden stack w X t T k = branchHidden stack w X' t T k :=
  hiddenAt_congr stack w
    (fun i _ => by split_ifs with hi; exacts [by simp only [mainPoint, h i hi], rfl])
    (fun i _ => by split_ifs with hi; exacts [by simp only [streamInput, h i hi], rfl])

example (rest : List (Slot × Pos)) (T T' : Tile) (p : Pos) :
    branchHidden stack w ((.tile T', p) :: rest) 0 T 80 = branchHidden stack w [] 0 T 80 :=
  branchHidden_congr stack w T 80 (fun _ hi => absurd hi (Nat.not_lt_zero _))

/-- §10: row `t` of the main stream reads only the rows `0..t` of the context, in either model. -/
theorem mainHidden_congr (passes : Passes) {X X' : List (Slot × Pos)} {t : ℕ}
    (h : ∀ i ≤ t, X[i]? = X'[i]?) : mainHidden stack w passes X t = mainHidden stack w passes X' t := by
  have hp (i : ℕ) (hi : i ≤ t) : mainPoint X i = mainPoint X' i := by simp only [mainPoint, h i hi]
  have hs (i : ℕ) (hi : i ≤ t) : streamInput stack w X i = streamInput stack w X' i := by
    simp only [streamInput, h i hi]
  cases passes with
  | two => exact hiddenAt_congr stack w hp hs
  | three =>
    refine hiddenAt_congr stack w hp (fun i hi => ?_)
    have hb (T : Tile) : branchHidden stack w X i T 80 = branchHidden stack w X' i T 80 :=
      branchHidden_congr stack w T 80 (fun j hj => h j (by omega))
    unfold cleanInput
    rw [h i hi]
    split <;> simp only [hb, hs i hi]

example (a b : Slot × Pos) : mainHidden stack w .three [a, b] 0 = mainHidden stack w .three [a] 0 :=
  mainHidden_congr stack w .three (fun i hi => by rw [Nat.le_zero.1 hi]; rfl)

/-- §6: the rows up to the first tile are tokens, and there the two models have the same output. -/
theorem mainHidden_three_eq_two {X : List (Slot × Pos)} {t : ℕ}
    (h : ∀ i ≤ t, ∀ T p, X[i]? ≠ some (.tile T, p)) :
    mainHidden stack w .three X t = mainHidden stack w .two X t := by
  refine hiddenAt_congr stack w (fun _ _ => rfl) (fun i hi => ?_)
  unfold cleanInput
  split
  · next T p e => exact absurd e (h i hi T p)
  · rfl

example (tok : Token shape) (rest : List (Slot × Pos)) :
    mainHidden stack w .three ((.token tok, (0, 0)) :: rest) 0 =
      mainHidden stack w .two ((.token tok, (0, 0)) :: rest) 0 :=
  mainHidden_three_eq_two stack w (fun i hi T p => by rw [Nat.le_zero.1 hi]; simp)

/-- §10, `recognize`: the distribution of the token after the TEXT row that follows an image;
the probability of digit `c` is its entry at `D_c`. -/
noncomputable def recognize (passes : Passes) (img : Image) (tok : Token shape) : ℝ :=
  let X := read [.image img, .text []]
  let z := tiedLogit w (mainHidden stack w passes X (X.length - 2))
  Real.exp (z tok) / ∑ u, Real.exp (z u)

/-- §1: the rows of an image read from the cursor `c`: IMAGE, the size token, the tiles and
END_IMAGE. -/
def imageRows (c : Pos) (img : Image) : List (Slot × Pos) :=
  [(.token image, c), (.token mediumImage, c + (1, 1))] ++
    List.ofFn (fun j => (.tile (tileOf img (c + (2, 2)) j), (tileOf img (c + (2, 2)) j 40).2)) ++
    [(.token endImage, c + (2, 2) + (137, 137))]

theorem readFrom_image (c : Pos) (img : Image) (rest : List V2.Segment) :
    readFrom c (.image img :: rest) = imageRows c img ++ readFrom (c + (2, 2) + (137, 137) + (1, 1)) rest := by
  rw [readFrom]
  rfl

theorem imageRows_length (c : Pos) (img : Image) : (imageRows c img).length = 292 := by
  simp only [imageRows, List.length_append, List.length_cons, List.length_nil, List.length_ofFn]

theorem readFrom_text (c : Pos) (cs : List (Fin 10)) (rest : List V2.Segment) :
    (readFrom c (.text cs :: rest))[0]? = some (.token text, c) := by
  simp only [readFrom, List.mapIdx_cons, List.cons_append, List.getElem?_cons_zero,
    Prod.mk_zero_zero, add_zero]

/-- §10: the TEXT row sees only the rows before it, so recognition reads the same row as the
recognition-order example of any digit, in either model. -/
theorem recognize_eq (passes : Passes) (img : Image) (c : Fin 10) (tok : Token shape) :
    recognize stack w passes img tok =
      Real.exp (tiedLogit w (mainHidden stack w passes (read (pair img c 0)) 292) tok) /
        ∑ u, Real.exp (tiedLogit w (mainHidden stack w passes (read (pair img c 0)) 292) u) := by
  have agree (i : ℕ) (hi : i ≤ 292) :
      (read [.image img, .text []])[i]? = (read (pair img c 0))[i]? := by
    simp only [read, pair, Nat.zero_mod, ite_true, readFrom_image]
    rcases Nat.lt_or_ge i 292 with h | h
    · rw [List.getElem?_append_left (by rw [imageRows_length]; exact h),
        List.getElem?_append_left (by rw [imageRows_length]; exact h)]
    · rw [List.getElem?_append_right (by rw [imageRows_length]; exact h),
        List.getElem?_append_right (by rw [imageRows_length]; exact h), imageRows_length,
        show i - 292 = 0 by omega, readFrom_text, readFrom_text]
  have hlen : (read [.image img, .text []]).length - 2 = 292 := by
    simp only [read, readFrom, List.length_append, List.length_ofFn, List.length_mapIdx,
      List.length_cons, List.length_nil, List.map_nil]
  simp only [recognize, hlen, mainHidden_congr stack w passes agree]

end Transformer.CapriCenti.V3
