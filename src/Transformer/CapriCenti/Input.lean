module

public import Transformer.Capri.ND.Tiling
public import Transformer.CapriMilli.V1

/-!
# Capri-Centi on dense N-dimensional inputs

The Centi input specification takes one token per cell of a rectangular
tensor of positive rank and extents. It uses the Milli v1 block (Field Notes,
“Capri-Milli v1”, “Where does a token go?”) with Capri's cyclic axial LeRoPE.
In a 2-by-3 input the first three rows have coordinates (0,0), (0,1), (0,2).
The causal prefix and SSMax factor still use the zero-based raster row.
-/

@[expose] public section

namespace Transformer.CapriCenti

open Capri

variable {s : Shape} {axes : ℕ+}

/-- The component of a cell's coordinate used by rotary band j. -/
def bandPosition (d : AxialExtent axes) (i : Fin (gridVolume d : ℕ)) (j : Band s) : ℝ :=
  ((rasterPoint d i.val).get (axialBandAxis axes j) : ℝ)

/-- Under cyclic assignment, every input axis has a rotary band exactly when
the number of bands per head is at least the input rank. -/
theorem every_axis_has_band_iff (s : Shape) (axes : ℕ+) :
    (∀ a : Fin (axes : ℕ), ∃ j : Band s, axialBandAxis axes j = a) ↔
      (axes : ℕ) ≤ (s.bands : ℕ) := by
  constructor
  · intro cover
    by_contra! short
    obtain ⟨j, hj⟩ := cover ⟨s.bands, short⟩
    have coord := congrArg Fin.val hj
    change j.val % (axes : ℕ) = (s.bands : ℕ) at coord
    rw [Nat.mod_eq_of_lt (lt_trans j.isLt short)] at coord
    exact (Nat.ne_of_lt j.isLt) coord
  · intro enough a
    exact ⟨⟨a.val, lt_of_lt_of_le a.isLt enough⟩, Fin.ext (Nat.mod_eq_of_lt a.isLt)⟩

/-- Centi input specification. The phase at the raster row of a cell reads
that cell's own coordinate on the band's assigned axis. -/
theorem bandPosition_ordinal (d : AxialExtent axes) (p : ND.Index d) (j : Band s) :
    bandPosition d (ND.ordinal d p) j = ((p (axialBandAxis axes j)).val : ℝ) := by
  unfold bandPosition
  rw [ND.ordinal_symm_coordinate, Equiv.symm_apply_apply]
  norm_cast

/-- Capri-Centi, Field Notes "What happens between the first and last block?".
Visit each stored block in order on the current residual. -/
def singleStack {I : Type} (step : Layer s → (I → Row s ℝ) → I → Row s ℝ)
    (input : I → Row s ℝ) : I → Row s ℝ :=
  let first := step (firstLayer s) input
  if (s.layers : ℕ) = 1 then first
  else step (lastLayer s) ((middleLayers s).foldl (fun x l => step l x) first)

/-- The straight stack agrees with the one-traversal specialization of the
Milli reference, so its block and derivative results apply to Centi. -/
theorem singleStack_eq_milli {I : Type} (step : Layer s → (I → Row s ℝ) → I → Row s ℝ)
    (input : I → Row s ℝ) :
    singleStack step input = runStack realOps step id 1 input := by
  unfold singleStack runStack
  split
  · rfl
  · split
    · rfl
    · rename_i h
      simp [middleLayers, Nat.sub_eq_zero_of_le (Nat.le_of_not_gt h)]

/-- Tied token logits at a raster row, using the original checkpoint weights. -/
noncomputable def forward (w : Weights s) (input : ND.Input s axes)
    (t : Fin (gridVolume input.extent : ℕ)) : Token s → ℝ :=
  let h := singleStack (CapriMilli.V1.blockAt (bandPosition input.extent) w)
    (fun i => CapriMilli.V1.embeddingRow w (input.tokens i))
  fun q => dot realOps (h t) (CapriMilli.V1.embeddingRow w q)

/-- Coordinate-indexed entry point for the same logits on a dense token tensor. -/
noncomputable def forwardTensor (w : Weights s) (d : AxialExtent axes)
    (cells : ND.Tensor d (Token s)) (p : ND.Index d) : Token s → ℝ :=
  forward w (ND.Input.ofTensor d cells) (ND.ordinal d p)

/-- With axial YaRN, each band uses the training and inference extent of its axis. -/
noncomputable def forwardYarn (w : Weights s) (training : AxialExtent axes)
    (input : ND.Input s axes) (t : Fin (gridVolume input.extent : ℕ)) : Token s → ℝ :=
  forward (axialYarnWeights training input.extent (1 / 10) w) input t

/-- Capri axial YaRN, Appendix D.2. The direct and inference readouts coincide
when every input extent fits its training extent. -/
theorem forwardYarn_of_le (w : Weights s) (training : AxialExtent axes)
    (input : ND.Input s axes) (t : Fin (gridVolume input.extent : ℕ))
    (fits : ∀ a, (input.extent a : ℕ) ≤ (training a : ℕ)) :
    forwardYarn w training input t = forward w input t := by
  unfold forwardYarn
  rw [axialYarnWeights_of_le _ _ _ _ fits]

/-- Centi input specification, rank one. All bands rotate by the sequence
position. The logits equal the Milli v1 readout with one visit to each block. -/
theorem forward_one_axis (w : Weights s) (input : ND.Input s 1)
    (t : Fin (gridVolume input.extent : ℕ)) :
    forward w input t = CapriMilli.V1.forward 1 w input.tokens t := by
  have coord : bandPosition (s := s) input.extent = fun i _ => (i.val : ℝ) := by
    funext i j
    have hi : i.val < (input.extent 0 : ℕ) := by
      have h := i.isLt
      change i.val < ∏ a : Fin 1, (input.extent a : ℕ) at h
      rwa [Fin.prod_univ_one] at h
    have axis : axialBandAxis 1 j = 0 := Fin.eq_zero _
    change (((rasterPoint input.extent i.val)[(axialBandAxis 1 j).val] : ℤ) : ℝ) = _
    simp only [rasterPoint, Vector.getElem_ofFn]
    change ((i.val / (∏ b : Fin 1, if axialBandAxis 1 j < b then (input.extent b : ℕ) else 1) %
      (input.extent (axialBandAxis 1 j) : ℕ) : ℕ) : ℝ) = _
    rw [axis, Fin.prod_univ_one]
    simp [Nat.mod_eq_of_lt hi]
  unfold forward
  rw [coord, singleStack_eq_milli]
  rfl

/-- Centi input specification, causal mask. For a fixed extent, subsequent
cells cannot affect the logits at row t, across all stored layers. -/
theorem forward_agree (w : Weights s) (d : AxialExtent axes)
    (x y : Fin (gridVolume d : ℕ) → Token s) (t : Fin (gridVolume d : ℕ))
    (samePrefix : ∀ i ≤ t, x i = y i) :
    forward w (⟨d, x⟩ : ND.Input s axes) t =
      forward w (⟨d, y⟩ : ND.Input s axes) t := by
  let positions : Set (Fin (gridVolume d : ℕ)) := {i | i ≤ t}
  let step := CapriMilli.V1.blockAt (bandPosition d) w
  have blockAgree (l : Layer s) (a b : Fin (gridVolume d : ℕ) → Row s ℝ)
      (agree : Set.EqOn a b positions) : Set.EqOn (step l a) (step l b) positions := by
    intro j hj
    have visible : (fun u : Fin (j.val + 1) => a (u.castLE j.isLt)) =
        (fun u : Fin (j.val + 1) => b (u.castLE j.isLt)) := by
      funext u
      apply agree
      exact le_trans (Nat.le_of_lt_succ u.isLt) (show j.val ≤ t.val from hj)
    unfold step CapriMilli.V1.blockAt
    rw [agree hj, visible]
  have same := runStack_eqOn realOps step id positions blockAgree (fun _ _ h => h) 1
    (fun i => CapriMilli.V1.embeddingRow w (x i)) (fun i => CapriMilli.V1.embeddingRow w (y i))
    (fun i hi => congrArg (CapriMilli.V1.embeddingRow w) (samePrefix i hi))
  unfold forward
  simp only [singleStack_eq_milli]
  exact congrArg (fun row q => dot realOps row (CapriMilli.V1.embeddingRow w q)) (same (le_rfl : t ≤ t))

private def rect : AxialExtent 2 := ![2, 3]
private def tiny : Shape := ⟨2, 1, 2, 4, 6, some 4⟩

-- At row one the even band reads row zero and the odd band reads column one.
example : bandPosition (s := tiny) rect 1 0 = 0 ∧ bandPosition (s := tiny) rect 1 1 = 1 := by
  unfold bandPosition
  constructor <;> norm_cast

example (w : Weights tiny) (cells : ND.Tensor rect (Token tiny)) :
    forwardYarn w rect (ND.Input.ofTensor rect cells) 1 =
      forward w (ND.Input.ofTensor rect cells) 1 :=
  forwardYarn_of_le _ _ _ _ (fun _ => le_rfl)

example (w : Weights tiny) :
    forward w (⟨rect, fun _ => 0⟩ : ND.Input tiny 2) 1 =
      forward w (⟨rect, fun i => if i ≤ 1 then 0 else 1⟩ : ND.Input tiny 2) 1 := by
  apply forward_agree
  intro i hi
  simp [hi]

end Transformer.CapriCenti
