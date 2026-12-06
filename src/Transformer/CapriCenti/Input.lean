module

public import Transformer.Capri.ND.Tiling
public import Transformer.CapriMilli.V1
public import Transformer.CapriCenti.Ring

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

/-- Tied token logits at a raster row, using the original checkpoint weights. -/
noncomputable def forward (stack : StackConfig) (w : Weights s) (input : ND.Input s axes)
    (t : Fin (gridVolume input.extent : ℕ)) : Token s → ℝ :=
  let h := ringStack stack.turns (CapriMilli.V1.blockAtWithGain (stack.gamma s) (baseFrequency s) rowEps rowEps (bandPosition input.extent) w)
    (fun i => CapriMilli.V1.embeddingRow w (input.tokens i))
  fun q => dot realOps (h t) (CapriMilli.V1.embeddingRow w q)

/-- Coordinate-indexed entry point for the same logits on a dense token tensor. -/
noncomputable def forwardTensor (stack : StackConfig) (w : Weights s) (d : AxialExtent axes)
    (cells : ND.Tensor d (Token s)) (p : ND.Index d) : Token s → ℝ :=
  forward stack w (ND.Input.ofTensor d cells) (ND.ordinal d p)

/-- With axial YaRN, each band uses the training and inference extent of its axis. -/
noncomputable def forwardYarn (stack : StackConfig) (w : Weights s) (training : AxialExtent axes)
    (input : ND.Input s axes) (t : Fin (gridVolume input.extent : ℕ)) : Token s → ℝ :=
  forward stack (axialYarnWeights training input.extent (1 / 10) w) input t

/-- Capri axial YaRN, Appendix D.2. The direct and inference readouts coincide
when every input extent fits its training extent. -/
theorem forwardYarn_of_le (stack : StackConfig) (w : Weights s) (training : AxialExtent axes)
    (input : ND.Input s axes) (t : Fin (gridVolume input.extent : ℕ))
    (fits : ∀ a, (input.extent a : ℕ) ≤ (training a : ℕ)) :
    forwardYarn stack w training input t = forward stack w input t := by
  unfold forwardYarn
  rw [axialYarnWeights_of_le _ _ _ _ fits]

/-- Centi input specification, rank one. All bands rotate by the sequence
position. One turn with the uniform Centi epsilon agrees with the one-axis reference at that epsilon. -/
theorem forward_one_axis (w : Weights s) (input : ND.Input s 1)
    (t : Fin (gridVolume input.extent : ℕ)) :
    forward 1 w input t = CapriMilli.V1.forwardAtWith rowEps rowEps (fun i _ => i.val) 1 w input.tokens t := by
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
  rw [coord, gamma_one, show (1 : StackConfig).turns = 1 from rfl, ringStack_one_eq_milli]
  rfl

/-- Centi input specification, causal mask. For a fixed extent, subsequent
cells cannot affect the logits at row t, on every turn of the middle-block ring. -/
theorem forward_agree (stack : StackConfig) (w : Weights s) (d : AxialExtent axes)
    (x y : Fin (gridVolume d : ℕ) → Token s) (t : Fin (gridVolume d : ℕ))
    (samePrefix : ∀ i ≤ t, x i = y i) :
    forward stack w (⟨d, x⟩ : ND.Input s axes) t =
      forward stack w (⟨d, y⟩ : ND.Input s axes) t := by
  let positions : Set (Fin (gridVolume d : ℕ)) := {i | i ≤ t}
  let step := CapriMilli.V1.blockAtWithGain (stack.gamma s) (baseFrequency s) rowEps rowEps (bandPosition d) w
  have blockAgree (l : Layer s) (a b : Fin (gridVolume d : ℕ) → Row s ℝ)
      (agree : Set.EqOn a b positions) : Set.EqOn (step l a) (step l b) positions := by
    intro j hj
    have visible : (fun u : Fin (j.val + 1) => a (u.castLE j.isLt)) =
        (fun u : Fin (j.val + 1) => b (u.castLE j.isLt)) := by
      funext u
      apply agree
      exact le_trans (Nat.le_of_lt_succ u.isLt) (show j.val ≤ t.val from hj)
    unfold step CapriMilli.V1.blockAtWithGain
    rw [agree hj, visible]
  have same := ringStack_eqOn stack.turns step positions blockAgree
    (fun i => CapriMilli.V1.embeddingRow w (x i)) (fun i => CapriMilli.V1.embeddingRow w (y i))
    (fun i hi => congrArg (CapriMilli.V1.embeddingRow w) (samePrefix i hi))
  exact congrArg (fun row q => dot realOps row (CapriMilli.V1.embeddingRow w q)) (same (le_rfl : t ≤ t))

private def rect : AxialExtent 2 := ![2, 3]
private def tiny : Shape := ⟨2, 1, 2, 4, 6, some 4⟩

-- At row one the even band reads row zero and the odd band reads column one.
example : bandPosition (s := tiny) rect 1 0 = 0 ∧ bandPosition (s := tiny) rect 1 1 = 1 := by
  unfold bandPosition
  constructor <;> norm_cast

example (w : Weights tiny) (cells : ND.Tensor rect (Token tiny)) :
    forwardYarn 1 w rect (ND.Input.ofTensor rect cells) 1 =
      forward 1 w (ND.Input.ofTensor rect cells) 1 :=
  forwardYarn_of_le _ _ _ _ _ (fun _ => le_rfl)

example (w : Weights tiny) :
    forward 2 w (⟨rect, fun _ => 0⟩ : ND.Input tiny 2) 1 =
      forward 2 w (⟨rect, fun i => if i ≤ 1 then 0 else 1⟩ : ND.Input tiny 2) 1 := by
  apply forward_agree
  intro i hi
  simp [hi]

end Transformer.CapriCenti
