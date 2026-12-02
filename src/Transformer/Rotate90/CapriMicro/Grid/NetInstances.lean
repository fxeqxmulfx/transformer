module

public import Transformer.Rotate90.CapriMicro.Grid.Instances

/-!
# Closed instances of the net construction

Source: the net construction of `Transformer.Rotate90.CapriMicro.Grid.Net`, used for the
margin statement `fourBlock_division97_positiveMargin`.

The lemmas that lift, pack and bound 12-bit data, applied to the matrix of ones `ones12` and
to the trained weights `trained` at 12 fractional bits. The checks run in the kernel.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.Grid

open Transformer.Rotate90.CapriNano

noncomputable section

/-- The first trained row has mean square below one, so it is a normalized row of the
weights; this applies `meanSquare_lt_one` and `Data.rows_weights`. -/
example : CapriNorm.rows trained.weights 0 = trained.rowValue 0 :=
  trained.rows_weights (meanSquare_lt_one (by decide +kernel) (by decide +kernel))

example : dec 20 30 (5 <<< (20 - 12)) = dec 12 22 5 := dec_lift (by norm_num) 5

example := liftRowsK_spec (p := 13) [oneRow12] (k := fun _ => true) (by decide +kernel)

example : (matv 12 ones12 : CapriMini.Paired.Channel 8 → CapriMini.Paired.Channel 8 → ℝ) =
    matv 12 ones12 :=
  matv_lift le_rfl fun _ _ _ _ => Nat.shiftLeft_zero.symm

example : sumSq 22 (row [constRow12 0] 0) < 268435456 :=
  squaresK_spec (A := [constRow12 0]) (by decide +kernel) 0 (by decide)

example := lifted_near (p := 12) (F := 16) (κ := CapriMini.Paired.Channel 8)
  (ι := CapriMini.Projected.Inner 16) (k := fun _ _ => true) le_rfl (A := ones12)
  (List.length_replicate ..) (by decide +kernel)

example := stagesK_spec (p := 12) le_rfl [⟨ones12, 16, ones12, 16⟩] (k := fun _ => true)
  (by decide +kernel)

example : ∃ ss, List.Forall₂ (fun s l => StageNear 12 s l.up l.down) ss
    (CapriNorm.layers trained.weights) := by
  obtain ⟨ss, hss, -⟩ := stagesK_spec (p := 12) le_rfl trained.layers (k := fun _ => true)
    (by decide +kernel)
  exact ⟨ss, stages_layers rfl hss⟩

example : ∃ net, NetNear 12 net trained ∧ true = true :=
  netK_spec le_rfl (k := fun _ => true) (by decide +kernel)

example : division97Label 6 3 = 2 := division97Label_eq (by decide) (by decide)

end

end Transformer.Rotate90.CapriMicro.Grid
