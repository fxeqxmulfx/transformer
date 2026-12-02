module

public import Transformer.Rotate90.CapriMicro.Grid.Margins3
public import Transformer.Rotate90.CapriMicro.Grid.NetInstances

/-!
# The margin of the trained capri-micro weights

Source: the margin statement `fourBlock_division97_positiveMargin` in
`Transformer.Rotate90.CapriMicro.BlockMargins` (`review/flat_spectrum.md`, stage 2).

The 25 kernel checks `check_0`, …, `check_96` cover the numerators `0, …, 96` in runs of
four. `numeratorsK_covered` turns each into the margin `2 ^ 127 / 2 ^ 128 = 1 / 2` on its
numerators, and `Covered.append` joins the runs.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.Grid

open Transformer.Rotate90.CapriNano
open Landscape.Neural

noncomputable section

theorem ulp_margin : ((2 ^ 127 : ℕ) : ℝ) * ulp 128 = 1 / 2 := by
  unfold ulp
  norm_num

/-- **The trained W16/D4/FFN16 weights divide modulo 97 with margin `1 / 2`**: on every
numerator and nonzero denominator, the logit of the quotient exceeds every other logit by
at least `1 / 2`. -/
theorem trained_covered : Covered trained.weights (1 / 2) 0 97 := by
  have c {lo n : ℕ} (h : numeratorsK 128 (2 ^ 127) trained lo n = true) :
      Covered trained.weights (1 / 2) lo n := ulp_margin ▸ numeratorsK_covered (by norm_num) h
  exact c check_0 |>.append (c check_4) |>.append (c check_8) |>.append (c check_12)
    |>.append (c check_16) |>.append (c check_20) |>.append (c check_24) |>.append (c check_28)
    |>.append (c check_32) |>.append (c check_36) |>.append (c check_40) |>.append (c check_44)
    |>.append (c check_48) |>.append (c check_52) |>.append (c check_56) |>.append (c check_60)
    |>.append (c check_64) |>.append (c check_68) |>.append (c check_72) |>.append (c check_76)
    |>.append (c check_80) |>.append (c check_84) |>.append (c check_88) |>.append (c check_92)
    |>.append (c check_96)

/-- Two runs of numerators joined; this applies `numeratorsK_covered` and `Covered.append`. -/
example : Covered trained.weights (((2 ^ 127 : ℕ) : ℝ) * ulp 128) 0 (4 + 4) :=
  (numeratorsK_covered (by norm_num) check_0).append (numeratorsK_covered (by norm_num) check_4)

example (a b q : Token) : ∃ T : List (List ℕ), CapriNorm.logits trained.weights a b q =
    dense (matv 128 T : CapriMini.Paired.Channel 8 → Fin 97 → ℝ) (CapriNorm.hidden trained.weights a b) q := by
  obtain ⟨net, hn, -⟩ := netK_spec (by norm_num) check_4
  obtain ⟨T, -, -, hT⟩ := hn.table
  exact ⟨T, logits_eq_dense hn hT a b q⟩

/-- The equation `6 / 3` from the check of numerators 4 to 7; this applies `numerators_rec`,
`denomsK_spec` and `equationK_margin`. -/
example : ((2 ^ 127 : ℕ) : ℝ) * ulp 128 ≤
    CapriNorm.logits trained.weights 6 3 (division97Label 6 3) - CapriNorm.logits trained.weights 6 3 0 := by
  obtain ⟨net, hn, h⟩ := netK_spec (by norm_num) check_4
  obtain ⟨d, hg, h⟩ := gainK_spec h
  have h6 := numerators_rec 4 h 2 (by norm_num)
  refine equationK_margin hn hg (a := 6) (b := 3) (by decide)
    (denomsK_spec 96 h6 3 (by norm_num) (by norm_num)) 0 ?_
  rw [division97Label_eq (t := 2) (by decide) (by decide)]
  decide

end

end Transformer.Rotate90.CapriMicro.Grid
