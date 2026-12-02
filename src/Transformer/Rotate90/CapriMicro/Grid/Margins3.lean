module

public import Transformer.Rotate90.CapriMicro.Grid.Margins2

/-!
# Kernel checks of numerators 72 to 96

Source: the margin statement `fourBlock_division97_positiveMargin` in
`Transformer.Rotate90.CapriMicro.BlockMargins`.

Each theorem runs `numeratorsK` on four numerators of the trained weights at precision
`p = 128` with `μ = 2 ^ 127`, which is the margin `1 / 2`. One check takes about 18 s and
6 GB; the four files of checks import one another so that they build one at a time.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.Grid

/-- Numerators 72 to 75. -/
theorem check_72 : numeratorsK 128 (2 ^ 127) trained 72 4 = true := by
  decide +kernel

/-- Numerators 76 to 79. -/
theorem check_76 : numeratorsK 128 (2 ^ 127) trained 76 4 = true := by
  decide +kernel

/-- Numerators 80 to 83. -/
theorem check_80 : numeratorsK 128 (2 ^ 127) trained 80 4 = true := by
  decide +kernel

/-- Numerators 84 to 87. -/
theorem check_84 : numeratorsK 128 (2 ^ 127) trained 84 4 = true := by
  decide +kernel

/-- Numerators 88 to 91. -/
theorem check_88 : numeratorsK 128 (2 ^ 127) trained 88 4 = true := by
  decide +kernel

/-- Numerators 92 to 95. -/
theorem check_92 : numeratorsK 128 (2 ^ 127) trained 92 4 = true := by
  decide +kernel

/-- Numerator 96. -/
theorem check_96 : numeratorsK 128 (2 ^ 127) trained 96 1 = true := by
  decide +kernel

end Transformer.Rotate90.CapriMicro.Grid
