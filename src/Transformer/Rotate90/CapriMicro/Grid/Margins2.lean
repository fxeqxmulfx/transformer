module

public import Transformer.Rotate90.CapriMicro.Grid.Margins1

/-!
# Kernel checks of numerators 48 to 71

Source: the margin statement `fourBlock_division97_positiveMargin` in
`Transformer.Rotate90.CapriMicro.BlockMargins`.

Each theorem runs `numeratorsK` on four numerators of the trained weights at precision
`p = 128` with `μ = 2 ^ 127`, which is the margin `1 / 2`. One check takes about 18 s and
6 GB; the four files of checks import one another so that they build one at a time.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.Grid

/-- Numerators 48 to 51. -/
theorem check_48 : numeratorsK 128 (2 ^ 127) trained 48 4 = true := by
  decide +kernel

/-- Numerators 52 to 55. -/
theorem check_52 : numeratorsK 128 (2 ^ 127) trained 52 4 = true := by
  decide +kernel

/-- Numerators 56 to 59. -/
theorem check_56 : numeratorsK 128 (2 ^ 127) trained 56 4 = true := by
  decide +kernel

/-- Numerators 60 to 63. -/
theorem check_60 : numeratorsK 128 (2 ^ 127) trained 60 4 = true := by
  decide +kernel

/-- Numerators 64 to 67. -/
theorem check_64 : numeratorsK 128 (2 ^ 127) trained 64 4 = true := by
  decide +kernel

/-- Numerators 68 to 71. -/
theorem check_68 : numeratorsK 128 (2 ^ 127) trained 68 4 = true := by
  decide +kernel

end Transformer.Rotate90.CapriMicro.Grid
