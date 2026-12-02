module

public import Transformer.Rotate90.CapriMicro.Grid.Margins0

/-!
# Kernel checks of numerators 24 to 47

Source: the margin statement `fourBlock_division97_positiveMargin` in
`Transformer.Rotate90.CapriMicro.BlockMargins`.

Each theorem runs `numeratorsK` on four numerators of the trained weights at precision
`p = 128` with `μ = 2 ^ 127`, which is the margin `1 / 2`. One check takes about 18 s and
6 GB; the four files of checks import one another so that they build one at a time.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.Grid

/-- Numerators 24 to 27. -/
theorem check_24 : numeratorsK 128 (2 ^ 127) trained 24 4 = true := by
  decide +kernel

/-- Numerators 28 to 31. -/
theorem check_28 : numeratorsK 128 (2 ^ 127) trained 28 4 = true := by
  decide +kernel

/-- Numerators 32 to 35. -/
theorem check_32 : numeratorsK 128 (2 ^ 127) trained 32 4 = true := by
  decide +kernel

/-- Numerators 36 to 39. -/
theorem check_36 : numeratorsK 128 (2 ^ 127) trained 36 4 = true := by
  decide +kernel

/-- Numerators 40 to 43. -/
theorem check_40 : numeratorsK 128 (2 ^ 127) trained 40 4 = true := by
  decide +kernel

/-- Numerators 44 to 47. -/
theorem check_44 : numeratorsK 128 (2 ^ 127) trained 44 4 = true := by
  decide +kernel

end Transformer.Rotate90.CapriMicro.Grid
