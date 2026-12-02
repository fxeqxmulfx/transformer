module

public import Transformer.Rotate90.CapriMicro.Grid.Trained

/-!
# Kernel checks of numerators 0 to 23

Source: the margin statement `fourBlock_division97_positiveMargin` in
`Transformer.Rotate90.CapriMicro.BlockMargins`.

Each theorem runs `numeratorsK` on four numerators of the trained weights at precision
`p = 128` with `μ = 2 ^ 127`, which is the margin `1 / 2`. One check takes about 18 s and
6 GB; the four files of checks import one another so that they build one at a time.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.Grid

/-- Numerators 0 to 3. -/
theorem check_0 : numeratorsK 128 (2 ^ 127) trained 0 4 = true := by
  decide +kernel

/-- Numerators 4 to 7. -/
theorem check_4 : numeratorsK 128 (2 ^ 127) trained 4 4 = true := by
  decide +kernel

/-- Numerators 8 to 11. -/
theorem check_8 : numeratorsK 128 (2 ^ 127) trained 8 4 = true := by
  decide +kernel

/-- Numerators 12 to 15. -/
theorem check_12 : numeratorsK 128 (2 ^ 127) trained 12 4 = true := by
  decide +kernel

/-- Numerators 16 to 19. -/
theorem check_16 : numeratorsK 128 (2 ^ 127) trained 16 4 = true := by
  decide +kernel

/-- Numerators 20 to 23. -/
theorem check_20 : numeratorsK 128 (2 ^ 127) trained 20 4 = true := by
  decide +kernel

end Transformer.Rotate90.CapriMicro.Grid
