import Transformer.Rotate90.CapriMini.Training

namespace Transformer.Grokking.FiniteRecovery.CapriNano

open Transformer.Rotate90.CapriMini

/-- CAPRI Nano's width-32, four-block Fast run with split and training seed 421. -/
noncomputable abbrev config : RunConfig := fast 4 421

end Transformer.Grokking.FiniteRecovery.CapriNano
