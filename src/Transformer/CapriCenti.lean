module

public import Transformer.CapriCenti.ImageEdit.Training
public import Transformer.CapriCenti.Inference
public import Transformer.CapriCenti.Training

/-!
# Capri-Centi

Dense ND token readout, shared blockwise generation with re-encoded feedback,
and the teacher-forced ND cross-entropy with its AdamW update. ImageEdit
specializes this loop to character-conditioned RGB translation.
-/
