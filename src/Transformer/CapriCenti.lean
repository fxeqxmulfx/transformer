module

public import Transformer.CapriCenti.DigitRecognition
public import Transformer.CapriCenti.Division97.Training
public import Transformer.CapriCenti.ImageEdit.Reply.Generation
public import Transformer.CapriCenti.ImageEdit.Reply.Training
public import Transformer.CapriCenti.Inference
public import Transformer.CapriCenti.Training

/-!
# Capri-Centi

Dense ND token readout, shared blockwise generation with re-encoded feedback,
and the teacher-forced ND cross-entropy with its AdamW update. ImageEdit
specializes this loop to character-conditioned RGB translation. Its reply
protocol learns the format and boundaries of mixed text and image answers.
DigitRecognition instantiates the ten-way tied readout for grayscale SD19.
Division97 draws the quotient from an image-only expression, then captions the
completed drawing in the same context and trains both outputs together.
-/
