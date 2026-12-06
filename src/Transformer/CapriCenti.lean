module

public import Transformer.CapriCenti.DigitRecognition
public import Transformer.CapriCenti.Division97.Stream
public import Transformer.CapriCenti.Division97.Training
public import Transformer.CapriCenti.ImageEdit.Reply.Generation
public import Transformer.CapriCenti.ImageEdit.Reply.Training
public import Transformer.CapriCenti.ImageEdit.Stream
public import Transformer.CapriCenti.Inference
public import Transformer.CapriCenti.Stream
public import Transformer.CapriCenti.Training

/-!
# Capri-Centi

Each Centi stack call visits the stored blocks once in order. Stream formalizes
the typed causal sequence used for contextual tiles.
DigitRecognition, ImageEdit.Stream and Division97.Stream specialize its normalized feedback,
predecessor losses and image boundaries. The earlier isolated SUMMARY encoder,
regional planner, mixed-reply grammar and their proofs remain available for
the single-traversal ND, ImageEdit and Division97 profiles.
-/
