module

public import Transformer.Basis.Basic
public import Transformer.Basis.Depth
public import Transformer.Basis.Recall
public import Transformer.Basis.Parity
public import Transformer.Basis.Tasks
public import Transformer.Basis.Requirements
public import Transformer.Basis.Encoding
public import Transformer.Basis.RecallAnswer
public import Transformer.Basis.RecallParsed
public import Transformer.Basis.RecallWriteIntervention
public import Transformer.Basis.RecallTablePositions
public import Transformer.Basis.RecallPrefixPositions

/-!
# Basis on List Int

Raw integer-token semantics for depth E_2/E_4, easy/hard MQAR and
no-scratchpad parity. Each total function preserves its input and appends
one answer; two calls generate parity's answer and EOS. SolvesTask states
agreement on the supervised grammar within the actual context cap.

Source: python/src/lab/domain/basis.py and infrastructure/benchmarks/synthetic/ at
cbafbe9. The real model adapter and prediction certificates are exported by
Transformer.GPTMini.TokenInterface. Necessary answer distinctions cover
depth order, raw MQAR binding/overwrites and parity bits. Every supervised
prefix is proved to be nonempty, encodable and within its actual context.
Raw recall parser inversion identifies the final adjacent matching write,
including unrelated later records and hard-mode overwrites.
The complete parser decomposition also retains all earlier/later table
and query/filler alphabet checks needed by the actual raw encoder.
Exact serialization indices prove value/key adjacency and bound every
matching record index by the parser's selected chronological last write.
Those exact adjacency/last-write bounds now hold at original integer
positions in complete BOS/table/query prefixes, with final query derived.
-/

@[expose] public section
