module

public import Transformer.Grokking.FlatSpectrum.TablePart.E6Shuffle
public import Transformer.Landscape.Neural.SiLU
public import Transformer.Landscape.Neural.AdamW
public import Transformer.Grokking.Protocol.Decision
public import Mathlib.Algebra.Field.ZMod
public import Mathlib.Analysis.Calculus.Gradient.Basic

/-!
# First attainment of 100% by Rotate90 Dense with Peri-RMSNorm, SiLU and AdamW

The W128 Fast SiLU run in `fb8d3dc51:experiments/rotate90_analytic/experiment.py` uses
the split, initialization and sampler of `third_party/rotate90/reference.py`
(grokking_abmod f4996939). A UInt32 seed selects three SplitMix64 streams.
The split shuffles the numerator-major table once. Each epoch shuffles the
preceding training order in place. The final 48 rows form their own batch.

The forward normalizes the operand and answer embeddings, rotated sum, SiLU branch output
and final state. Box–Muller, the network, its minibatch gradients and AdamW use real arithmetic.
-/

@[expose] public section

namespace Transformer.Rotate90.SiLU

open Landscape.Neural

abbrev Row := Fin 97 × Fin 97

local instance : Fact (Nat.Prime 97) := ⟨by decide⟩

/-- The source enumerates all numerators, then denominators 1 through 96. -/
def operands (slot : Fin 9312) : Row :=
  (⟨slot.val / 96, by omega⟩, ⟨slot.val % 96 + 1, by omega⟩)

/-- The answer token represents field division, including the zero numerator. -/
def quotient (row : Row) : Fin 97 :=
  (row.1.val : ZMod 97) / (row.2.val : ZMod 97)

example : operands 0 = (0, 1) ∧ operands 9311 = (96, 96) := by decide
example : quotient (0, 96) = 0 ∧ quotient (1, 2) = 49 := by
  change (0 : ZMod 97) / 96 = 0 ∧ (1 : ZMod 97) / 2 = 49
  exact ⟨zero_div _, (div_eq_iff (by decide : (2 : ZMod 97) ≠ 0)).mpr (by decide)⟩

abbrev wordModulus : ℕ := 2 ^ 64

/-- SplitMix64 advances before mixing. Random access is used for Box–Muller. -/
def stateAfter (state count : ℕ) : ℕ :=
  (state + count * 0x9E3779B97F4A7C15) % wordModulus

/-- Word at a zero-based offset in a stream with the given initial state. -/
def streamWord (state offset : ℕ) : ℕ :=
  Grokking.FlatSpectrum.TablePart.E6.mix (stateAfter state (offset + 1))

/-- Seed of the source's embedding and matrix stream. -/
def weightSeed (seed : UInt32) : ℕ := seed.toNat ^^^ 0x73696D706C650004

/-- Draw an index with rejection as in `SplitMix64.index`. A complete cycle
of rejected words represents a nonreturning source call. After 2^64
advances the state repeats, so a longer search could not find a new word. -/
def drawIndex (bound : ℕ) (hb : 0 < bound) : ℕ → ℕ → Option (ℕ × Fin bound)
  | 0, _ => none
  | fuel + 1, state =>
    let next := stateAfter state 1
    let word := Grokking.FlatSpectrum.TablePart.E6.mix next
    if word < wordModulus % bound then drawIndex bound hb fuel next
    else some (next, ⟨word % bound, Nat.mod_lt _ hb⟩)

/-- Both the current permutation and the generator state survive epoch boundaries. -/
structure Shuffle (n : ℕ) where
  state : ℕ
  order : Vector (Fin n) n

/-- Descending Fisher–Yates swaps on a prefix of the current order. -/
def shufflePrefix {n : ℕ} : (size : ℕ) → size ≤ n → Shuffle n → Option (Shuffle n)
  | 0, _, s => some s
  | 1, _, s => some s
  | k + 2, h, s => do
    let (next, j) ← drawIndex (k + 2) (by omega) wordModulus s.state
    let order := s.order.swap (k + 1) j.val (by omega) (lt_of_lt_of_le j.isLt h)
    shufflePrefix (k + 1) (by omega) ⟨next, order⟩

/-- One source shuffle, starting from the order and state supplied. -/
def shuffle {n : ℕ} (s : Shuffle n) : Option (Shuffle n) :=
  shufflePrefix n (Nat.le_refl n) s

def firstShuffle (n seed : ℕ) : Option (Shuffle n) :=
  shuffle ⟨seed, Vector.ofFn id⟩

/-- The first 4,656 slots in this shuffled table train the model. -/
def splitOrder (seed : UInt32) : Option (Vector (Fin 9312) 9312) :=
  (firstShuffle 9312 (seed.toNat ^^^ 0x73706C6974730002)).map Shuffle.order

/-- The separate stream key for the order in which training slots are visited. -/
def firstEpoch (seed : UInt32) : Option (Shuffle 4656) :=
  firstShuffle 4656 (seed.toNat ^^^ 0x6261746368657303)

/-- Only the first update of a subsequent epoch reshuffles the preceding order. -/
def samplerAtUpdate (completed : ℕ) (s : Shuffle 4656) : Option (Shuffle 4656) :=
  if 0 < completed ∧ completed % 10 = 0 then shuffle s else some s

/-- Nine batches of 512 followed by one of 48. The update number here is
the number already completed, so the first batch starts at offset zero. -/
def batchRows (table : Vector (Fin 9312) 9312) (s : Shuffle 4656)
    (completed : ℕ) : Finset Row :=
  let start := completed % 10 * 512
  let slots := s.order.toArray.extract start (start + 512)
  (slots.toList.map fun i => operands (table.get (i.castLE (by decide)))).toFinset

/-- Held-out slot zero is shuffled table slot 4,656. -/
def heldoutRow (table : Vector (Fin 9312) 9312) (i : Fin 4656) : Row :=
  operands (table.get ⟨4656 + i.val, by omega⟩)

abbrev Coordinate := SiluIndex (Fin 97) (Fin 64)
abbrev Weights := SiluWeights (Fin 97) (Fin 64)

/-- The source uses the high 24 bits divided by 2^24 to generate each uniform variate. -/
noncomputable def unitDraw (state offset : ℕ) : ℝ :=
  ((streamWord state offset >>> 40 : ℕ) : ℝ) / 2 ^ 24

/-- One entry of the source's Box–Muller stream, with consecutive cosine and
sine entries sharing their two uniforms. The variance is the matrix's prescribed variance. -/
noncomputable def normalEntry (state offset : ℕ) (variance : ℝ) : ℝ :=
  let first := 2 * (offset / 2)
  let radius := Real.sqrt (-2 * Real.log (1 - unitDraw state first))
  let angle := 2 * Real.pi * unitDraw state (first + 1)
  Real.sqrt variance * radius * (if offset % 2 = 0 then Real.cos angle else Real.sin angle)

/-- Adjacent real coordinates in each of the 64 rotated channel pairs. -/
def channelOffset (i : Channels (Fin 64)) : ℕ := 2 * i.1.val + i.2.val

/-- The initializer consumes E first, then A, both in row-major order. -/
noncomputable def initialValue (seed : UInt32) : Coordinate → ℝ
  | .inl (q, i) => normalEntry (weightSeed seed) (q.val * 128 + channelOffset i) (1 / 128)
  | .inr (i, j) => normalEntry (weightSeed seed)
      (97 * 128 + channelOffset i * 128 + channelOffset j) (2 / 128)

/-- All state needed to continue the same run. Each coordinate retains both
Adam moments and its bias-correction clock. -/
structure RunState where
  table : Vector (Fin 9312) 9312
  sampler : Shuffle 4656
  optimizer : Coordinate → Grokking.AdamW.ScalarState

/-- One common seed drives the three source streams. The two Adam moments
and the update counter start at zero in every coordinate. -/
noncomputable def initial (seed : UInt32) : Option RunState := do
  let table ← splitOrder seed
  let sampler ← firstEpoch seed
  return ⟨table, sampler, fun i => Grokking.AdamW.seededScalarState (initialValue seed i)⟩

/-- Read the coordinates of E and A from a full AdamW state. -/
noncomputable def weights (s : RunState) : Weights :=
  WithLp.toLp 2 fun i => (s.optimizer i).parameter

/-- One ordinary AdamW update of both matrices using the mean cross-entropy
gradient of the actual training batch. The RMS epsilon is 1e-5, the Adam
epsilon is 1e-8, the betas are (0.9, 0.98), decay is 1, and the learning rate
warms up linearly from 0.001 to 0.01 over the first ten updates and stays there.
The experiment uses the batch gradient without clipping. -/
noncomputable def step (completed : ℕ) (s : RunState) : Option RunState := do
  let sampler ← samplerAtUpdate completed s.sampler
  let rows := batchRows s.table sampler completed
  let g := gradient (siluPeriLoss (1 / 100000) rows quotient) (weights s)
  let rate := rotate90Rate (1 / 100) completed
  let optimizer (i : Coordinate) := Grokking.AdamW.scalarNativeStep
    (9 / 10) (98 / 100) (1 / 100000000) 1 rate (s.optimizer i) (g i)
  return { s with sampler, optimizer }

/-- The initialized run after this many updates, provided all required shuffles completed. -/
noncomputable def run (seed : UInt32) : ℕ → Option RunState
  | 0 => initial seed
  | completed + 1 => (run seed completed).bind (step completed)

/-- Top-1 correctness on a held-out row, with ties resolved in token order 0 through 96. -/
def heldoutRowCorrect (s : RunState) (i : Fin 4656) : Prop :=
  let row := heldoutRow s.table i
  Grokking.Protocol.predict (siluPeriLogit (1 / 100000) (weights s) row.1 row.2) = quotient row

/-- Exact top-1 count on the disjoint second half of this run's split. -/
noncomputable def heldoutCorrect (s : RunState) : ℕ := by
  classical
  exact (Finset.univ.filter (heldoutRowCorrect s)).card

/-- The perfect score in the experiment means every held-out row is correct at this state. -/
theorem heldoutCorrect_eq_full_iff (s : RunState) :
    heldoutCorrect s = 4656 ↔ ∀ i, heldoutRowCorrect s i := by
  classical
  simpa [heldoutCorrect] using Finset.card_filter_eq_iff (s := .univ) (p := heldoutRowCorrect s)

/-- **Open.** For each UInt32 seed, Rotate90 Dense SiLU with Peri-RMSNorm and ordinary AdamW
classifies all 4,656 held-out divisions modulo 97 correctly at one update from 1 through 10,000. See
`experiments/rotate90_analytic/README.md`, “First attainment with Peri-RMSNorm”. -/
theorem reaches100 (seed : UInt32) :
    ∃ t : ℕ, 1 ≤ t ∧ t ≤ 10000 ∧
      ∃ s : RunState, run seed t = some s ∧ heldoutCorrect s = 4656 := by
  sorry

end Transformer.Rotate90.SiLU
