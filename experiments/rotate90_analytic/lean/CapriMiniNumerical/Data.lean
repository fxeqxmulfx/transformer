import Init.Data.FloatArray

/-!
# Modular division and initialization for numeric capri-mini

This executable uses the three SplitMix64 streams specified in
`Transformer.Rotate90.SiLU.FirstHit` and the compact W12 × 8 weight layout
from `Transformer.Rotate90.CapriMini.Defs`. Floating-point operations are
binary64, including the He normal initialization.
-/

namespace CapriMiniNumerical

def vocabulary : Nat := 97
def width : Nat := 12
def depth : Nat := 8
def tableSize : Nat := vocabulary * width
def parameterCount : Nat := tableSize + depth * width * width
def half : Nat := vocabulary * (vocabulary - 1) / 2
def batchSize : Nat := 512

def pi : Float := 3.14159265358979323846

structure Row where
  numerator : Nat
  denominator : Nat
  target : Nat
  deriving Inhabited, BEq, Repr

/-- SplitMix64 advances before mixing, with UInt64 overflow. -/
def draw (state : UInt64) : UInt64 × UInt64 :=
  let next := state + 0x9e3779b97f4a7c15
  let z := (next ^^^ (next >>> 30)) * 0xbf58476d1ce4e5b9
  let z := (z ^^^ (z >>> 27)) * 0x94d049bb133111eb
  (next, z ^^^ (z >>> 31))

/-- Reject the incomplete interval at the bottom of the word range. -/
private def drawIndex (state bound : UInt64) : UInt64 × Nat := Id.run do
  let threshold := (0 - bound) % bound
  let mut state := state
  repeat
    let (next, word) := draw state
    if threshold ≤ word then return (next, (word % bound).toNat)
    state := next

/-- Descending Fisher–Yates on the current order, retaining the generator state. -/
def shuffle {α : Type} (state : UInt64) (rows : Array α) : UInt64 × Array α := Id.run do
  let mut state := state
  let mut rows := rows
  for i in [0:rows.size - 1] do
    let last := rows.size - 1 - i
    let (next, j) := drawIndex state (last + 1).toUInt64
    state := next
    rows := rows.swapIfInBounds last j
  return (state, rows)

/-- Numerator-major order, with all nonzero denominators in each row. -/
def divisionTable : Array Row := Id.run do
  let mut rows := Array.mkEmpty (2 * half)
  let mut inverses := #[0]
  for b in [1:vocabulary] do
    let inverse := (List.range vocabulary).find? fun i => b * i % vocabulary == 1
    inverses := inverses.push (inverse.getD 0)
  for a in [0:vocabulary] do
    for b in [1:vocabulary] do
      rows := rows.push ⟨a, b, a * inverses[b]! % vocabulary⟩
  return rows

def split (seed : UInt32) : Array Row × Array Row :=
  let (_, order) := shuffle (seed.toUInt64 ^^^ 0x73706c6974730002) divisionTable
  (order.extract 0 half, order.extract half order.size)

def samplerSeed (seed : UInt32) : UInt64 := seed.toUInt64 ^^^ 0x6261746368657303

private def unitDraw (state : UInt64) : UInt64 × Float :=
  let (next, word) := draw state
  (next, (word >>> 40).toFloat / 16777216)

/-- Consecutive cosine and sine entries share the same two uniforms.
Both parameter groups have standard deviation sqrt(2/12). -/
def initialWeights (seed : UInt32) : FloatArray := Id.run do
  let mut state := seed.toUInt64 ^^^ 0x73696d706c650004
  let mut weights := FloatArray.emptyWithCapacity parameterCount
  let deviation := (2 / width.toFloat : Float).sqrt
  for _ in [0:parameterCount / 2] do
    let (state', u) := unitDraw state
    let (next, v) := unitDraw state'
    let radius := deviation * (-2 * (1 - u).log).sqrt
    let angle := 2 * pi * v
    weights := (weights.push (radius * angle.cos)).push (radius * angle.sin)
    state := next
  return weights

end CapriMiniNumerical
