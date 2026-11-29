import CapriMiniNumerical.Model

/-!
# Numerical AdamW and WSD for W12 × 8

The optimizer matches the WSD specialization of
`Transformer.Rotate90.CapriMini.Training`: peak 0.12, betas (0.9, 0.95),
epsilon 1e-8, and decoupled decay 0.0001 in both groups.
-/

namespace CapriMiniNumerical

def peakRate : Float := 0.12
def beta1 : Float := 0.9
def beta2 : Float := 0.95
def adamEpsilon : Float := 1e-8
def decay : Float := 0.0001

/-- One-based WSD with a 2% warmup and a 20% cosine cooldown. -/
def rate (budget step : Nat) : Float :=
  let warmup := max 1 (budget / 50)
  let start := budget - budget / 5
  if start < budget && start < step then
    let progress := (min step budget - start).toFloat / (budget - start).toFloat
    peakRate / 2 * (1 + (pi * progress).cos)
  else
    peakRate * min 1 (step.toFloat / warmup.toFloat)

structure AdamW where
  weights : FloatArray
  moment : FloatArray
  variance : FloatArray
  beta1Power : Float
  beta2Power : Float

def AdamW.initial (seed : UInt32) : AdamW :=
  ⟨initialWeights seed, zeros parameterCount, zeros parameterCount, 1, 1⟩

/-- The gradient input is a sum over the batch; Adam uses its mean. -/
def AdamW.step (s : AdamW) (gradient : @& FloatArray) (batchSize : Nat)
    (learningRate : Float) : AdamW := Id.run do
  let b1Power := s.beta1Power * beta1
  let b2Power := s.beta2Power * beta2
  let b1Correction := 1 - b1Power
  let b2Root := (1 - b2Power).sqrt
  let shrink := 1 - learningRate * decay
  let scale := 1 / batchSize.toFloat
  let mut weights := s.weights
  let mut moment := s.moment
  let mut variance := s.variance
  for i in [0:parameterCount] do
    let g := scale * gradient[i]!
    let m := beta1 * moment[i]! + (1 - beta1) * g
    let v := beta2 * variance[i]! + (1 - beta2) * (g * g)
    let direction := (m / b1Correction) / (v.sqrt / b2Root + adamEpsilon)
    weights := weights.set! i (shrink * weights[i]! - learningRate * direction)
    moment := moment.set! i m
    variance := variance.set! i v
  return ⟨weights, moment, variance, b1Power, b2Power⟩

structure Sampler where
  state : UInt64
  order : Array Row
  next : Nat

def Sampler.initial (seed : UInt32) (rows : Array Row) : Sampler :=
  ⟨samplerSeed seed, rows, rows.size⟩

/-- The partial last batch is used before the next in-place epoch shuffle. -/
def Sampler.batch (s : Sampler) : Sampler × Array Row :=
  let (state, order, start) := if s.next == s.order.size then
    let (state, order) := shuffle s.state s.order
    (state, order, 0)
  else (s.state, s.order, s.next)
  let stop := min (start + batchSize) order.size
  (⟨state, order, stop⟩, order.extract start stop)

def batchGradient (w : @& FloatArray) (rows : Array Row) : FloatArray × Float := Id.run do
  let mut gradient := zeros parameterCount
  let mut loss := 0.0
  for row in rows do
    let (next, value) := addRowGradient w row gradient
    gradient := next
    loss := loss + value
  return (gradient, loss / rows.size.toFloat)

structure Evaluation where
  correct : Nat
  loss : Float
  minMargin : Float
  worst : Row
  deriving Repr

/-- Score top-1 and the smallest gap to a competing answer over these rows. -/
def evaluate (w : @& FloatArray) (rows : @& Array Row) : Evaluation := Id.run do
  let mut correct := 0
  let mut loss := 0.0
  let mut minMargin := (1 : Float) / 0
  let mut worst := default
  for row in rows do
    let z := logits w (forward w row).hidden
    if argmax z == row.target then
      correct := correct + 1
    loss := loss + rowLoss z row.target
    let mut competitor := (-1 : Float) / 0
    for q in [0:vocabulary] do
      if q != row.target then
        competitor := max competitor z[q]!
    let margin := z[row.target]! - competitor
    if margin < minMargin then
      minMargin := margin
      worst := row
  return ⟨correct, loss / rows.size.toFloat, minMargin, worst⟩

end CapriMiniNumerical
