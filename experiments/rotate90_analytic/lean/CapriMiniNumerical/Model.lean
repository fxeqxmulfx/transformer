import CapriMiniNumerical.Data

/-!
# Mask 92 forward and reverse passes

The forward follows `Transformer.Rotate90.CapriMini.Paired.logit`.
Reverse mode applies the transpose of each tangent in
`Transformer.Rotate90.CapriMini.Paired.batchGradient`, with a zero
derivative at a zero ReLU preactivation. All arrays use compact scalar
coordinates in the same order as the initialization.
-/

namespace CapriMiniNumerical

@[inline] def zeros (n : Nat) : FloatArray := ⟨Array.replicate n 0⟩

@[inline] def addAt (x : FloatArray) (i : Nat) (value : Float) : FloatArray :=
  x.set! i (x[i]! + value)

@[inline] def matrixOffset (layer : Nat) : Nat := tableSize + layer * width * width

@[inline] def residualGain : Float := 1 / (2 * depth.toFloat : Float).sqrt

private def rmsNorm (x : @& FloatArray) : FloatArray × Float := Id.run do
  let mut sum := 0.0
  for i in [0:width] do
    sum := sum + x[i]! * x[i]!
  let inv := 1 / (1e-5 + sum / width.toFloat).sqrt
  let mut normalized := FloatArray.emptyWithCapacity width
  for i in [0:width] do
    normalized := normalized.push (inv * x[i]!)
  return (normalized, inv)

/-- Vector-Jacobian product using the normalized output and the reciprocal RMS. -/
private def rmsBackward (y gradient : @& FloatArray) (inv : Float) : FloatArray := Id.run do
  let mut dot := 0.0
  for i in [0:width] do
    dot := dot + y[i]! * gradient[i]!
  let mean := dot / width.toFloat
  let mut result := FloatArray.emptyWithCapacity width
  for i in [0:width] do
    result := result.push (inv * (gradient[i]! - y[i]! * mean))
  return result

structure BlockTrace where
  normalized : FloatArray
  preactivation : FloatArray
  inputInverse : Float
  branchInverse : Float
  deriving Inhabited

structure Trace where
  blocks : Array BlockTrace
  hidden : FloatArray
  finalInverse : Float

def forward (w : @& FloatArray) (row : Row) : Trace := Id.run do
  let a := row.numerator * width
  let b := row.denominator * width
  let mut x := FloatArray.emptyWithCapacity width
  for pair in [0:width / 2] do
    let i := 2 * pair
    x := (x.push (w[a + i]! - w[b + i + 1]!)).push (w[a + i + 1]! + w[b + i]!)
  let mut blocks := Array.mkEmpty depth
  for layer in [0:depth] do
    let offset := matrixOffset layer
    let (n, inputInverse) := rmsNorm x
    let mut pre := zeros width
    for i in [0:width] do
      let rowOffset := offset + i * width
      let ni := n[i]!
      for j in [0:width] do
        pre := addAt pre j (ni * w[rowOffset + j]!)
    let (y, branchInverse) := rmsNorm pre
    blocks := blocks.push ⟨n, y, inputInverse, branchInverse⟩
    x := FloatArray.emptyWithCapacity width
    for j in [0:width] do
      x := x.push (n[j]! + residualGain * max 0 y[j]!)
  let (hidden, finalInverse) := rmsNorm x
  return ⟨blocks, hidden, finalInverse⟩

/-- Raw tied readout in ascending token order. -/
def logits (w hidden : @& FloatArray) : FloatArray := Id.run do
  let mut z := FloatArray.emptyWithCapacity vocabulary
  for q in [0:vocabulary] do
    let offset := q * width
    let mut dot := 0.0
    for i in [0:width] do
      dot := dot + hidden[i]! * w[offset + i]!
    z := z.push dot
  return z

def argmax (z : @& FloatArray) : Nat := Id.run do
  let mut best := 0
  for q in [1:z.size] do
    if z[best]! < z[q]! then
      best := q
  return best

/-- Stable normalization, shared by inference loss and the backward pass. -/
private def softmax (z : @& FloatArray) (peak : Float) : FloatArray × Float := Id.run do
  let mut exp := FloatArray.emptyWithCapacity vocabulary
  let mut sum := 0.0
  for q in [0:vocabulary] do
    let value := (z[q]! - peak).exp
    exp := exp.push value
    sum := sum + value
  return (exp, sum)

def rowLoss (z : @& FloatArray) (target : Nat) : Float :=
  let peak := z[argmax z]!
  let (_, sum) := softmax z peak
  sum.log + (peak - z[target]!)

/-- Accumulate the full row gradient into previously collected batch gradients.
The tied table collects contributions from the readout and both operands. -/
def addRowGradient (w : @& FloatArray) (row : Row) (gradient : FloatArray) :
    FloatArray × Float := Id.run do
  let trace := forward w row
  let z := logits w trace.hidden
  let peak := z[argmax z]!
  let (unnormalized, sum) := softmax z peak
  let invSum := 1 / sum
  let mut gradient := gradient
  let mut hiddenGradient := zeros width
  for q in [0:vocabulary] do
    let residual := invSum * unnormalized[q]! - (if q == row.target then 1 else 0)
    let offset := q * width
    for i in [0:width] do
      gradient := addAt gradient (offset + i) (residual * trace.hidden[i]!)
      hiddenGradient := addAt hiddenGradient i (residual * w[offset + i]!)
  let mut dx := rmsBackward trace.hidden hiddenGradient trace.finalInverse
  for reverseIndex in [0:depth] do
    let layer := depth - 1 - reverseIndex
    let offset := matrixOffset layer
    let block := trace.blocks[layer]!
    let mut activatedGradient := FloatArray.emptyWithCapacity width
    for j in [0:width] do
      let value := if 0 < block.preactivation[j]! then residualGain * dx[j]! else 0
      activatedGradient := activatedGradient.push value
    let dpre := rmsBackward block.preactivation activatedGradient block.branchInverse
    let mut dn := FloatArray.emptyWithCapacity width
    for i in [0:width] do
      let rowOffset := offset + i * width
      let ni := block.normalized[i]!
      let mut d := dx[i]!
      for j in [0:width] do
        let g := dpre[j]!
        gradient := addAt gradient (rowOffset + j) (ni * g)
        d := d + w[rowOffset + j]! * g
      dn := dn.push d
    dx := rmsBackward block.normalized dn block.inputInverse
  let a := row.numerator * width
  let b := row.denominator * width
  for pair in [0:width / 2] do
    let i := 2 * pair
    gradient := addAt gradient (a + i) dx[i]!
    gradient := addAt gradient (a + i + 1) dx[i + 1]!
    gradient := addAt gradient (b + i) dx[i + 1]!
    gradient := addAt gradient (b + i + 1) (-dx[i]!)
  return (gradient, sum.log + (peak - z[row.target]!))

end CapriMiniNumerical
