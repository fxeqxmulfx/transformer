module

public import Transformer.Grokking.FlatSpectrum.Training.NuclearMin
public import Transformer.Grokking.FlatSpectrum.Training.AnswerCode

/-!
# The coded cross-entropy and the joint full-batch step

Source: `review/flat_spectrum.md`, *Joint full-gradient training of an answer code*.
The product `U Vᴴ` gives one complex feature per input pair. Each class has a
trainable complex readout, its answer code. A full-batch step updates both factors and
the code from the same state.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.Training

open Matrix
open Geometry (probability)

variable {m n k C : Type*} [Fintype m] [Fintype n] [Fintype k] [Fintype C]
  [DecidableEq m] [DecidableEq n] [DecidableEq C]

/-- A class probe reads the product at one observed cell with the current answer code. -/
def codedProbe (code : C → ℂ) (cell : m × n) (q : C) : Matrix m n ℂ :=
  Matrix.single cell.1 cell.2 (code q)

/-- Mean cross-entropy of the logits `Re(conj(code q) * X a b)` on the observed cells. -/
noncomputable def codedCrossEntropy (observed : Finset (m × n)) (label : m × n → C)
    (code : C → ℂ) (X : Matrix m n ℂ) : ℝ :=
  ceLoss (fun cell : observed => codedProbe code cell.val) (fun cell => label cell.val) X /
    observed.card

omit [DecidableEq C] in
/-- The coded loss reads only the observed cells, as required by XE7 in
`review/flat_spectrum.md`. -/
theorem codedCrossEntropy_eq_of_seen (observed : Finset (m × n)) (label : m × n → C)
    (code : C → ℂ) (X Y : Matrix m n ℂ)
    (h : ∀ cell ∈ observed, X cell.1 cell.2 = Y cell.1 cell.2) :
    codedCrossEntropy observed label code X = codedCrossEntropy observed label code Y := by
  have hlogits (cell : observed) (q : C) :
      pairing (codedProbe code cell.val q) X = pairing (codedProbe code cell.val q) Y := by
    simp only [codedProbe, pairing_single, h cell.val cell.property]
  simp only [codedCrossEntropy, ceLoss, hlogits]

/-- The full-batch derivative in the answer code, with the product held fixed. -/
noncomputable def answerCodeGradient (observed : Finset (m × n)) (label : m × n → C)
    (code : C → ℂ) (X : Matrix m n ℂ) (q : C) : ℂ :=
  (observed.card : ℝ)⁻¹ • ∑ cell ∈ observed,
    (probability (fun c => pairing (codedProbe code cell c) X) q -
      (if label cell = q then 1 else 0)) • X cell.1 cell.2

/-- Simultaneous full-gradient step on the mean cross-entropy with squared-norm
penalties `lam / 2` on the factors and `mu / 2` on the code. -/
noncomputable def jointCodeStep (observed : Finset (m × n)) (label : m × n → C)
    (lam mu η : ℝ) (state : (Matrix m k ℂ × Matrix n k ℂ) × (C → ℂ)) :
    (Matrix m k ℂ × Matrix n k ℂ) × (C → ℂ) :=
  let (factors, code) := state
  let product := factors.1 * factors.2ᴴ
  let probes := fun cell : observed => codedProbe code cell.val
  (decayStep (fun X => (observed.card : ℝ)⁻¹ • ceGrad probes (fun cell => label cell.val) X)
      η lam factors,
    fun q => code q - η • (answerCodeGradient observed label code product q + mu • code q))

/-- The joint full-batch trajectory from the supplied factors and answer code. -/
noncomputable def jointCodeRun (observed : Finset (m × n)) (label : m × n → C)
    (lam mu η : ℝ) (U₀ : Matrix m k ℂ) (V₀ : Matrix n k ℂ) (code₀ : C → ℂ) (t : ℕ) :
    (Matrix m k ℂ × Matrix n k ℂ) × (C → ℂ) :=
  (jointCodeStep observed label lam mu η)^[t] ((U₀, V₀), code₀)

end Transformer.Grokking.FlatSpectrum.Training
