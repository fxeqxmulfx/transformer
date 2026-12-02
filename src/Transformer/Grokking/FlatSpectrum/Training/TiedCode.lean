module

public import Transformer.Grokking.FlatSpectrum.Training.CodedLoss

/-!
# The tied first column and its full-gradient step

Source: `review/flat_spectrum.md`, *From the joint code to Capri Micro*, stage 1.
The code is the first column of the left factor, and `v` is the first column of the right
factor, so the product is `code vᴴ + U Vᴴ`. The derivative of the code includes both the
derivative of the product and the derivative of the class readout.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.Training

open Matrix

variable {C k : Type*} [Fintype C] [Fintype k] [DecidableEq C]

/-- Free factors, the shared code, and the first column of the right factor. -/
abbrev TiedCodeState (C k : Type*) :=
  (Matrix C k ℂ × Matrix C k ℂ) × ((C → ℂ) × (C → ℂ))

/-- The first left factor column is the code used by the classifier. -/
def tiedCodeOffset (code v : C → ℂ) : Matrix C C ℂ :=
  vecMulVec code (fun q => star (v q))

/-- This simultaneous step uses the factor penalty on both first columns and
the separate code penalty on the shared column. -/
noncomputable def tiedCodeStep (observed : Finset (C × C)) (label : C × C → C)
    (lam mu η : ℝ) (state : TiedCodeState C k) : TiedCodeState C k :=
  let (factors, code, v) := state
  let offset := tiedCodeOffset code v
  let product := offset + factors.1 * factors.2ᴴ
  let probes := fun cell : observed => codedProbe code cell.val
  let grad := fun X => (observed.card : ℝ)⁻¹ • ceGrad probes (fun cell => label cell.val) X
  let productGrad := grad product
  let codeGrad := answerCodeGradient observed label code product
  (decayStep (fun R => grad (offset + R)) η lam factors,
    code - η • (productGrad *ᵥ v + codeGrad + (lam + mu) • code),
    v - η • (productGradᴴ *ᵥ code + lam • v))

/-- The joint trajectory with the shared column and its partner updated at every step. -/
noncomputable def tiedCodeRun (observed : Finset (C × C)) (label : C × C → C)
    (lam mu η : ℝ) (start : TiedCodeState C k) (t : ℕ) : TiedCodeState C k :=
  (tiedCodeStep observed label lam mu η)^[t] start

end Transformer.Grokking.FlatSpectrum.Training
