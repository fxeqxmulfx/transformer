module

public import Transformer.Grokking.FlatSpectrum.Training.JointAnswerCode

/-!
# Full-gradient training with one tied operand coordinate

Source: `review/flat_spectrum.md`, *From the joint code to Capri Micro*, stage 1.
The code is the first column of the left factor. Its derivative includes both
the derivative of the product and the derivative of the class readout.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.Training

open Matrix Filter Topology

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

/-- **The tied first column leaves a nuclear minimum for the free product**
(`review/flat_spectrum.md`, *From the joint code to Capri Micro*, stage 1).
The rank condition is on the free stack. The loss at the limit includes the
rank-one offset of the two learned columns. -/
theorem tiedCodeGradientDescent_nuclearMin
    {observed : Finset (C × C)} (ho : observed.Nonempty) (label : C × C → C)
    {lam mu : ℝ} (hlam : 0 < lam) (hmu : 0 < mu) (start : TiedCodeState C k)
    (hstart : Function.Surjective (stack start.1.1 start.1.2).mulVec) :
    ∃ η₀ > 0, ∀ η ∈ Set.Ioo 0 η₀,
      ∃ (U V : Matrix C k ℂ) (code v : C → ℂ),
        Tendsto (tiedCodeRun observed label lam mu η start) atTop (𝓝 ((U, V), code, v)) ∧
          IsNuclearMin (fun R => codedCrossEntropy observed label code (tiedCodeOffset code v + R))
            lam (U * Vᴴ) := by
  sorry

/-- One observed cell with unit penalties and identity free stack. -/
example :
    let observed : Finset (Fin 1 × Fin 1) := {(0, 0)}
    let start : TiedCodeState (Fin 1) (Fin 1 ⊕ Fin 1) :=
      ((fromCols 1 0, fromCols 0 1), 1, 1)
    observed.Nonempty ∧ (0 : ℝ) < 1 ∧
      Function.Surjective (stack start.1.1 start.1.2).mulVec := by
  refine ⟨by decide, one_pos, ?_⟩
  intro v
  refine ⟨v, ?_⟩
  rw [stack, fromRows_mulVec]
  funext i
  cases i <;> simp

end Transformer.Grokking.FlatSpectrum.Training
