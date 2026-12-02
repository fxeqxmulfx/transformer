module

public import Transformer.Grokking.FlatSpectrum.Training.NuclearMin
public import Transformer.Grokking.FlatSpectrum.Training.AnswerCode

/-!
# Full-gradient training with a learned answer code

Source: `review/flat_spectrum.md`, *Joint full-gradient training of an answer code*.
The product `U Vᴴ` gives one complex feature per input pair. Each class has a
trainable complex readout. A full-batch step updates both factors and the readout
from the same state. The conjecture relates the limiting product to the nuclear
objective with the limiting readout held fixed.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.Training

open Matrix Filter Topology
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

/-- **Joint full-gradient training of an answer code** (`review/flat_spectrum.md`,
WD4 and XE7, proposed extension). With positive penalties and a full-row-rank
initial stack, all sufficiently small positive steps yield a convergent run.
The limiting product minimizes the nuclear-penalized observed loss for the
limiting code. -/
theorem jointGradientDescent_nuclearMin
    {observed : Finset (m × n)} (ho : observed.Nonempty) (label : m × n → C)
    {lam mu : ℝ} (hlam : 0 < lam) (hmu : 0 < mu)
    {U₀ : Matrix m k ℂ} {V₀ : Matrix n k ℂ} (code₀ : C → ℂ)
    (hstart : Function.Surjective (stack U₀ V₀).mulVec) :
    ∃ η₀ > 0, ∀ η ∈ Set.Ioo 0 η₀,
      ∃ (U : Matrix m k ℂ) (V : Matrix n k ℂ) (code : C → ℂ),
        Tendsto (jointCodeRun observed label lam mu η U₀ V₀ code₀) atTop (𝓝 ((U, V), code)) ∧
          IsNuclearMin (codedCrossEntropy observed label code) lam (U * Vᴴ) := by
  sorry

private def modFourObservations : Finset (Fin 4 × Fin 4) :=
  {(0, 0), (1, 1), (2, 2), (3, 3), (0, 1), (1, 2), (2, 3), (3, 0)}

private def modFourLabel (cell : Fin 4 × Fin 4) : Fin 4 := cell.1 + cell.2

private def modFourLeft : Matrix (Fin 4) (Fin 4 ⊕ Fin 4) ℂ := fromCols 1 0

private def modFourRight : Matrix (Fin 4) (Fin 4 ⊕ Fin 4) ℂ := fromCols 1 1

private theorem modFourStart_surjective :
    Function.Surjective (stack modFourLeft modFourRight).mulVec := by
  intro v
  refine ⟨Sum.elim (fun i => v (.inl i)) (fun j => v (.inr j) - v (.inl j)), ?_⟩
  rw [stack, fromRows_mulVec]
  funext i
  cases i <;> simp [modFourLeft, modFourRight]

private theorem modFourStart_product : modFourLeft * modFourRightᴴ = 1 := by
  rw [modFourLeft, modFourRight, conjTranspose_fromCols_eq_fromRows_conjTranspose,
    fromCols_mul_fromRows]
  simp

example (code : Fin 4 → ℂ) :
    codedCrossEntropy modFourObservations modFourLabel code (Matrix.single 0 2 1) =
      codedCrossEntropy modFourObservations modFourLabel code 0 := by
  apply codedCrossEntropy_eq_of_seen
  intro cell hcell
  apply Matrix.single_apply_of_ne
  rintro ⟨ha, hb⟩
  have hhidden : ((0, 2) : Fin 4 × Fin 4) ∉ modFourObservations := by decide
  have heq : ((0, 2) : Fin 4 × Fin 4) = cell := Prod.ext ha hb
  exact hhidden (heq.symm ▸ hcell)

/-- The two observed diagonals of addition mod four satisfy the conjecture's
hypotheses with unit penalties and an initially zero code. -/
example :
    let code : Fin 4 → ℂ := 0
    (1 : ℝ) > 0 ∧ (1 : ℝ) > 0 ∧ modFourObservations.Nonempty ∧
      Function.Surjective (stack modFourLeft modFourRight).mulVec ∧ code = 0 :=
  ⟨one_pos, one_pos, by decide, modFourStart_surjective, rfl⟩

/-- The diagonal of the initial product contributes to the code gradient.
Its labels are even, twice for each even class. The other observed diagonal
has initial product zero. -/
private theorem modFourCodeGradient (q : Fin 4) :
    answerCodeGradient modFourObservations modFourLabel 0 1 q =
      if q.val % 2 = 0 then -(1 / 8 : ℂ) else 1 / 8 := by
  have hcard : modFourObservations.card = 8 := by decide
  have hlogit (cell : Fin 4 × Fin 4) (c : Fin 4) :
      pairing (codedProbe (0 : Fin 4 → ℂ) cell c) 1 = 0 := by
    rw [codedProbe, pairing_single]
    simp
  have hprob (cell : Fin 4 × Fin 4) (c : Fin 4) :
      probability (fun q => pairing (codedProbe (0 : Fin 4 → ℂ) cell q) 1) c = 1 / 4 := by
    norm_num [probability, hlogit]
  unfold answerCodeGradient
  rw [hcard]
  simp only [hprob]
  fin_cases q <;>
    norm_num [modFourObservations, modFourLabel, Matrix.one_apply, Finset.sum_insert,
      Algebra.smul_def]

/-- From a zero code, the first joint step separates even and odd answers. -/
example (η lam mu : ℝ) (q : Fin 4) :
    (jointCodeStep modFourObservations modFourLabel lam mu η
        ((modFourLeft, modFourRight), 0)).2 q =
      if q.val % 2 = 0 then (η : ℂ) / 8 else -(η : ℂ) / 8 := by
  simp only [jointCodeStep, modFourStart_product, modFourCodeGradient, Pi.zero_apply, smul_zero,
    add_zero, zero_sub]
  split <;> simp [Algebra.smul_def] <;> ring

end Transformer.Grokking.FlatSpectrum.Training
