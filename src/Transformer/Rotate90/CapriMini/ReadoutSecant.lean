module

public import Transformer.Rotate90.CapriMini.ReadoutCenteredBounds

/-! # Signed finite differences of the tied softmax readout -/

@[expose] public section

namespace Transformer.Rotate90.CapriMini.Paired

open Landscape.Neural Matrix

noncomputable def readoutSecantColumn {C V : Type*} [Fintype V]
    (E : V → C → ℝ) (p₀ omega : V → ℝ) (q : V) (i : C) : ℝ :=
  omega q * (E q i - ∑ k, p₀ k * E k i)

theorem softmax_readout_difference {C V : Type*} [Fintype C] [Fintype V]
    (E E₀ : V → C → ℝ) (h h₀ : C → ℝ) (p p₀ omega indicator : V → ℝ)
    (hp : ∀ q, p q - p₀ q = omega q * (tiedReadout E h q - tiedReadout E₀ h₀ q) -
      p₀ q * ∑ k, omega k * (tiedReadout E h k - tiedReadout E₀ h₀ k)) (i : C) :
    let b := readoutSecantColumn E p₀ omega
    (∑ q, E q i * (p q - indicator q)) - (∑ q, E₀ q i * (p₀ q - indicator q)) =
      (∑ j, (∑ q, b q i * E q j) * (h j - h₀ j)) +
        ∑ q, ((p₀ q - indicator q) * (E q i - E₀ q i) +
          b q i * ∑ j, h₀ j * (E q j - E₀ q j)) := by
  dsimp only
  let b := readoutSecantColumn E p₀ omega
  let z := fun q => tiedReadout E h q - tiedReadout E₀ h₀ q
  have hPair (q : V) :
      E q i * (p q - indicator q) - E₀ q i * (p₀ q - indicator q) =
        E q i * (p q - p₀ q) + (p₀ q - indicator q) * (E q i - E₀ q i) := by ring
  have hProjected :
      (∑ q, E q i * (p q - p₀ q)) = ∑ q, b q i * z q := by
    have hp' (q : V) : p q - p₀ q = omega q * z q - p₀ q * ∑ k, omega k * z k := hp q
    simp_rw [hp', mul_sub, Finset.sum_sub_distrib]
    have hOut (q : V) :
        E q i * (p₀ q * ∑ k, omega k * z k) =
          (p₀ q * E q i) * ∑ k, omega k * z k := by ring
    simp_rw [hOut]
    rw [← Finset.sum_mul, Finset.mul_sum, ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro q _
    simp only [b, readoutSecantColumn]
    ring
  have hZ (q : V) : z q = (∑ j, E q j * (h j - h₀ j)) + ∑ j, h₀ j * (E q j - E₀ q j) := by
    simp only [z, tiedReadout, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    apply Finset.sum_congr rfl
    intro j _
    ring
  have hTransport :
      (∑ q, b q i * (∑ j, E q j * (h j - h₀ j))) =
        ∑ j, (∑ q, b q i * E q j) * (h j - h₀ j) := by
    simp_rw [Finset.mul_sum, Finset.sum_mul, ← mul_assoc]
    exact Finset.sum_comm
  rw [← Finset.sum_sub_distrib]
  simp_rw [hPair, Finset.sum_add_distrib]
  rw [hProjected]
  simp_rw [hZ, mul_add, Finset.sum_add_distrib]
  rw [hTransport]
  ring

/-- Project a direct tied-table difference before applying its coordinate offsets. -/
noncomputable def projectedReadoutTableMatrix {C : Type*} [Fintype C]
    (P : Matrix C C ℝ) (b h₀ : C → ℝ) (d₀ : ℝ) : Matrix C C ℝ := fun i j =>
  d₀ * P i j + (P.mulVec b) i * h₀ j

theorem projectedReadoutTableMatrix_mulVec {C : Type*} [Fintype C]
    (P : Matrix C C ℝ) (b h₀ v : C → ℝ) (d₀ : ℝ) :
    (projectedReadoutTableMatrix P b h₀ d₀).mulVec v =
      P.mulVec (fun j => d₀ * v j + b j * ∑ k, h₀ k * v k) := by
  funext i
  simp only [projectedReadoutTableMatrix, Matrix.mulVec, dotProduct, add_mul, mul_add,
    Finset.sum_add_distrib, mul_assoc, ← Finset.mul_sum]
  congr 1
  · rw [Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j _
    ring
  · rw [Finset.sum_mul]
    simp only [mul_assoc]

end Transformer.Rotate90.CapriMini.Paired
