module

public import Transformer.Rotate90.CapriNanoVersionTwo.TableDisplacement
public import Mathlib.Analysis.Convex.Function
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic

/-!
# Energy in fixed additive Fourier planes

Source `experiments/capri_nano/basis_growth.md`, §4, equations (5)–(7).
We use real and imaginary coordinates of the 48 conjugate pairs of the
normalized tied table. Energies are absolute powers before division by
the total centered power.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNanoVersionTwo

abbrev BasisFrequency := Fin 48
abbrev BasisComponent := Bool × AdditionChannel

/-- Basis growth note §1. The two real test waves of a conjugate pair.
A frequency index of zero stands for the first nonconstant character. -/
noncomputable def basisWave (frequency : BasisFrequency) (imaginary : Bool)
    (token : AdditionToken) : ℝ :=
  let phase := 2 * Real.pi * (frequency.val + 1 : ℝ) * token.val / 97
  if imaginary then -Real.sin phase else Real.cos phase

/-- Basis growth note §1. Select one channel of the real or imaginary part. -/
noncomputable def basisComponent (table : AdditionTable) (frequency : BasisFrequency)
    (component : BasisComponent) : ℝ :=
  ∑ token, (basisWave frequency component.1 token / 97) * table token component.2

/-- Basis growth note (5). Total power in a fixed set of frequency pairs. -/
noncomputable def selectedPower (selection : Finset BasisFrequency)
    (table : AdditionTable) : ℝ :=
  ∑ frequency ∈ selection, ∑ component : BasisComponent,
    2 * basisComponent table frequency component ^ 2

/-- Basis growth note (6). Linear term of the energy change for a fixed set. -/
noncomputable def selectedWork (selection : Finset BasisFrequency)
    (table change : AdditionTable) : ℝ :=
  ∑ frequency ∈ selection, ∑ component : BasisComponent,
    4 * basisComponent table frequency component * basisComponent change frequency component

/-- Basis growth note (4). Contribution of one of the two table uses,
with the endpoints fixed by the whole step. -/
noncomputable def selectedContribution (selection : Finset BasisFrequency)
    (before after part : AdditionTable) : ℝ :=
  ∑ frequency ∈ selection, ∑ component : BasisComponent,
    2 * (basisComponent after frequency component + basisComponent before frequency component) *
      basisComponent part frequency component

/-- Basis growth note (5). A real Fourier component is linear in the
normalized table, with no assumption on the frequency ranking. -/
theorem basisComponentAdd (first second : AdditionTable)
    (frequency : BasisFrequency) (component : BasisComponent) :
    basisComponent (first + second) frequency component =
      basisComponent first frequency component + basisComponent second frequency component := by
  unfold basisComponent
  simp only [Pi.add_apply, mul_add, Finset.sum_add_distrib]

/-- Basis growth note (5). Real scalar multiplication commutes with the transform. -/
theorem basisComponentScale (weight : ℝ) (table : AdditionTable)
    (frequency : BasisFrequency) (component : BasisComponent) :
    basisComponent (weight • table) frequency component =
      weight * basisComponent table frequency component := by
  unfold basisComponent
  rw [Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro token _
  simp only [Pi.smul_apply, smul_eq_mul]
  ring

/-- Basis growth note (4). Polarization gives the two contributions
to a finite change of any selected set of pairs. -/
theorem selectedPowerSplit (selection : Finset BasisFrequency)
    (before input classifier : AdditionTable) :
    let after := before + (input + classifier)
    selectedPower selection after - selectedPower selection before =
      selectedContribution selection before after input +
      selectedContribution selection before after classifier := by
  dsimp only
  unfold selectedPower selectedContribution
  rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro frequency _
  rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro component _
  simp only [basisComponentAdd]
  ring

/-- Basis growth note (6). The error of the tangent lower bound
is exactly the energy of the motion in the same planes. -/
theorem selectedPowerChange (selection : Finset BasisFrequency)
    (table change : AdditionTable) :
    selectedPower selection (table + change) =
      selectedPower selection table + selectedWork selection table change +
        selectedPower selection change := by
  unfold selectedPower selectedWork
  rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro frequency _
  rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro component _
  rw [basisComponentAdd]
  ring

/-- Basis growth note (5). Selected powers cannot be negative. -/
theorem selectedPowerNonnegative (selection : Finset BasisFrequency)
    (table : AdditionTable) : 0 ≤ selectedPower selection table :=
  Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ =>
    mul_nonneg (by norm_num) (sq_nonneg _)

/-- Basis growth note (7). The exact Jensen gap is the power in the
difference of the two tables times the product of the two weights. -/
theorem selectedPowerJensen (selection : Finset BasisFrequency)
    (first second : AdditionTable) {left right : ℝ} (unit : left + right = 1) :
    selectedPower selection (left • first + right • second) +
        left * right * selectedPower selection (first + (-1 : ℝ) • second) =
      left * selectedPower selection first + right * selectedPower selection second := by
  unfold selectedPower
  simp only [Finset.mul_sum]
  rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro frequency _
  rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro component _
  simp only [basisComponentAdd, basisComponentScale]
  linear_combination
    (2 * left * basisComponent first frequency component ^ 2 +
     2 * right * basisComponent second frequency component ^ 2) * unit

example := selectedPowerJensen {10, 12, 31} (fun token _ => (token.val : ℝ))
  (fun _ channel => (channel.val : ℝ)) (left := 1 / 3) (right := 2 / 3) (by norm_num)

/-- Basis growth note (7). Convexity on the whole space of effective tables. -/
theorem selectedPowerConvex (selection : Finset BasisFrequency) :
    ConvexOn ℝ Set.univ (selectedPower selection) := by
  refine ⟨convex_univ, ?_⟩
  intro first _ second _ left right leftBound rightBound unit
  simp only [smul_eq_mul]
  rw [← selectedPowerJensen selection first second unit]
  exact le_add_of_nonneg_right
    (mul_nonneg (mul_nonneg leftBound rightBound) (selectedPowerNonnegative _ _))

end Transformer.Rotate90.CapriNanoVersionTwo
