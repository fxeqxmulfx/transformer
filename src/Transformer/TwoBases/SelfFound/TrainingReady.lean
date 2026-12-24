module

public import Transformer.TwoBases.SelfFound.TrainingAlmostEvery
public import Transformer.TwoBases.SelfFound.TrainingLimit

/-!
# The starts from which one unit finds a character

Source: the question whether product units find the two bases of `a / b + c` by themselves, for the
rule `alternation` of `TrainingDefs` on a table of `TrainingForm`.

`Ready table start` says that one character stands ahead of all others, with the parts read off the
table by `partOf`. It is an open condition on the table and the start together (`isOpen_ready`),
and it holds for almost every start (`ae_ready`). From a ready start the run converges to a single
character (`Ready.settles`), and at every round it is continuous in the table
(`Ready.continuousAt_alternation` in `TrainingContinuity`). So a table that is known up to a small
error does no harm to a run of a fixed length.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset Matrix MeasureTheory Filter Topology
open scoped ComplexConjugate

variable {A B I : Type*} [Fintype A] [Fintype B] [Fintype I] [DecidableEq I]
  {wave : I → B → ℂ} {part : I → Matrix A A ℂ} {mass gain : ℝ}

/-- The part of a table that belongs to the character `i`, up to scale. -/
def partOf (wave : I → B → ℂ) (table : A → B → A → ℂ) (i : I) : Matrix A A ℂ :=
  Matrix.of fun first answer => ∑ b, conj (wave i b) * table first b answer

/-- One character stands ahead of all others at the start. -/
def Ready (wave : I → B → ℂ) (table : A → B → A → ℂ) (start : ProductUnit A B A) : Prop :=
  ∃ leader, partOf wave table leader *ᵥ start.1 ≠ 0 ∧ amount wave start.2.1 leader ≠ 0 ∧
    ∀ i ≠ leader, standing wave (partOf wave table) start i <
      standing wave (partOf wave table) start leader

omit [Fintype A] in
lemma partOf_form (waves : IsOrthogonal wave mass) (gain : ℝ) (i : I) :
    partOf wave ((gain : ℂ) • formTable wave part) i = ((gain * mass : ℝ) : ℂ) • part i := by
  ext a c
  have h (j : I) := waves.inner i j
  simp only [partOf, formTable, of_apply, Pi.smul_apply, Matrix.smul_apply, smul_eq_mul, mul_sum]
  rw [sum_comm]
  calc _ = ∑ j, gain * part j a c * ∑ b, conj (wave i b) * wave j b := by
        refine sum_congr rfl fun j _ => ?_
        rw [mul_sum]
        exact sum_congr rfl fun b _ => by ring
    _ = _ := by simp [h]; ring

lemma ready_form_iff (waves : IsOrthogonal wave mass) (gain_pos : 0 < gain)
    (start : ProductUnit A B A) :
    Ready wave ((gain : ℂ) • formTable wave part) start ↔
      ∃ leader, part leader *ᵥ start.1 ≠ 0 ∧ amount wave start.2.1 leader ≠ 0 ∧
        ∀ i ≠ leader, standing wave part start i < standing wave part start leader := by
  have scale_pos : 0 < gain * mass := mul_pos gain_pos waves.mass_pos
  have h (i : I) : standing wave (partOf wave ((gain : ℂ) • formTable wave part)) start i =
      gain * mass * standing wave part start i := by
    rw [standing, standing, partOf_form waves, smul_mulVec, size_smul, Complex.norm_real,
      Real.norm_of_nonneg scale_pos.le, mul_assoc]
  simp only [Ready, h, mul_lt_mul_iff_right₀ scale_pos, partOf_form waves, smul_mulVec, ne_eq,
    smul_eq_zero, Complex.ofReal_eq_zero, scale_pos.ne', false_or]

omit [DecidableEq I] in
/-- **Being ready is an open condition** on the table and the start. -/
theorem isOpen_ready (wave : I → B → ℂ) :
    IsOpen {pair : (A → B → A → ℂ) × ProductUnit A B A | Ready wave pair.1 pair.2} := by
  have component (i : I) : Continuous fun pair : (A → B → A → ℂ) × ProductUnit A B A =>
      partOf wave pair.1 i *ᵥ pair.2.1 := by
    unfold partOf mulVec dotProduct
    simp only [of_apply]
    fun_prop
  have share (i : I) : Continuous fun pair : (A → B → A → ℂ) × ProductUnit A B A =>
      amount wave pair.2.2.1 i := by
    unfold amount
    fun_prop
  have place (i : I) : Continuous fun pair : (A → B → A → ℂ) × ProductUnit A B A =>
      standing wave (partOf wave pair.1) pair.2 i :=
    (continuous_size.comp (component i)).mul
      ((share i).norm.rpow_const fun _ => .inr Real.goldenRatio_pos.le)
  simp only [Ready, Set.ofPred_exists, Set.ofPred_and, Set.ofPred_forall]
  exact isOpen_iUnion fun leader => (isOpen_ne_fun (component leader) continuous_const).inter
    ((isOpen_ne_fun (share leader) continuous_const).inter
      (isOpen_iInter_of_finite fun i => isOpen_iInter_of_finite fun _ =>
        isOpen_lt (place i) (place leader)))

/-- **Almost every start is ready.** -/
theorem ae_ready (waves : IsOrthogonal wave mass) (gain_pos : 0 < gain) (nonzero : part ≠ 0) :
    ∀ᵐ start : ProductUnit A B A, Ready wave ((gain : ℂ) • formTable wave part) start := by
  have measurable : MeasurableSet {start : ProductUnit A B A |
      Ready wave ((gain : ℂ) • formTable wave part) start} :=
    ((isOpen_ready wave).preimage (Continuous.prodMk_right _)).measurableSet
  rw [Measure.volume_eq_prod, Measure.ae_prod_iff_ae_ae measurable]
  filter_upwards [ae_ahead waves nonzero] with left hleft
  have slice : MeasurableSet {rest : (B → ℂ) × (A → ℂ) |
      Ready wave ((gain : ℂ) • formTable wave part) (left, rest)} :=
    measurable_prodMk_left measurable
  rw [Measure.volume_eq_prod, Measure.ae_prod_iff_ae_ae slice]
  filter_upwards [hleft] with right hright
  exact Eventually.of_forall fun out => (ready_form_iff waves gain_pos _).mpr (hright out)

example := ae_ready (isOrthogonal_diagonal (J := Fin 2)) one_pos diagonalPart_ne_zero

/-- In the diagonal table a unit that answers at one place is ready. -/
lemma ready_diagonal {J : Type*} [Fintype J] [DecidableEq J] (leader : J) :
    Ready diagonalWave (((1 : ℝ) : ℂ) • formTable diagonalWave diagonalPart)
      (diagonalUnit leader) :=
  (ready_form_iff isOrthogonal_diagonal one_pos _).mpr ⟨leader, ahead_diagonal leader⟩

/-- **From a ready start the run converges to a single character.** -/
theorem Ready.settles {start : ProductUnit A B A}
    (ready : Ready wave ((gain : ℂ) • formTable wave part) start) (parts : IsParts part)
    (waves : IsOrthogonal wave mass) (gain_pos : 0 < gain) :
    ∃ leader unit, SingleWave wave part leader unit ∧
      Tendsto (alternation ((gain : ℂ) • formTable wave part) start) atTop (𝓝 unit) := by
  obtain ⟨leader, left_ne, right_ne, ahead⟩ := (ready_form_iff waves gain_pos start).mp ready
  exact ⟨leader, tendsto_alternate parts waves gain_pos left_ne right_ne ahead⟩

example := (ready_diagonal (0 : Fin 2)).settles isParts_diagonal isOrthogonal_diagonal one_pos

end Transformer.TwoBases.SelfFound
