module

public import Transformer.TwoBases.AdaptiveStandstill.Potential
public import Mathlib.Analysis.Normed.Module.FiniteDimension

/-!
# The parts of the potential are continuous

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *The model*. The parts of
`Potential` are continuous functions of the place, the growth and the kick, so they are bounded
where these three are (`exists_abs_le_of_continuous`). `Climb` needs this for its means.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

/-- A continuous function of three numbers is bounded where the three are. -/
lemma exists_abs_le_of_continuous {function : ℝ × ℝ × ℝ → ℝ} (continuous : Continuous function)
    (radius : ℝ) : ∃ most, ∀ first second third, |first| ≤ radius → |second| ≤ radius →
      |third| ≤ radius → |function (first, second, third)| ≤ most := by
  obtain ⟨most, small⟩ := (isCompact_closedBall (0 : ℝ × ℝ × ℝ) radius).exists_bound_of_continuousOn
    continuous.continuousOn
  exact ⟨most, fun first second third first_le second_le third_le => small _ (by
    simp [Prod.norm_def, first_le, second_le, third_le])⟩

lemma continuous_potential {seed : ℝ} (seed_pos : 0 < seed) : Continuous (potential seed) := by
  have positive : ∀ place : ℝ, seed + place ^ 2 ≠ 0 := fun place => by positivity
  unfold potential
  fun_prop (disch := exact fun _ => positive _)

lemma continuous_stillPart {seed : ℝ} (seed_pos : 0 < seed) :
    Continuous fun three : ℝ × ℝ × ℝ => stillPart seed three.2.1 three.1 := by
  have positive : ∀ place : ℝ, seed + place ^ 2 ≠ 0 := fun place => by positivity
  unfold stillPart
  fun_prop (disch := exact fun _ => positive _)

lemma continuous_drawPart {seed : ℝ} (seed_pos : 0 < seed) :
    Continuous fun three : ℝ × ℝ × ℝ => drawPart seed three.2.1 three.2.2 three.1 := by
  have positive : ∀ place : ℝ, seed + place ^ 2 ≠ 0 := fun place => by positivity
  unfold drawPart
  fun_prop (disch := exact fun _ => positive _)

lemma continuous_squarePart {seed : ℝ} (seed_pos : 0 < seed) :
    Continuous fun three : ℝ × ℝ × ℝ => squarePart seed three.2.1 three.2.2 three.1 := by
  have positive : ∀ place : ℝ, seed + place ^ 2 ≠ 0 := fun place => by positivity
  have squares : ∀ place : ℝ, (seed + place ^ 2) ^ 2 ≠ 0 := fun place => by positivity
  unfold squarePart
  fun_prop (disch := first | exact fun _ => positive _ | exact fun _ => squares _)

lemma continuous_fourthPart {seed : ℝ} (seed_pos : 0 < seed) :
    Continuous fun three : ℝ × ℝ × ℝ => fourthPart seed three.2.1 three.2.2 three.1 := by
  have positive : ∀ place : ℝ, seed + place ^ 2 ≠ 0 := fun place => by positivity
  have squares : ∀ place : ℝ, (seed + place ^ 2) ^ 2 ≠ 0 := fun place => by positivity
  have nonzero := seed_pos.ne'
  unfold fourthPart
  fun_prop (disch := first | exact fun _ => positive _ | exact fun _ => squares _)

lemma fourthPart_nonneg {seed : ℝ} (seed_pos : 0 < seed) (growth kick place : ℝ) :
    0 ≤ fourthPart seed growth kick place := by
  unfold fourthPart
  positivity

end Transformer.TwoBases.AdaptiveStandstill
