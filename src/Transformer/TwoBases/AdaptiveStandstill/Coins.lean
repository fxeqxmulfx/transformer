module

public import Mathlib.Probability.BorelCantelli
public import Mathlib.Probability.Independence.InfinitePi
public import Transformer.TwoBases.AdaptiveStandstill.Noise
public import Transformer.TwoBases.SelfFedCoins

/-!
# Coins for the noise of the windows

Source: `experiments/capri_milli_convergence/tracks/adaptive-standstill.md`, *The model*. A closed case
of the noise: every window throws a fair coin, `1` or `-1`. The first coin is the start of the share.

* `isFreshNoise_coinDraw`: the coins are a fresh noise of at most `1`.

`Plain` builds a run of the model on them.
-/

@[expose] public section

namespace Transformer.TwoBases.AdaptiveStandstill

open MeasureTheory ProbabilityTheory

/-- A fair coin for each window, all independent. -/
noncomputable def allCoins : Measure (ℕ → Bool) := Measure.infinitePi fun _ => coin

instance : IsProbabilityMeasure allCoins := by
  unfold allCoins
  infer_instance

/-- The coin of a place, as `1` or `-1`. -/
def coinSide (place : ℕ) (faces : ℕ → Bool) : ℝ := side (faces place)

lemma stronglyMeasurable_coinSide (place : ℕ) : StronglyMeasurable (coinSide place) :=
  ((measurable_of_countable side).comp (measurable_pi_apply place)).stronglyMeasurable

/-- What is known after the first coins. -/
def coinsSeen : Filtration ℕ (MeasurableSpace.pi : MeasurableSpace (ℕ → Bool)) :=
  Filtration.natural coinSide stronglyMeasurable_coinSide

/-- The draw of a window: its coin. The coin `0` is left for the start. -/
def coinDraw (window : ℕ) : (ℕ → Bool) → ℝ := coinSide (window + 1)

lemma integral_allCoins (place : ℕ) (function : Bool → ℝ) :
    ∫ faces, function (faces place) ∂allCoins = (function true + function false) / 2 := by
  have law := (measurePreserving_eval_infinitePi (fun _ : ℕ => coin) place).map_eq
  rw [← integral_coin function, ← law]
  exact (integral_map (measurable_pi_apply place).aemeasurable
    (measurable_of_countable function).aestronglyMeasurable).symm

/-- **The coins are a fresh noise** of at most `1`. -/
theorem isFreshNoise_coinDraw : IsFreshNoise allCoins coinsSeen 1 coinDraw := by
  have square : ∀ window faces, coinDraw window faces ^ 2 = 1 := fun window faces => by
    rw [coinDraw, coinSide]
    cases faces (window + 1) <;> norm_num [side]
  have independent : iIndepFun coinSide allCoins :=
    iIndepFun_infinitePi (X := fun _ face => side face) fun _ => measurable_of_countable side
  refine ⟨fun window => ?_, fun window faces => ?_, fun window => ?_, fun window => ?_⟩
  · exact Filtration.stronglyAdapted_natural stronglyMeasurable_coinSide (window + 1)
  · exact abs_le_of_sq_le_sq (by rw [square, one_pow]) zero_le_one
  · refine (independent.condExp_natural_ae_eq_of_lt stronglyMeasurable_coinSide
      window.lt_succ_self).trans (.of_forall fun faces => ?_)
    have mean := integral_allCoins (window + 1) side
    norm_num [side] at mean
    exact mean
  · simp only [square]
    exact (condExp_const (coinsSeen.le window) (1 : ℝ)).eventuallyEq

end Transformer.TwoBases.AdaptiveStandstill
