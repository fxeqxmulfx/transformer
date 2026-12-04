module

public import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic

/-!
# Interpolating between two NVFP4 group scales

An alternative to Quartet II (arXiv:2601.22813v2, §3.3, Algorithm 1).
Choose two scales for a group before drawing its uniform coin. At either
scale an entry has two possible FP4 codes. Each pair of scaled codes, one
from either scale, gives a mean over the scale choice. Interpolate between
two such means bracketing the entry. Individual scale branches may round
with bias even though the full draw has the exact target mean.

The four fields below are dequantized values. The identities hold for any
such values, including coincident endpoints. The native search supplies
E2M1 codes times E4M3 scales and the common tensor scale.
-/

@[expose] public section

open MeasureTheory Set

namespace Transformer.Quartet

/-- Dequantized endpoints for two possible scales of the same group. -/
structure ScaleMixtureCell where
  leftLo : ℝ
  leftHi : ℝ
  rightLo : ℝ
  rightHi : ℝ

namespace ScaleMixtureCell

variable (c : ScaleMixtureCell)

/-- Mean over the two scales, with probability `w` of using the first. -/
def blend (w a b : ℝ) : ℝ := w * a + (1 - w) * b

def lowMean (w : ℝ) : ℝ := blend w c.leftLo c.rightLo
def highMean (w : ℝ) : ℝ := blend w c.leftHi c.rightHi

/-- Probability of selecting the high endpoint in each branch. At coincident
means the target must equal both, and Lean's real division gives probability zero. -/
noncomputable def fraction (w x : ℝ) : ℝ := (x - c.lowMean w) / (c.highMean w - c.lowMean w)

/-- The coin interval is split first at the scale probability and then once
within each branch. The split at `w` is common to all entries of a group. -/
noncomputable def draw (w x u : ℝ) : ℝ :=
  let p := c.fraction w x
  if u < w * p then c.leftHi else if u < w then c.leftLo else
    if u < w + (1 - w) * p then c.rightHi else c.rightLo

private theorem fraction_spec {w x : ℝ} (hx : x ∈ Icc (c.lowMean w) (c.highMean w)) :
    c.fraction w x ∈ Icc 0 1 ∧
      (1 - c.fraction w x) * c.lowMean w + c.fraction w x * c.highMean w = x := by
  obtain ⟨hl, hh⟩ := hx
  rcases eq_or_lt_of_le (hl.trans hh) with he | he
  · have heq := le_antisymm hl (he ▸ hh)
    simpa [fraction, he] using he.symm.trans heq
  · have hd := sub_pos.mpr he
    refine ⟨⟨div_nonneg (sub_nonneg.mpr hl) hd.le, (div_le_one hd).2 (by linarith)⟩, ?_⟩
    have h := div_mul_cancel₀ (x - c.lowMean w) hd.ne'
    unfold fraction
    linarith only [h]

/-- Integrability of any observable of a single entry follows from its four
possible values. This covers both the mean and squared error in §3.1. -/
theorem integrable_observe_draw (w x : ℝ) (f : ℝ → ℝ) (μ : Measure ℝ) [IsFiniteMeasure μ] :
    Integrable (fun u => f (c.draw w x u)) μ := by
  let step (a : ℝ) (v : ℝ) (g : ℝ → ℝ) := fun u => if u < a then v else g u
  have hs (a v : ℝ) (g : ℝ → ℝ) (hg : Integrable g μ) : Integrable (step a v g) μ :=
    Integrable.piecewise (s := Iio a) measurableSet_Iio.nullMeasurableSet
      (integrable_const v).integrableOn hg.integrableOn
  simp only [draw, apply_ite f]
  exact hs _ _ _ (hs _ _ _ (hs _ _ _ (integrable_const _)))

private theorem integral_const_on_Ico {g : ℝ → ℝ} {a b v : ℝ}
    (hab : a ≤ b) (hg : EqOn g (fun _ => v) (Ico a b)) :
    ∫ u in a..b, g u = (b - a) * v := by
  rw [intervalIntegral.integral_of_le hab, ← integral_Ico_eq_integral_Ioc,
    setIntegral_congr_fun measurableSet_Ico hg, setIntegral_const, Real.volume_real_Ico,
    max_eq_left (sub_nonneg.mpr hab), smul_eq_mul]

/-- Four-bin expectation for one uniform draw. Applies to any observable
of the emitted entry, in particular squared rounding error (Quartet II, Table 1). -/
theorem integral_observe_draw {w x : ℝ} (hw : w ∈ Icc 0 1)
    (hx : x ∈ Icc (c.lowMean w) (c.highMean w)) (f : ℝ → ℝ) :
    ∫ u in (0 : ℝ)..1, f (c.draw w x u) =
      (1 - c.fraction w x) * blend w (f c.leftLo) (f c.rightLo) +
      c.fraction w x * blend w (f c.leftHi) (f c.rightHi) := by
  let p := c.fraction w x
  let a := w * p
  let b := w + (1-w)*p
  let g := fun u => f (c.draw w x u)
  obtain ⟨hp, -⟩ := c.fraction_spec hx
  have ha : 0 ≤ a := mul_nonneg hw.1 hp.1
  have haw : a ≤ w := mul_le_of_le_one_right hw.1 hp.2
  have hwb : w ≤ b := le_add_of_nonneg_right (mul_nonneg (sub_nonneg.mpr hw.2) hp.1)
  have hb : b ≤ 1 := by
    have h := mul_le_of_le_one_right (sub_nonneg.mpr hw.2) hp.2
    dsimp [b,p]; linarith
  have hi (l r : ℝ) : IntervalIntegrable g volume l r := by
    apply intervalIntegrable_iff.mpr
    let : IsFiniteMeasure (volume.restrict (uIoc l r)) :=
      ⟨by rw [Measure.restrict_apply_univ]; unfold uIoc; rw [Real.volume_Ioc]; exact ENNReal.ofReal_lt_top⟩
    exact c.integrable_observe_draw w x f _
  have h₁ : EqOn g (fun _ => f c.leftHi) (Ico 0 a) := fun u hu => by
    simp [g, draw, show u < w * c.fraction w x from hu.2]
  have h₂ : EqOn g (fun _ => f c.leftLo) (Ico a w) := fun u hu => by
    simp [g,draw,show ¬ u < w * c.fraction w x from not_lt.mpr hu.1, hu.2]
  have h₃ : EqOn g (fun _ => f c.rightHi) (Ico w b) := fun u hu => by
    simp [g,draw,show ¬ u < w * c.fraction w x from not_lt.mpr (haw.trans hu.1),
      not_lt.mpr hu.1,show u < w + (1-w)*c.fraction w x from hu.2]
  have h₄ : EqOn g (fun _ => f c.rightLo) (Ico b 1) := fun u hu => by
    simp [g,draw,show ¬ u < w * c.fraction w x from not_lt.mpr ((haw.trans hwb).trans hu.1),
      not_lt.mpr (hwb.trans hu.1),show ¬ u < w + (1-w)*c.fraction w x from not_lt.mpr hu.1]
  change (∫ u in (0:ℝ)..1, g u) = _
  rw [← intervalIntegral.integral_add_adjacent_intervals (hi 0 b) (hi b 1),
    ← intervalIntegral.integral_add_adjacent_intervals (hi 0 w) (hi w b),
    ← intervalIntegral.integral_add_adjacent_intervals (hi 0 a) (hi a w),
    integral_const_on_Ico ha h₁, integral_const_on_Ico haw h₂,
    integral_const_on_Ico hwb h₃, integral_const_on_Ico hb h₄]
  dsimp [a,b,p,blend]
  ring

/-- Exact coordinate mean of the two-scale alternative to §3.3, Algorithm 1. -/
theorem integral_draw {w x : ℝ} (hw : w ∈ Icc 0 1)
    (hx : x ∈ Icc (c.lowMean w) (c.highMean w)) :
    ∫ u in (0 : ℝ)..1, c.draw w x u = x :=
  (c.integral_observe_draw hw hx id).trans (c.fraction_spec hx).2

/-- The exact Table 1 squared-error objective used to select scales before
the draw. It adds interpolation error to the two within-node variances. -/
theorem integral_draw_sq_error {w x : ℝ} (hw : w ∈ Icc 0 1)
    (hx : x ∈ Icc (c.lowMean w) (c.highMean w)) :
    (∫ u in (0 : ℝ)..1, (c.draw w x u - x) ^ 2) =
      (x - c.lowMean w) * (c.highMean w - x) +
      (1 - c.fraction w x) * (w * (1 - w) * (c.leftLo - c.rightLo) ^ 2) +
      c.fraction w x * (w * (1 - w) * (c.leftHi - c.rightHi) ^ 2) := by
  rw [c.integral_observe_draw hw hx (fun v => (v - x) ^ 2)]
  obtain ⟨-, hm⟩ := c.fraction_spec hx
  generalize c.fraction w x = p at hm ⊢
  rw [← hm]
  unfold lowMean highMean blend
  ring

/-- A strict-interior target with genuinely different scales 1 and 1.5. -/
example :
    let c : ScaleMixtureCell := ⟨1,2,1.5,1.5⟩
    (1/2 : ℝ) ∈ Icc 0 1 ∧ (1.5 : ℝ) ∈ Icc (c.lowMean (1/2)) (c.highMean (1/2)) := by
  norm_num [lowMean,highMean,blend,mem_Icc]

/-- A numerical §3.1 example with tensor scale 1. Both scale branches emit
FP4 code 1. The E4M3 scales 1 and 9/8 bracket 17/16 with MSE 1/256. -/
example :
    let c : ScaleMixtureCell := ⟨1, 1, 9/8, 9/8⟩
    (∫ u in (0 : ℝ)..1, (c.draw (1/2) (17/16) u - 17/16) ^ 2) = 1/256 := by
  dsimp only
  rw [integral_draw_sq_error _ (by norm_num [mem_Icc])
    (by norm_num [lowMean, highMean, blend, mem_Icc])]
  norm_num [fraction, lowMean, highMean, blend]

end ScaleMixtureCell
end Transformer.Quartet
