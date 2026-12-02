module

public import Transformer.Rotate90.CapriMicro.CapriNorm
public import Transformer.Rotate90.SiLU.FirstHit

/-!
# Strict margins at zero and one Capri block

Source: `review/flat_spectrum.md`, *From the joint code to Capri Micro*, stage 2.
The zero-block control uses addition mod four. The one-block conjecture uses
the exact mask-675 model and the vocabulary of the mod-97 division stress test.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Landscape.Neural Scale
open CapriMini (epsilon residualGain)

/-- Every correct logit exceeds every competing logit by at least `margin`. -/
def HasMargin {K : Type*} (label : K → K → K) (logits : K → K → K → ℝ)
    (margin : ℝ) : Prop :=
  ∀ a b q, q ≠ label a b → margin ≤ logits a b (label a b) - logits a b q

/-- **Additive scores cannot strictly classify mod-four addition.** If every score is a
row term plus a column term, the cells labelled `0` and the cells labelled `1` are two
perfect matchings. On both, the sum of the contrast between classes `0` and `1` is the sum
of all row terms plus the sum of all column terms. A positive margin would make the first
sum positive and the second negative. -/
theorem not_hasMargin_of_additive (L : Fin 4 → Fin 4 → Fin 4 → ℝ) (f g : Fin 4 → Fin 4 → ℝ)
    (hL : ∀ a b q, L a b q = f a q + g b q) {margin : ℝ} (hpos : 0 < margin) :
    ¬ HasMargin (fun a b : Fin 4 => a + b) L margin := by
  intro h
  have e1 : margin ≤ L 0 0 0 - L 0 0 1 := h 0 0 1 (by decide)
  have e2 : margin ≤ L 1 3 0 - L 1 3 1 := h 1 3 1 (by decide)
  have e3 : margin ≤ L 2 2 0 - L 2 2 1 := h 2 2 1 (by decide)
  have e4 : margin ≤ L 3 1 0 - L 3 1 1 := h 3 1 1 (by decide)
  have e5 : margin ≤ L 0 1 1 - L 0 1 0 := h 0 1 0 (by decide)
  have e6 : margin ≤ L 1 0 1 - L 1 0 0 := h 1 0 0 (by decide)
  have e7 : margin ≤ L 2 3 1 - L 2 3 0 := h 2 3 0 (by decide)
  have e8 : margin ≤ L 3 2 1 - L 3 2 0 := h 3 2 0 (by decide)
  simp only [hL] at e1 e2 e3 e4 e5 e6 e7 e8
  linarith

/-- The product of the row and the class is additive with a zero column term, and the
theorem rules out every positive margin for it. -/
example : ¬ HasMargin (fun a b : Fin 4 => a + b)
    (fun a _ q => (a.val : ℝ) * q.val) 1 :=
  not_hasMargin_of_additive _ (fun a q => (a.val : ℝ) * q.val) 0 (fun _ _ _ => by simp) one_pos

/-- With no blocks, the tied input `r_a + J r_b` meets the normalized row `r_q`
in a row term plus a column term. -/
theorem zeroBlock_logits {pairs : ℕ+} (embedding : Fin 4 → Channel pairs → ℝ) (a b q : Fin 4) :
    projectedLogits epsilon (residualGain 1) firstTwelveSites
        ([] : List (ProjectedLayer (Channel pairs) (Fin 1))) embedding a b q =
      (∑ i, rmsNorm epsilon (embedding a) i * rmsNorm epsilon (embedding q) i) +
        ∑ i, rotate90 (rmsNorm epsilon (embedding b)) i * rmsNorm epsilon (embedding q) i := by
  simp [projectedLogits, projectedLastState, firstTwelveSites, firstElevenSites, firstTenSites,
    firstNineSites, firstEightSites, firstSevenSites, firstSixSites, normAt, tiedReadout,
    tiedInput, add_mul, Finset.sum_add_distrib]

/-- **Zero-block Capri cannot strictly classify mod-four addition**
(`review/flat_spectrum.md`, stage 2). The two matching slices of any distinct
labels give equal sums of their score contrasts for additive logits. -/
theorem zeroBlock_modFour_noPositiveMargin {pairs : ℕ+}
    (embedding : Fin 4 → Channel pairs → ℝ) :
    ¬ ∃ margin > 0, HasMargin (fun a b : Fin 4 => a + b)
      (projectedLogits epsilon (residualGain 1) firstTwelveSites
        ([] : List (ProjectedLayer (Channel pairs) (Fin 1))) embedding) margin := by
  rintro ⟨margin, hpos, h⟩
  exact not_hasMargin_of_additive _ _ _ (zeroBlock_logits embedding) hpos h

/-- **One exact mask-675 block can strictly classify division modulo 97**
(`review/flat_spectrum.md`, stage 2, and the `arithmetic-div` stress case).
The width is 128 and the FFN width is 512. A single positive margin covers
all numerators, all nonzero denominators, and all competing classes. -/
theorem oneBlock_division97_positiveMargin :
    ∃ (w : Weights 64 512 1) (margin : ℝ), 0 < margin ∧
      ∀ (a b : Token), b ≠ 0 →
        ∀ q : Token, q ≠ SiLU.quotient (a, b) →
          margin ≤ CapriNorm.logits w a b (SiLU.quotient (a, b)) - CapriNorm.logits w a b q := by
  sorry

/-- A two-channel embedding in the zero-block experiment has no positive margin. -/
example : ¬ ∃ margin > 0, HasMargin (fun a b : Fin 4 => a + b)
    (projectedLogits epsilon (residualGain 1) firstTwelveSites
      ([] : List (ProjectedLayer (Channel 1) (Fin 1)))
      (fun q i => if i.2 = 0 then (q.val : ℝ) else 1)) margin :=
  zeroBlock_modFour_noPositiveMargin _

end Transformer.Rotate90.CapriMicro
