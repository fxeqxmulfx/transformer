module

public import Transformer.Rotate90.CapriMicro.CapriNorm

/-!
# Strict margins before and after one Capri block

Source: `review/flat_spectrum.md`, *From the joint code to Capri Micro*, stage 2.
The vocabulary is mod four, with the same shared RMS-normalized rows and
quarter-turn as Capri Micro. The hidden layer uses the exact sites of mask 675.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Landscape.Neural Scale
open CapriMini (epsilon residualGain)

/-- Every correct logit exceeds every competing logit by at least `margin`. -/
def HasMargin {K : Type*} (label : K → K → K) (logits : K → K → K → ℝ)
    (margin : ℝ) : Prop :=
  ∀ a b q, q ≠ label a b → margin ≤ logits a b (label a b) - logits a b q

/-- **Zero-block Capri cannot strictly classify mod-four addition**
(`review/flat_spectrum.md`, stage 2). The two matching slices of any distinct
labels give equal sums of their score contrasts for additive logits. -/
theorem zeroBlock_modFour_noPositiveMargin {pairs : ℕ+}
    (embedding : Fin 4 → Channel pairs → ℝ) :
    ¬ ∃ margin > 0, HasMargin (fun a b : Fin 4 => a + b)
      (projectedLogits epsilon (residualGain 1) firstTwelveSites
        ([] : List (ProjectedLayer (Channel pairs) (Fin 1))) embedding) margin := by
  sorry

/-- **One exact mask-675 block can strictly classify mod-four addition**
(`review/flat_spectrum.md`, stage 2). Five pairs allow one common input
coordinate and four class-specific coordinates. Sixteen ReLU units suffice
for interpolation at the sixteen operand pairs. -/
theorem oneBlock_modFour_positiveMargin :
    ∃ (embedding : Fin 4 → Channel 5 → ℝ) (layer : ProjectedLayer (Channel 5) (Fin 16))
      (margin : ℝ), 0 < margin ∧ HasMargin (fun a b : Fin 4 => a + b)
        (projectedLogits epsilon (residualGain 1) firstTwelveSites [layer] embedding) margin := by
  sorry

/-- A two-channel embedding in the zero-block experiment. -/
example : Fin 4 → Channel 1 → ℝ := fun q i => if i.2 = 0 then q.val else 1

end Transformer.Rotate90.CapriMicro
