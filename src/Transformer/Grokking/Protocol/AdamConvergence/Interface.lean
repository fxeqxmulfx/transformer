module

public import Mathlib.Analysis.Calculus.Gradient.Basic
public import Mathlib.Analysis.InnerProductSpace.PiL2
public import Transformer.Grokking.Protocol.AdamConvergence.Memory
public import Transformer.Grokking.Protocol.AdamConvergence.NormalizedSlope

/-!
# The objects of the convergence proof of full-batch AdamW

Source: openai/grok at 3d64b1d8, `grok/training.py`, `CustomAdamW.step`;
`experiments/grok_division/PROTOCOL.md`, *The optimizer*; `review/flat_spectrum.md`, items WD13
and WD17. Every update of `adamRun` sees the gradient of one loss (`lossField`), and
`adamPath` is the sequence of parameters in Euclidean space.

The Lyapunov function is `penalizedLoss = loss + ε Σ h` for the penalty `h` of item WD17. On the
open box `decay · |x i| < 1` (`decayBox`) its gradient is `penalizedGradient`, with the
coordinates `g i + ε h'(x i)` (`hasGradientAt_penalizedLoss`), and it vanishes exactly at the
points `decay · x i = -g i / (|g i| + ε)` that a limit of AdamW must be
(`penalizedGradient_eq_zero_iff`).

The update moves a coordinate by `-rate · (decay · x i + adamDirection i)`, where
`adamDirection` is the corrected first moment divided by the root of the corrected second
moment plus `ε` (`adamPath_succ_apply`). It differs from the normalized gradient because the
moments remember earlier gradients. What they remember is measured by `geometricMemory`: the
sum of the past steps weighted by `ratio ^ age` (`geometricMemory_eq_sum`). Nothing here says that a
run converges.
-/

@[expose] public section

namespace Transformer.Grokking.Protocol.AdamConvergence

open Transformer.Grokking.FlatSpectrum.Training

variable {ι : Type*} [Fintype ι]

/-- The gradient of the loss as the field of `adamRun`: the full batch. -/
noncomputable def lossField (loss : EuclideanSpace ℝ ι → ℝ) : (ι → ℝ) → ι → ℝ :=
  fun point coordinate => gradient loss (WithLp.toLp 2 point) coordinate

/-- The parameters of the AdamW run on the full batch, as points of Euclidean space. -/
noncomputable def adamPath (hyper : Hyper) (loss : EuclideanSpace ℝ ι → ℝ) (start : ι → ℝ)
    (step : ℕ) : EuclideanSpace ℝ ι :=
  WithLp.toLp 2 (adamRun hyper (fun _ => lossField loss) start step).params

/-- The direction of update `step` without the decay: the corrected first moment over the root of
the corrected second moment plus `ε`, in the moments after the update. -/
noncomputable def adamDirection (hyper : Hyper) (loss : EuclideanSpace ℝ ι → ℝ) (start : ι → ℝ)
    (step : ℕ) (coordinate : ι) : ℝ :=
  (adamRun hyper (fun _ => lossField loss) start step).first coordinate / (1 - hyper.beta1 ^ step) /
    (√((adamRun hyper (fun _ => lossField loss) start step).second coordinate) /
      √(1 - hyper.beta2 ^ step) + hyper.eps)

/-- The ratio of the memory of both moments: `max β₁ √β₂`. -/
noncomputable def momentMemoryRatio (beta1 beta2 : ℝ) : ℝ := max beta1 √beta2

/-- The open box `decay · |x i| < 1` in which every limit of AdamW lies. -/
def decayBox (ι : Type*) (decay : ℝ) : Set (EuclideanSpace ℝ ι) :=
  {point | ∀ coordinate, decay * |point coordinate| < 1}

/-- The closed box `|x i| ≤ radius`. -/
def closedBox (ι : Type*) (radius : ℝ) : Set (EuclideanSpace ℝ ι) :=
  {point | ∀ coordinate, |point coordinate| ≤ radius}

/-- **The Lyapunov function of AdamW**: `loss + ε Σ h` with the penalty of item WD17. -/
noncomputable def penalizedLoss (loss : EuclideanSpace ℝ ι → ℝ) (eps decay : ℝ)
    (point : EuclideanSpace ℝ ι) : ℝ :=
  loss point + eps * ∑ coordinate, adamPenalty decay (point coordinate)

/-- The gradient of the Lyapunov function in the box, with the coordinates `g i + ε h'(x i)`. -/
noncomputable def penalizedGradient (loss : EuclideanSpace ℝ ι → ℝ) (eps decay : ℝ)
    (point : EuclideanSpace ℝ ι) : EuclideanSpace ℝ ι :=
  WithLp.toLp 2 fun coordinate =>
    gradient loss point coordinate + eps * penaltySlope decay (point coordinate)

/-- **An update of AdamW**, in the direction that both moments give. -/
theorem adamPath_succ_apply (hyper : Hyper) (loss : EuclideanSpace ℝ ι → ℝ) (start : ι → ℝ)
    (step : ℕ) (coordinate : ι) :
    adamPath hyper loss start (step + 1) coordinate = adamPath hyper loss start step coordinate -
      hyper.rateAt (step + 1) * (hyper.decay * adamPath hyper loss start step coordinate +
        adamDirection hyper loss start (step + 1) coordinate) := by
  simp only [adamPath, adamDirection, adamRun_succ_params]
  ring

/-- **The gradient of the Lyapunov function** (item WD17), inside the box. -/
theorem hasGradientAt_penalizedLoss {loss : EuclideanSpace ℝ ι → ℝ} {eps decay : ℝ}
    (decay_pos : 0 < decay) {point : EuclideanSpace ℝ ι} (smooth : DifferentiableAt ℝ loss point)
    (inside : point ∈ decayBox ι decay) :
    HasGradientAt (penalizedLoss loss eps decay) (penalizedGradient loss eps decay point)
      point := by
  have penalty : HasFDerivAt (fun nearby : EuclideanSpace ℝ ι =>
      ∑ coordinate, adamPenalty decay (nearby coordinate))
      (∑ coordinate, penaltySlope decay (point coordinate) •
        (EuclideanSpace.proj coordinate : EuclideanSpace ℝ ι →L[ℝ] ℝ)) point :=
    HasFDerivAt.fun_sum fun coordinate _ =>
      HasDerivAt.comp_hasFDerivAt (f := fun nearby : EuclideanSpace ℝ ι => nearby coordinate) point
        (hasDerivAt_adamPenalty decay_pos (inside coordinate))
        (EuclideanSpace.proj coordinate : EuclideanSpace ℝ ι →L[ℝ] ℝ).hasFDerivAt
  rw [hasGradientAt_iff_hasFDerivAt]
  refine (smooth.hasGradientAt.hasFDerivAt.add (penalty.const_mul eps)).congr_fderiv ?_
  ext direction
  simp only [_root_.add_apply, _root_.smul_apply, FunLike.coe_sum, Finset.sum_apply,
    InnerProductSpace.toDual_apply_apply, PiLp.inner_apply, PiLp.proj_apply, smul_eq_mul,
    RCLike.inner_apply, conj_trivial, penalizedGradient, Finset.mul_sum,
    ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun coordinate _ => by ring

/-- **The critical points of the Lyapunov function are the possible limits of AdamW** (items WD13
and WD17), in the box. -/
theorem penalizedGradient_eq_zero_iff {loss : EuclideanSpace ℝ ι → ℝ} {eps decay : ℝ}
    (eps_pos : 0 < eps) (decay_pos : 0 < decay) {point : EuclideanSpace ℝ ι}
    (inside : point ∈ decayBox ι decay) :
    penalizedGradient loss eps decay point = 0 ↔ ∀ coordinate, decay * point coordinate =
      -(gradient loss point coordinate / (|gradient loss point coordinate| + eps)) := by
  rw [PiLp.ext_iff]
  refine forall_congr' fun coordinate => ?_
  rw [decay_mul_eq_iff decay_pos eps_pos]
  exact ⟨fun critical => ⟨inside coordinate, critical⟩, And.right⟩

/-! The witnesses: the loss `0` on two coordinates, whose Lyapunov function is `ε Σ h` with the one
critical point `0`. -/

example := adamPath_succ_apply (Hyper.source 1) (0 : EuclideanSpace ℝ (Fin 2) → ℝ) 0 3 1

example := hasGradientAt_penalizedLoss (loss := (0 : EuclideanSpace ℝ (Fin 2) → ℝ)) (eps := 1)
  (decay := 1) (point := 0) one_pos (differentiableAt_const 0) fun _ => by simp

example := penalizedGradient_eq_zero_iff (loss := (0 : EuclideanSpace ℝ (Fin 2) → ℝ)) (eps := 1)
  (decay := 1) (point := 0) one_pos one_pos fun _ => by simp

end Transformer.Grokking.Protocol.AdamConvergence
