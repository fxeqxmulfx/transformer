module

public import Transformer.CapriMilli.V3.Cap
public import Transformer.Grokking.Protocol.AdamConvergence.RegionNetwork
public import Mathlib.Analysis.InnerProductSpace.PiL2

/-!
# A much wider Capri-Milli at one learning rate: the squares of the decayed weights

The weight decay of `jointLoss` is `decay / 2` times `decayedSquares`: the sum of the squares of the
table and of all matrices. Near a point with small squares they stay small (`decayedSquares_le`).
The other weights, the offsets and the gains, start at `0` and `1` (`abs_undecayedStart_le_one`).

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, which decays the table and the matrices and
not the offsets and the gains.
-/

@[expose] public section

open Transformer.CapriMilli.V3
open Transformer.Grokking.Protocol.AdamConvergence (undecayedStart)

namespace Transformer.CapriMilli.Wide

/-- The sum of the squares of the decayed weights. -/
def decayedSquares {shape : Shape} (weights : Weights shape) : ℝ :=
  ∑ coordinate, if decays coordinate then weights coordinate ^ 2 else 0

theorem decayedSquares_nonneg {shape : Shape} (weights : Weights shape) :
    0 ≤ decayedSquares weights := Finset.sum_nonneg fun _ _ => by
  split_ifs
  exacts [sq_nonneg _, le_rfl]

/-- The decayed squares of a point near another one. -/
theorem decayedSquares_le {shape : Shape} (first second : EuclideanSpace ℝ (Coordinate shape)) :
    decayedSquares (WithLp.ofLp first) ≤
      2 * decayedSquares (WithLp.ofLp second) + 2 * ‖first - second‖ ^ 2 := by
  rw [EuclideanSpace.real_norm_sq_eq, decayedSquares, decayedSquares, Finset.mul_sum,
    Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun coordinate _ => ?_
  rw [PiLp.sub_apply]
  split_ifs
  · nlinarith [sq_nonneg (first coordinate - 2 * second coordinate)]
  · positivity

/-- The offsets and the gains start at `0` and `1`. -/
theorem abs_undecayedStart_le_one {shape : Shape} (coordinate : Coordinate shape) :
    |undecayedStart shape coordinate| ≤ 1 := by
  cases coordinate <;> simp [undecayedStart]

/-! The witness: the zero weights of a shape with `128` channels. -/

example := decayedSquares_nonneg (shape := trainedShape) 0

example := decayedSquares_le (shape := trainedShape) 0 0

end Transformer.CapriMilli.Wide
