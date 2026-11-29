module

public import Transformer.Rotate90.Defs

/-!
# Residual contributions for the Rotate90 ReLU stack

Source: `experiments/rotate90_analytic/README.md`, “RMSNorm sweep at a selected
depth”, and the stack kernel in `src/stacks/program.rs` in that experiment.
Mask 28 uses RMSNorm on the FFN input, on the skip and before ReLU in every
block. Mask 92 also applies final RMSNorm. The stack below uses the same
equations in real arithmetic, with the raw rotated sum supplied as its input.

Each FFN contribution reaches the output multiplied by the subsequent skip
gains, computed with positive epsilon on the actual trajectory. The pre-ReLU
norm separately bounds the sum of squared local writes.
-/

@[expose] public section

open scoped BigOperators

namespace Transformer.Rotate90.Scale

open Landscape.Neural

variable {C : Type*}

/-- The scalar used by the skip RMSNorm in the depth sweep. -/
noncomputable def skipGain [Fintype C] (eps : ℝ) (x : C → ℝ) : ℝ :=
  (Real.sqrt (eps + meanSquare x))⁻¹

/-- The mask-28 branch includes the two norms and the actual ReLU. -/
noncomputable def branch [Fintype C] (eps : ℝ) (A : C → C → ℝ) (x : C → ℝ) :
    C → ℝ :=
  fun i => max 0 (rmsNorm eps (dense A (rmsNorm eps x)) i)

/-- One residual update from the depth sweep at a chosen FFN multiplier. -/
noncomputable def block [Fintype C] (eps gain : ℝ)
    (A : C → C → ℝ) (x : C → ℝ) : C → ℝ :=
  fun i => rmsNorm eps x i + gain * branch eps A x i

/-- Mask 28's state before tied scoring. Mask 92 normalizes this state once more. -/
noncomputable def stack [Fintype C] (eps gain : ℝ)
    (layers : List (C → C → ℝ)) (x : C → ℝ) : C → ℝ :=
  layers.foldl (fun v A => block eps gain A v) x

/-- Record each skip multiplier and unscaled FFN on the same forward trajectory. -/
noncomputable def trace [Fintype C] (eps gain : ℝ) :
    List (C → C → ℝ) → (C → ℝ) → List (ℝ × (C → ℝ))
  | [], _ => []
  | A :: layers, x =>
      (skipGain eps x, branch eps A x) :: trace eps gain layers (block eps gain A x)

/-- A signal on the pure skip path is multiplied by every skip in the trace. -/
noncomputable def skipProduct (steps : List (ℝ × (C → ℝ))) : ℝ :=
  (steps.map Prod.fst).prod

/-- In the depth sweep each branch contribution is multiplied by every later skip. -/
noncomputable def contributions : List (ℝ × (C → ℝ)) → List (C → ℝ)
  | [] => []
  | (_, b) :: steps => (fun i => skipProduct steps * b i) :: contributions steps

/-- Sum the propagated contributions before the global FFN multiplier is applied. -/
noncomputable def response (steps : List (ℝ × (C → ℝ))) : C → ℝ :=
  fun j => ∑ i : Fin (contributions steps).length, (contributions steps).get i j

private theorem response_cons (s : ℝ) (b : C → ℝ) (steps : List (ℝ × (C → ℝ))) :
    response ((s, b) :: steps) = fun i => skipProduct steps * b i + response steps i := by
  funext i
  change (∑ k : Fin ((contributions steps).length + 1),
    ((fun j => skipProduct steps * b j) :: contributions steps).get k i) = _
  rw [Fin.sum_univ_succ]
  rfl

private theorem norm_eq_skipGain [Fintype C] (eps : ℝ) (x : C → ℝ) (i : C) :
    rmsNorm eps x i = skipGain eps x * x i := by
  rw [rmsNorm, skipGain, div_eq_mul_inv, mul_comm]

/-- Exact decomposition of the real mask-28 state at every finite depth, for the
realized skip multipliers and FFN outputs from the depth sweep. -/
theorem stack_eq_skip_add_response [Fintype C] (eps gain : ℝ)
    (layers : List (C → C → ℝ)) (x : C → ℝ) :
    stack eps gain layers x = fun i =>
      skipProduct (trace eps gain layers x) * x i + gain * response (trace eps gain layers x) i := by
  induction layers generalizing x with
  | nil =>
      funext i
      have hzero : response ([] : List (ℝ × (C → ℝ))) i = 0 := by
        change (∑ j : Fin 0, (contributions ([] : List (ℝ × (C → ℝ)))).get j i) = 0
        simp
      simp [stack, trace, skipProduct, hzero]
  | cons A layers ih =>
      funext i
      change stack eps gain layers (block eps gain A x) i = _
      rw [congrFun (ih (block eps gain A x)) i]
      simp only [trace, response_cons, skipProduct, List.map_cons, List.prod_cons,
        block, norm_eq_skipGain]
      ring

/-- Final RMSNorm in the mask-92 readout multiplies both paths by the same
additional factor at the actual final hidden state. -/
theorem finalNorm_eq_skip_add_response [Fintype C] (eps gain : ℝ)
    (layers : List (C → C → ℝ)) (x : C → ℝ) :
    rmsNorm eps (stack eps gain layers x) = fun i =>
      let finalGain := skipGain eps (stack eps gain layers x)
      finalGain * skipProduct (trace eps gain layers x) * x i +
        gain * (finalGain * response (trace eps gain layers x) i) := by
  funext i
  rw [norm_eq_skipGain, congrFun (stack_eq_skip_add_response eps gain layers x) i]
  ring

/-- Pre-ReLU RMSNorm bounds the mean square of a mask-28 or mask-92 branch
by one for any weights and input. Positive epsilon is retained. -/
theorem branch_meanSquare_le_one [Fintype C] {eps : ℝ} (heps : 0 < eps)
    (A : C → C → ℝ) (x : C → ℝ) : meanSquare (branch eps A x) ≤ 1 := by
  let z := dense A (rmsNorm eps x)
  let y := rmsNorm eps z
  have hnorm : meanSquare y ≤ 1 := by
    have hpos := rmsNorm_radicand_pos heps z
    change meanSquare (rmsNorm eps z) ≤ 1
    rw [show rmsNorm eps z = (fun i => skipGain eps z * z i) from
      funext (norm_eq_skipGain eps z), Rotate90.meanSquare_mul, skipGain, inv_pow,
      Real.sq_sqrt hpos.le, mul_comm, ← div_eq_mul_inv]
    apply (div_le_iff₀ hpos).2
    linarith
  calc
    meanSquare (branch eps A x) = meanSquare (fun i => max 0 (y i)) := rfl
    _ ≤ meanSquare y := by
      unfold meanSquare
      apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
      apply Finset.sum_le_sum
      intro i _
      change (max 0 (y i)) ^ 2 ≤ y i ^ 2
      by_cases hi : 0 ≤ y i
      · rw [max_eq_right hi]
      · rw [max_eq_left (le_of_not_ge hi), zero_pow (by decide)]
        exact sq_nonneg _
    _ ≤ 1 := hnorm

/-- At a single block the squared size of the write is measured relative to
the actual normalized skip state of the depth sweep. -/
theorem block_write_meanSquare [Fintype C] (eps gain : ℝ)
    (A : C → C → ℝ) (x : C → ℝ) :
    meanSquare (fun i => block eps gain A x i - rmsNorm eps x i) =
      gain ^ 2 * meanSquare (branch eps A x) := by
  have hw : (fun i => block eps gain A x i - rmsNorm eps x i) =
      (fun i => gain * branch eps A x i) := by
    funext i
    unfold block
    ring
  rw [hw, Rotate90.meanSquare_mul]

/-- Sum of the mean-square local FFN writes along a trace, at the given gain. -/
noncomputable def localWriteEnergy [Fintype C] (gain : ℝ)
    (steps : List (ℝ × (C → ℝ))) : ℝ :=
  gain ^ 2 * (steps.map (fun step => meanSquare step.2)).sum

/-- The total squared local write is at most depth times gain squared. This
bound for the actual depth-sweep stack requires no decorrelation assumption. -/
theorem localWriteEnergy_le [Fintype C] {eps : ℝ} (heps : 0 < eps) (gain : ℝ)
    (layers : List (C → C → ℝ)) (x : C → ℝ) :
    localWriteEnergy gain (trace eps gain layers x) ≤ gain ^ 2 * (layers.length : ℝ) := by
  unfold localWriteEnergy
  apply mul_le_mul_of_nonneg_left _ (sq_nonneg gain)
  induction layers generalizing x with
  | nil => simp [trace]
  | cons A layers ih =>
      simp only [trace, List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add,
        Nat.cast_one]
      linarith [branch_meanSquare_le_one heps A x, ih (block eps gain A x)]

/-- The experiment's multiplier `1/sqrt(2*L)` holds the sum of squared
local writes below one half at every positive finite depth. -/
theorem localWriteEnergy_standard_le [Fintype C] {eps : ℝ} (heps : 0 < eps)
    (layers : List (C → C → ℝ)) (x : C → ℝ) (hdepth : 0 < layers.length) :
    let gain := 1 / Real.sqrt (2 * (layers.length : ℝ))
    localWriteEnergy gain (trace eps gain layers x) ≤ 1 / 2 := by
  have hl : 0 < (layers.length : ℝ) := by exact_mod_cast hdepth
  calc
    _ ≤ (1 / Real.sqrt (2 * (layers.length : ℝ))) ^ 2 * (layers.length : ℝ) :=
      localWriteEnergy_le heps _ layers x
    _ = 1 / 2 := by
      rw [div_pow, Real.sq_sqrt (by positivity)]
      field_simp [hl.ne']

example : meanSquare (branch (1 / 100000) (fun _ _ : Fin 2 => 1) (fun _ => 1)) ≤ 1 :=
  branch_meanSquare_le_one (by norm_num) _ _

example : localWriteEnergy 2
    (trace 1 2 [fun _ _ : Fin 2 => 1, fun _ _ => 2] (fun _ => 1)) ≤ 2 ^ 2 * 2 :=
  localWriteEnergy_le (by norm_num) _ _ _

example :
    let layers : List (Fin 2 → Fin 2 → ℝ) := [fun _ _ => 1, fun _ _ => 2]
    let gain := 1 / Real.sqrt (2 * (layers.length : ℝ))
    localWriteEnergy gain (trace 1 gain layers (fun _ => 1)) ≤ 1 / 2 :=
  localWriteEnergy_standard_le (by norm_num) _ _ (by decide)

end Transformer.Rotate90.Scale
