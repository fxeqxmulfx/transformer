module

public import Transformer.Rotate90.CapriMicro.BlockTangentError
public import Transformer.Rotate90.CapriMicro.RowRightTangent

/-!
# Coordinate error bounds for the tied mask-675 logits

Sources: the native twelve-step block and `review/flat_spectrum.md`,
*Minibatch AdamW on the same split*. The normalized embedding radius
enters at both operands and again at the tied readout. The rotation of
the second operand permutes its coordinate errors.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro.CapriNorm

open Finset Landscape.Neural Scale
open CapriMini (epsilon residualGain)
open CapriMini.Projected (embedding)

/-- Propagate coordinate errors through the ordered mask-675 blocks. -/
noncomputable def stackRightTangentError {C H : Type*} [Fintype C] [Fintype H] (gain : ℝ) :
    List (ProjectedLayer C H × ProjectedLayer C H) → (C → ℝ) → (C → ℝ) → C → ℝ
  | [], _, ex => ex
  | (w, ew) :: rest, x, ex =>
      stackRightTangentError gain rest (projectedBlock epsilon gain firstTwelveSites w x)
        (blockRightTangentError gain w ew x ex)

private theorem abs_stackRightTangent_sub_le {J C H : Type*} [Fintype C] [Fintype H]
    (gain : ℝ) (l : List J) (w u v ew : J → ProjectedLayer C H)
    (hu : ∀ j ∈ l, ∀ c k, |(u j).up c k - (v j).up c k| ≤ (ew j).up c k)
    (hd : ∀ j ∈ l, ∀ k c, |(u j).down k c - (v j).down k c| ≤ (ew j).down k c)
    (x dx dy ex : C → ℝ) (hx : ∀ i, |dx i - dy i| ≤ ex i) (i : C) :
    |stackRightTangent gain (l.map fun j => (w j, u j)) x dx i -
      stackRightTangent gain (l.map fun j => (w j, v j)) x dy i| ≤
      stackRightTangentError gain (l.map fun j => (w j, ew j)) x ex i := by
  induction l generalizing x dx dy ex with
  | nil => exact hx i
  | cons j l ih =>
    simp only [List.map_cons, stackRightTangent, stackRightTangentError]
    exact ih (fun k hk => hu k (List.mem_cons_of_mem _ hk))
      (fun k hk => hd k (List.mem_cons_of_mem _ hk)) _ _ _ _
      (abs_blockRightTangent_sub_le gain (w j) (u j) (v j) (ew j) x dx dy ex
        (hu j (List.mem_cons_self ..)) (hd j (List.mem_cons_self ..)) hx)

variable {pairs ffnWidth depth : ℕ+}

/-- Error in the tangent of a normalized embedding row. -/
noncomputable def rowsRightTangentError (w ew : Weights pairs ffnWidth depth)
    (q : Token) : Channel pairs → ℝ :=
  rmsTangentError (embedding w q) (embedding ew q)

private theorem abs_rowsRightTangent_sub_le (w u v ew : Weights pairs ffnWidth depth)
    (h : ∀ j, |u j - v j| ≤ ew j) (q : Token) (i : Channel pairs) :
    |rowsRightTangent w u q i - rowsRightTangent w v q i| ≤ rowsRightTangentError w ew q i :=
  abs_rmsTangent_sub_le _ _ _ _ (fun k => h (.inl (q, k))) i

/-- The second operand's rotation exchanges the two error bounds in each pair. -/
noncomputable def tiedInputTangentError (e : Token → Channel pairs → ℝ)
    (a b : Token) (i : Channel pairs) : ℝ :=
  e a i + if i.2 = 0 then e b (i.1, 1) else e b (i.1, 0)

private theorem abs_tiedInput_sub_le (U V E : Token → Channel pairs → ℝ)
    (h : ∀ q i, |U q i - V q i| ≤ E q i) (a b : Token) (i : Channel pairs) :
    |tiedInput U a b i - tiedInput V a b i| ≤ tiedInputTangentError E a b i := by
  unfold tiedInput rotate90 tiedInputTangentError
  split_ifs
  · refine (abs_add_sub_add_le ..).trans (add_le_add (h a i) ?_)
    simpa only [neg_sub_neg, abs_sub_comm (V b (i.1, 1)) (U b (i.1, 1))] using h b (i.1, 1)
  · exact (abs_add_sub_add_le ..).trans (add_le_add (h a i) (h b (i.1, 0)))

/-- Error in the tangent of the hidden residual state. -/
noncomputable def hiddenRightTangentError (w ew : Weights pairs ffnWidth depth)
    (a b : Token) : Channel pairs → ℝ :=
  stackRightTangentError (residualGain depth) (List.ofFn fun j => (layer w j, layer ew j))
    (tiedInput (rows w) a b) (tiedInputTangentError (rowsRightTangentError w ew) a b)

private theorem abs_hiddenRightTangent_sub_le (w u v ew : Weights pairs ffnWidth depth)
    (h : ∀ j, |u j - v j| ≤ ew j) (a b : Token) (i : Channel pairs) :
    |hiddenRightTangent w u a b i - hiddenRightTangent w v a b i| ≤
      hiddenRightTangentError w ew a b i := by
  simp only [hiddenRightTangent, hiddenRightTangentError, List.ofFn_eq_map]
  apply abs_stackRightTangent_sub_le
  · intro j _ c k
    exact h (.inr (j, .inl (c, k)))
  · intro j _ k c
    exact h (.inr (j, .inr (k, c)))
  · exact abs_tiedInput_sub_le _ _ _ (abs_rowsRightTangent_sub_le w u v ew h) a b

/-- The logit tangent radius uses only the base weights and a
coordinatewise radius for the uncertainty in the weight direction. -/
noncomputable def logitRightTangentError (w ew : Weights pairs ffnWidth depth)
    (a b q : Token) : ℝ :=
  denseTangentError (fun i r => rows w r i) (fun i r => rowsRightTangentError w ew r i)
    (hidden w a b) (hiddenRightTangentError w ew a b) q

theorem abs_logitRightTangent_sub_le (w u v ew : Weights pairs ffnWidth depth)
    (h : ∀ j, |u j - v j| ≤ ew j) (a b q : Token) :
    |logitRightTangent w u a b q - logitRightTangent w v a b q| ≤
      logitRightTangentError w ew a b q :=
  abs_denseTangent_sub_le (fun i r => rows w r i) (fun i r => rowsRightTangent w u r i)
    (fun i r => rowsRightTangent w v r i) (fun i r => rowsRightTangentError w ew r i)
    (hidden w a b) (hiddenRightTangent w u a b) (hiddenRightTangent w v a b)
    (hiddenRightTangentError w ew a b) (fun i r => abs_rowsRightTangent_sub_le w u v ew h r i)
    (abs_hiddenRightTangent_sub_le w u v ew h a b) q

/-- The difference between two logits contracts the hidden tangent
against the difference of their normalized readout rows. -/
noncomputable def logitGapRightTangentError (w ew : Weights pairs ffnWidth depth)
    (a b y q : Token) : ℝ :=
  denseTangentError (fun i (_ : Unit) => rows w y i - rows w q i)
    (fun i _ => rowsRightTangentError w ew y i + rowsRightTangentError w ew q i)
    (hidden w a b) (hiddenRightTangentError w ew a b) ()

theorem abs_logitGapRightTangent_sub_le (w u v ew : Weights pairs ffnWidth depth)
    (h : ∀ j, |u j - v j| ≤ ew j) (a b y q : Token) :
    |(logitRightTangent w u a b y - logitRightTangent w u a b q) -
      (logitRightTangent w v a b y - logitRightTangent w v a b q)| ≤
      logitGapRightTangentError w ew a b y q := by
  let A (i : Channel pairs) (_ : Unit) := rows w y i - rows w q i
  let dA (z : Weights pairs ffnWidth depth) (i : Channel pairs) (_ : Unit) :=
    rowsRightTangent w z y i - rowsRightTangent w z q i
  let eA (i : Channel pairs) (_ : Unit) := rowsRightTangentError w ew y i + rowsRightTangentError w ew q i
  have hgap (z : Weights pairs ffnWidth depth) :
      logitRightTangent w z a b y - logitRightTangent w z a b q =
        dense A (hiddenRightTangent w z a b) () + dense (dA z) (hidden w a b) () := by
    simp only [logitRightTangent, tiedReadout, dense, A, dA, mul_sub, sum_sub_distrib]
    abel
  have hA (i : Channel pairs) (j : Unit) : |dA u i j - dA v i j| ≤ eA i j := by
    let a := rowsRightTangent w u y i
    let b := rowsRightTangent w v y i
    let c := rowsRightTangent w u q i
    let d := rowsRightTangent w v q i
    change |(a - c) - (b - d)| ≤ _
    rw [show (a - c) - (b - d) = (a - b) + -(c - d) by ring]
    refine (abs_add_le ..).trans ?_
    rw [abs_neg]
    exact add_le_add (abs_rowsRightTangent_sub_le w u v ew h y i) (abs_rowsRightTangent_sub_le w u v ew h q i)
  rw [hgap u, hgap v]
  exact abs_denseTangent_sub_le A (dA u) (dA v) eA (hidden w a b) _ _ _ hA
    (abs_hiddenRightTangent_sub_le w u v ew h a b) ()

example (w : Weights 8 16 4) : |logitRightTangent w w 0 1 0 - logitRightTangent w w 0 1 0| ≤
    logitRightTangentError w (fun _ => 0) 0 1 0 :=
  abs_logitRightTangent_sub_le w w w (fun _ => 0) (fun _ => by simp only [sub_self, abs_zero, le_rfl]) 0 1 0

example (w : Weights 8 16 4) :=
  abs_logitGapRightTangent_sub_le w w w (fun _ => 0)
    (fun _ => by simp only [sub_self, abs_zero, le_rfl]) 0 1 0 1

end Transformer.Rotate90.CapriMicro.CapriNorm
