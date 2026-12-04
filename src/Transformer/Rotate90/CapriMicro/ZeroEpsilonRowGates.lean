module

public import Transformer.Rotate90.CapriMicro.ZeroEpsilonContinuity
public import Transformer.Rotate90.CapriMicro.RowAdjointContinuity

/-!
# Strict gates along the normalized forward stack

Source: `review/flat_spectrum.md`, *Forward regularity for the large-weight windows*.
At a regular zero-epsilon row, the realized preactivations persist under
converging normalized weights and a vanishing RMS epsilon.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Filter Landscape.Neural Scale
open CapriMini (residualGain)
open CapriNorm.WithEpsilon (rows layerInput)
open scoped Topology

variable {pairs ffnWidth depth : ℕ+}

/-- Every Up preactivation is nonzero along the given zero-epsilon segment. -/
def ZeroEpsilonStackNonzeroGates (w : Weights pairs ffnWidth depth) :
    List (Fin (depth : ℕ)) → (Channel pairs → ℝ) → Prop
  | [], _ => True
  | j :: rest, x =>
    let block := CapriNorm.layer w j
    (∀ i, dense block.up x i ≠ 0) ∧
      ZeroEpsilonStackNonzeroGates w rest (projectedBlock 0 (residualGain depth) firstTwelveSites block x)

/-- Every realized ReLU preactivation on a zero-epsilon row is nonzero. -/
def ZeroEpsilonRowNonzeroGates (w : Weights pairs ffnWidth depth) (a b : Token) : Prop :=
  ZeroEpsilonStackNonzeroGates w (List.finRange depth) (tiedInput (rows 0 w) a b)

/-- Splitting the stack starts the second gate test at the forward output
of the first segment. -/
theorem zeroEpsilonStackNonzeroGates_append (w : Weights pairs ffnWidth depth)
    (first rest : List (Fin (depth : ℕ))) (x : Channel pairs → ℝ) :
    ZeroEpsilonStackNonzeroGates w (first ++ rest) x ↔
      ZeroEpsilonStackNonzeroGates w first x ∧
        ZeroEpsilonStackNonzeroGates w rest ((first.map (CapriNorm.layer w)).foldl
          (fun a b => projectedBlock 0 (residualGain depth) firstTwelveSites b a) x) := by
  induction first generalizing x with
  | nil => simp [ZeroEpsilonStackNonzeroGates]
  | cons j first ih =>
    simp only [List.cons_append, ZeroEpsilonStackNonzeroGates, List.map_cons, List.foldl_cons, ih, and_assoc]

theorem split_finRange_at_layer (j : Fin (depth : ℕ)) :
    List.finRange (depth : ℕ) = (List.finRange (depth : ℕ)).take j.val ++
      j :: (List.finRange (depth : ℕ)).drop (j.val + 1) := by
  let indices := List.finRange (depth : ℕ)
  have hj : j.val < indices.length := by simp [indices]
  have hj' : indices[j.val]'hj = j := by simp [indices]
  change indices = indices.take j.val ++ j :: indices.drop (j.val + 1)
  rw [show j :: indices.drop (j.val + 1) = indices.drop j.val by
    rw [List.drop_eq_getElem_cons hj, hj']]
  exact (List.take_append_drop j.val indices).symm

/-- At a regular zero-epsilon row with strict gates, the realized Up
preactivations stay nonzero along any continuous change of weights and epsilon. -/
theorem eventually_nonzero_preactivation_zeroEpsilon {α : Type*} [TopologicalSpace α]
    {p : α} {eps : α → ℝ} {w : α → Weights pairs ffnWidth depth}
    (heps : ContinuousAt eps p) (hzero : eps p = 0) (hw : ContinuousAt w p) (a b : Token)
    (hreg : ZeroEpsilonRegular (w p) a b) (hgate : ZeroEpsilonRowNonzeroGates (w p) a b)
    (j : Fin (depth : ℕ)) (i : Inner ffnWidth) :
    ∀ᶠ t in 𝓝 p, dense (CapriNorm.layer (w t) j).up (layerInput (eps t) (w t) a b j) i ≠ 0 := by
  let before := (List.finRange (depth : ℕ)).take j.val
  let after := (List.finRange (depth : ℕ)).drop (j.val + 1)
  let x (t : α) := tiedInput (rows (eps t) (w t)) a b
  have hx := continuousAt_tiedInput_of_rows (continuousAt_zeroEpsilonRows heps hzero hw hreg.1) a b
  have hsplit : List.finRange (depth : ℕ) = before ++ j :: after := split_finRange_at_layer j
  have hfirst := ((zeroEpsilonStackRegular_append (w p) before (j :: after) (x p)).mp
    (hsplit ▸ (by simpa only [x, hzero] using hreg.2))).1
  have hrest := ((zeroEpsilonStackNonzeroGates_append (w p) before (j :: after) (x p)).mp
    (hsplit ▸ (by simpa only [ZeroEpsilonRowNonzeroGates, x, hzero] using hgate))).2
  have hin : ContinuousAt (fun t => layerInput (eps t) (w t) a b j) p := by
    simpa only [layerInput, CapriNorm.layers, List.ofFn_eq_map, ← List.map_take, before, x] using
      continuousAt_zeroEpsilonStack heps hzero hw before hx hfirst
  have hpre := continuousAt_dense ((CapriNorm.continuous_upLayer j).continuousAt.comp hw) hin
  have hpre' : dense (CapriNorm.layer (w p) j).up (layerInput (eps p) (w p) a b j) i ≠ 0 := by
    simpa only [layerInput, CapriNorm.layers, List.ofFn_eq_map, ← List.map_take, before, x, hzero] using hrest.1 i
  exact (continuousAt_pi.mp hpre i).tendsto.eventually_ne hpre'

/-- At native epsilon, scaling weights by `c > 0` multiplies the Up
preactivation at the corresponding effective RMS epsilon by `c`. -/
theorem native_reluPreactivation_uniformScale {c : ℝ} (hc : 0 < c)
    (w : Weights pairs ffnWidth depth) (a b : Token) (j : Fin (depth : ℕ)) (i : Inner ffnWidth) :
    CapriNorm.reluPreactivation (c • w) a b j i =
      c * dense (CapriNorm.layer w j).up (layerInput (CapriMini.epsilon / c ^ 2) w a b j) i := by
  change dense (fun k l => c * (CapriNorm.layer w j).up k l)
    (layerInput CapriMini.epsilon (fun k => c * w k) a b j) i = _
  rw [CapriNorm.WithEpsilon.layerInput_uniformScale hc, dense_const_mul]

end Transformer.Rotate90.CapriMicro
