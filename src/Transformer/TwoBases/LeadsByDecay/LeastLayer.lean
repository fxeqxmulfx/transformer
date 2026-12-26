module

public import Mathlib.Analysis.InnerProductSpace.PiL2
public import Transformer.TwoBases.LeadsByDecay.FewUnits

/-!
# A layer of least weight decay exists

Source: `experiments/capri_milli_mixed/README.md`, § *Weight decay and the hidden pairs*. The notes speak of the
layer of least weight decay for the seen pairs. The width is not bounded, so it has to be shown that there is one.

* `exists_least_of_isClosed`: for any closed set of scores that some layer has, one has them with the least
  weight decay. By `FewUnits` the width `2 |G|³` is enough, and there the squares of the weights are the square
  of a distance.
* `exists_least_layer`, `exists_least_real_layer`: **for any set of seen pairs some layer leads by `1` at them
  with the least weight decay, of any width, once among all layers and once among those with real weights.**

**What it does not say.** What this layer is, that there is only one, or what it answers at hidden pairs. For
these see `LeastClock`, `HiddenRow` and `SevenWrong`.
-/

@[expose] public section

namespace Transformer.TwoBases.LeadsByDecay

open Finset
open Transformer.TwoBases.SelfFound
open Transformer.TwoBases.TablePrice

variable {G : Type*} [Fintype G]

/-- The layer with the given weights, first what the units read of `x`, then of `c`, then what they write. -/
def ofWeights {width : ℕ} (weights : EuclideanSpace ℂ (Fin 3 × Fin width × G)) : Layer G where
  width := width
  left unit x := weights (0, unit, x)
  right unit c := weights (1, unit, c)
  out unit q := weights (2, unit, q)

lemma decay_ofWeights {width : ℕ} (weights : EuclideanSpace ℂ (Fin 3 × Fin width × G)) :
    (ofWeights weights).decay = ‖weights‖ ^ 2 := by
  rw [EuclideanSpace.norm_sq_eq, Fintype.sum_prod_type, Fin.sum_univ_three]
  simp only [Fintype.sum_prod_type, Layer.decay, weightDecay, size_sq_eq_sum, sum_add_distrib, ofWeights]
  rfl

/-- A layer with units added that are zero. -/
lemma exists_weights (layer : Layer G) {width : ℕ} (few : layer.width ≤ width) :
    ∃ weights : EuclideanSpace ℂ (Fin 3 × Fin width × G),
      (∀ x c q, (ofWeights weights).scores x c q = layer.scores x c q) ∧
      (layer.IsReal → ∀ place, (weights place).im = 0) ∧ ‖weights‖ ^ 2 = layer.decay := by
  set padded : (Fin layer.width → G → ℂ) → Fin width → G → ℂ := fun function unit x =>
    if small : unit.1 < layer.width then function ⟨unit, small⟩ x else 0 with padded_def
  have inside (function : Fin layer.width → G → ℂ) (unit : Fin layer.width) :
      padded function (Fin.castLE few unit) = function unit := by
    funext x
    simp [padded_def]
  have outside (function : Fin layer.width → G → ℂ) {unit : Fin width}
      (other : unit ∉ Set.range (Fin.castLE few)) : padded function unit = 0 := by
    funext x
    have large : ¬ unit.1 < layer.width := fun small => other ⟨⟨unit, small⟩, rfl⟩
    simp [padded_def, large]
  refine ⟨WithLp.toLp 2 fun place =>
    padded (![layer.left, layer.right, layer.out] place.1) place.2.1 place.2.2, fun x c q => ?_,
    fun real place => ?_, ?_⟩
  · refine (Fintype.sum_of_injective (Fin.castLE few) (Fin.castLE_injective few) _ _ (fun unit other => ?_)
      fun unit => ?_).symm
    · simp [ofWeights, outside _ other]
    · simp [ofWeights, inside]
  · obtain ⟨role, unit, x⟩ := place
    simp only [padded_def]
    split_ifs with small
    · obtain ⟨left, right, out⟩ := real ⟨unit, small⟩ x
      fin_cases role <;> assumption
    · rfl
  · rw [← decay_ofWeights]
    refine (Fintype.sum_of_injective (Fin.castLE few) (Fin.castLE_injective few) _ _ (fun unit other => ?_)
      fun unit => ?_).symm
    · simp [ofWeights, outside _ other, size]
    · simp [ofWeights, inside]

/-- **The least weight decay is attained**, for any closed set of scores that some layer has. With `real` the
layers are those with real weights. -/
theorem exists_least_of_isClosed {wanted : Set (G → G → G → ℂ)} (closed : IsClosed wanted) (real : Prop)
    {start : Layer G} (start_real : real → start.IsReal) (start_wanted : start.scores ∈ wanted) :
    ∃ layer : Layer G, (real → layer.IsReal) ∧ layer.scores ∈ wanted ∧
      ∀ other : Layer G, (real → other.IsReal) → other.scores ∈ wanted → layer.decay ≤ other.decay := by
  set allowed : Set (EuclideanSpace ℂ (Fin 3 × Fin (2 * Fintype.card G ^ 3) × G)) :=
    {weights | (real → ∀ place, (weights place).im = 0) ∧ (ofWeights weights).scores ∈ wanted} with allowed_def
  -- Beside each layer there are weights of this width that cost no more.
  have beside {layer : Layer G} (layer_real : real → layer.IsReal) (inside : layer.scores ∈ wanted) :
      ∃ weights ∈ allowed, ‖weights‖ ^ 2 ≤ layer.decay := by
    obtain ⟨few, few_width, same, few_real, price⟩ := exists_few_units layer
    obtain ⟨weights, weights_same, weights_real, decay⟩ := exists_weights few.even few_width
    refine ⟨weights, ⟨fun is_real => weights_real fun unit x => ?_, ?_⟩, ?_⟩
    · obtain ⟨left, right, out⟩ := few_real (layer_real is_real) unit x
      simp [Layer.even, left, right, out]
    · rwa [show (ofWeights weights).scores = layer.scores from funext fun x => funext fun c => funext fun q =>
        (weights_same x c q).trans ((few.scores_even x c q).trans (same x c q))]
    · linarith [few.decay_even, layer.rootSum_le_decay]
  have entry (place : Fin 3 × Fin (2 * Fintype.card G ^ 3) × G) : Continuous
      fun weights : EuclideanSpace ℂ (Fin 3 × Fin (2 * Fintype.card G ^ 3) × G) => weights place :=
    (EuclideanSpace.proj (𝕜 := ℂ) place).continuous
  have real_closed : IsClosed {weights : EuclideanSpace ℂ (Fin 3 × Fin (2 * Fintype.card G ^ 3) × G) |
      real → ∀ place, (weights place).im = 0} := by
    simp only [Set.ofPred_forall]
    exact isClosed_iInter fun _ => isClosed_iInter fun place =>
      isClosed_eq (Complex.continuous_im.comp (entry place)) continuous_const
  have scores_continuous : Continuous
      fun weights : EuclideanSpace ℂ (Fin 3 × Fin (2 * Fintype.card G ^ 3) × G) => (ofWeights weights).scores :=
    continuous_pi fun x => continuous_pi fun c => continuous_pi fun q => continuous_finsetSum univ fun unit _ =>
      ((entry (0, unit, x)).mul (entry (1, unit, c))).mul (entry (2, unit, q))
  have allowed_closed : IsClosed allowed := real_closed.inter (closed.preimage scores_continuous)
  obtain ⟨first, first_allowed, -⟩ := beside start_real start_wanted
  obtain ⟨least, least_allowed, least_eq⟩ := allowed_closed.exists_infDist_eq_dist ⟨first, first_allowed⟩ 0
  refine ⟨ofWeights least, fun is_real unit x => ⟨least_allowed.1 is_real _, least_allowed.1 is_real _,
    least_allowed.1 is_real _⟩, least_allowed.2, fun other other_real inside => ?_⟩
  obtain ⟨weights, weights_allowed, below⟩ := beside other_real inside
  rw [decay_ofWeights]
  refine le_trans (pow_le_pow_left₀ (norm_nonneg _) ?_ 2) below
  have nearest := Metric.infDist_le_dist_of_mem (x := 0) weights_allowed
  rwa [least_eq, dist_zero_left, dist_zero_left] at nearest

variable [AddCommGroup G]

omit [Fintype G] in
/-- Leads of `1` at some pairs are a closed condition on the scores. -/
lemma isClosed_leads (seen : Finset (G × G)) : IsClosed {scores : G → G → G → ℂ | ∀ pair ∈ seen, ∀ answer,
    answer ≠ pair.1 + pair.2 → (scores pair.1 pair.2 answer).re + 1 ≤ (scores pair.1 pair.2 (pair.1 + pair.2)).re} := by
  simp only [Set.ofPred_forall]
  exact isClosed_iInter fun _ => isClosed_iInter fun _ => isClosed_iInter fun _ => isClosed_iInter fun _ =>
    isClosed_le (by fun_prop) (by fun_prop)

/-- **For any seen pairs there is a layer of least weight decay among those that lead by `1` at them**, with complex
weights and of any width. Of its answers at the other pairs nothing is said. -/
theorem exists_least_layer [DecidableEq G] (seen : Finset (G × G)) : ∃ layer : Layer G, layer.Leads seen ∧
    ∀ other : Layer G, other.Leads seen → layer.decay ≤ other.decay := by
  obtain ⟨layer, -, leads, least⟩ := exists_least_of_isClosed (isClosed_leads seen) False False.elim
    (leads_tableLayer seen)
  exact ⟨layer, leads, fun other => least other False.elim⟩

/-- **And one among those with real weights.** -/
theorem exists_least_real_layer [DecidableEq G] (seen : Finset (G × G)) : ∃ layer : Layer G, layer.IsReal ∧
    layer.Leads seen ∧ ∀ other : Layer G, other.IsReal → other.Leads seen → layer.decay ≤ other.decay := by
  obtain ⟨layer, real, leads, least⟩ := exists_least_of_isClosed (isClosed_leads seen) True
    (fun _ => isReal_tableLayer seen) (leads_tableLayer seen)
  exact ⟨layer, real trivial, leads, fun other is_real => least other fun _ => is_real⟩

example := exists_least_real_layer ({(0, 0)}ᶜ : Finset (ZMod 7 × ZMod 7))

end Transformer.TwoBases.LeadsByDecay
