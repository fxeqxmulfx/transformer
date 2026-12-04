module

public import Transformer.Quartet.Section3_ScaleMixture
public import Transformer.Quartet.Section3_SRCeilScale
public import Transformer.Quartet.Section3_EdenGemm

/-!
# A backward dot product with randomized group scales

Quartet II (arXiv:2601.22813v2), §3.3 and §4 share a rotation between
operands. In this alternative both the scale pair and its mixing probability
can depend on the rotated group. They are fixed before the group coin is
drawn. Each input entry must lie between its cell's two endpoint means.
-/

@[expose] public section

open MeasureTheory Set

namespace Transformer.Quartet

/-- A choice of interpolation cells and one common scale probability per group. -/
structure ScaleMixturePlan (k : ℕ) where
  weight : Fin (2 ^ k) → ℝ
  cell : Fin (2 ^ k) → Fin 16 → ScaleMixtureCell

namespace ScaleMixturePlan

variable {k : ℕ} (plan : ScaleMixturePlan k)

/-- The two endpoint means must bracket the signed target in every cell. -/
def Covers (y : Fin (2 ^ k) → Fin 16 → ℝ) : Prop :=
  ∀ i, plan.weight i ∈ Icc 0 1 ∧ ∀ j, y i j ∈
    Icc ((plan.cell i j).lowMean (plan.weight i)) ((plan.cell i j).highMean (plan.weight i))

/-- The ordinary upward E4M3 scale is a candidate at tensor headroom 448.
Both branches have the same scaled FP4 neighbors in this case. -/
noncomputable def ceilingPlan (y : Fin (2 ^ k) → Fin 16 → ℝ) : ScaleMixturePlan k where
  weight := fun _ => 1 / 2
  cell := fun i j =>
    let s := ceilGroupScale y i * ceilTensorScale y
    let lo := floorOn fp4 (y i j / s) * s
    let hi := ceilOn fp4 (y i j / s) * s
    ⟨lo, hi, lo, hi⟩

/-- At least one searched scale pair brackets every input, even for
zero or subnormal groups (§3.1, upward E4M3 group-scale policy). -/
theorem ceilingPlan_covers (y : Fin (2 ^ k) → Fin 16 → ℝ) : (ceilingPlan y).Covers y := by
  intro i
  refine ⟨by norm_num [ceilingPlan, mem_Icc], fun j => ?_⟩
  let s := ceilGroupScale y i * ceilTensorScale y
  have hs : 0 < s := mul_pos (ceilGroupScale_spec y i).2.1 (ceilTensorScale_pos y)
  obtain ⟨hl, hh⟩ := abs_le.mp (ceilGroupScale_nonclipping y i j)
  obtain ⟨-, hfloor, -, hceil⟩ := floorOn_mem_le_and_le_ceilOn_mem
    (G := fp4) (x := y i j / s) (by unfold fp4; exact Set.toFinite _)
    ⟨-6, by norm_num [fp4], hl⟩ ⟨6, by norm_num [fp4], hh⟩
  have hblend (a : ℝ) : ScaleMixtureCell.blend (1/2) a a = a := by
    unfold ScaleMixtureCell.blend
    ring
  simpa only [ceilingPlan, ScaleMixtureCell.lowMean, ScaleMixtureCell.highMean, hblend, mem_Icc, s] using
    And.intro ((le_div_iff₀ hs).mp hfloor) ((div_le_iff₀ hs).mp hceil)

/-- Output in rotated coordinates using one draw per 16 entries. -/
noncomputable def quantize (y : Fin (2 ^ k) → Fin 16 → ℝ) (u : Fin (2 ^ k) → ℝ)
    (i : Fin (2 ^ k)) (j : Fin 16) : ℝ :=
  (plan.cell i j).draw (plan.weight i) (y i j) (u i)

private theorem integrable_quantize (y : Fin (2 ^ k) → Fin 16 → ℝ)
    (i : Fin (2 ^ k)) (j : Fin 16) :
    Integrable (fun u => plan.quantize y u i j) (volume.restrict (edenCoinCube k)) :=
  integrable_pi_eval ((plan.cell i j).integrable_observe_draw _ _ id _) i

/-- Coordinate unbiasedness for the chosen group scales (alternative to §3.3). -/
theorem integral_quantize (y : Fin (2 ^ k) → Fin 16 → ℝ) (hy : plan.Covers y)
    (i : Fin (2 ^ k)) (j : Fin 16) :
    ∫ u in edenCoinCube k, plan.quantize y u i j = y i j := by
  unfold quantize edenCoinCube
  rw [integral_pi_eval]
  exact (plan.cell i j).integral_draw (hy i).1 ((hy i).2 j)

/-- The inverse-rotated mean in §3.3, Corollary 3.1 holds at each fixed
rotation when the selected cells bracket the rotated entries. -/
theorem integral_rhtInv_quantize (ε : Fin (2 ^ k) → Fin 16 → Bool)
    (x : Fin (2 ^ k) → Fin 16 → ℝ) (hx : plan.Covers (rht k ε x))
    (i : Fin (2 ^ k)) (j : Fin 16) :
    ∫ u in edenCoinCube k, rhtInv k ε (plan.quantize (rht k ε x) u) i j = x i j := by
  rw [integral_rhtInv_of_integrable ε _ (plan.integrable_quantize _)]
  simp_rw [plan.integral_quantize _ hx]
  exact rhtInv_rht ε x i j

/-- For covered operands with independent rounding draws and the same fixed
rotation, the §4 backward dot product has its original expectation. -/
theorem integral_dot_quantize (other : ScaleMixturePlan k) (ε : Fin (2 ^ k) → Fin 16 → Bool)
    (x z : Fin (2 ^ k) → Fin 16 → ℝ)
    (hx : plan.Covers (rht k ε x)) (hz : other.Covers (rht k ε z)) :
    (∫ u in edenCoinCube k, ∫ v in edenCoinCube k,
      ∑ i, ∑ j, plan.quantize (rht k ε x) u i j * other.quantize (rht k ε z) v i j) =
      ∑ i, ∑ j, x i j * z i j := by
  rw [integral_dot_independent _ _ (plan.integrable_quantize _) (other.integrable_quantize _)]
  simp_rw [plan.integral_quantize _ hx, other.integral_quantize _ hz]
  exact sum_rht_mul_rht ε x z

/-- At a common rotation seed a constant rotated tensor of 1.5 is covered
by scale 1 with codes 1 and 2 and scale 1.5 with code 1 at both endpoints.
Either operand of the §4 product can realize this nonzero case. -/
example (ε : Fin (2 ^ k) → Fin 16 → Bool) :
    let plan : ScaleMixturePlan k := ⟨fun _ => 1/2, fun _ _ => ⟨1, 2, 1.5, 1.5⟩⟩
    plan.Covers (rht k ε (rhtInv k ε (fun _ _ => 1.5))) := by
  dsimp only
  intro i
  refine ⟨by norm_num [mem_Icc], fun j => ?_⟩
  rw [rht_rhtInv]
  norm_num [ScaleMixtureCell.lowMean, ScaleMixtureCell.highMean, ScaleMixtureCell.blend, mem_Icc]

end ScaleMixturePlan
end Transformer.Quartet
