module

public import Mathlib.Analysis.Calculus.Deriv.Slope
public import Mathlib.Topology.Order.Compact

/-!
# Right slopes of maxima over compact sets

Source: `review/flat_spectrum.md`, *Right slopes of the nuclear budgets*.
For the maximum of affine functions of one real parameter, the right
derivative comes from the largest slope among the maximizers at zero.
The compactness argument allows a continuum of possible maximizers.
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.Training.Scope

open Set Filter
open scoped Topology

/-- The right derivative of a compact maximum of affine functions is
the maximum slope among its active affine functions. -/
theorem hasDerivWithinAt_compact_affine_max {Z : Type*} [TopologicalSpace Z]
    {K : Set Z} (hK : IsCompact K) (base direction : Z → ℝ)
    (hb : Continuous base) (hd : Continuous direction)
    {value : ℝ → ℝ} (hmax : ∀ t, IsGreatest ((fun z => base z + t * direction z) '' K) (value t)) :
    ∃ z ∈ K, base z = value 0 ∧
      (∀ z' ∈ K, base z' = value 0 → direction z' ≤ direction z) ∧
      HasDerivWithinAt value (direction z) (Ioi 0) 0 := by
  have hup (t : ℝ) {z : Z} (hz : z ∈ K) : base z + t * direction z ≤ value t :=
    (hmax t).2 (mem_image_of_mem _ hz)
  have hbase {z : Z} (hz : z ∈ K) : base z ≤ value 0 := by simpa using hup 0 hz
  let active := K ∩ {z | base z = value 0}
  have hactive : IsCompact active := hK.inter_right (isClosed_eq hb continuous_const)
  have hne : active.Nonempty := by
    obtain ⟨z, hz, he⟩ := (hmax 0).1
    exact ⟨z, hz, by simpa using he⟩
  obtain ⟨z, hz, hzmax⟩ := hactive.exists_isMaxOn hne hd.continuousOn
  refine ⟨z, hz.1, hz.2, fun z' hz' he => hzmax ⟨hz', he⟩, ?_⟩
  apply (hasDerivWithinAt_iff_tendsto_slope' (not_lt_of_ge le_rfl)).mpr
  apply tendsto_order.mpr
  constructor
  · intro a ha
    filter_upwards [self_mem_nhdsWithin (s := Ioi (0 : ℝ)) (a := (0 : ℝ))] with t ht
    have ht' : 0 < t := ht
    rw [slope_def_field, sub_zero, lt_div_iff₀ ht']
    have h := hup t hz.1
    rw [hz.2] at h
    nlinarith only [h, mul_lt_mul_of_pos_right ha ht']
  · intro a ha
    let bad := K ∩ {x | a ≤ direction x}
    have hbad : IsCompact bad := hK.inter_right (isClosed_le continuous_const hd)
    by_cases hbne : bad.Nonempty
    · obtain ⟨y, hy, hymax⟩ := hbad.exists_isMaxOn hbne hb.continuousOn
      obtain ⟨v, hv, hvmax⟩ := hK.exists_isMaxOn ⟨z, hz.1⟩ hd.continuousOn
      have hstrict : base y < value 0 := by
        refine lt_of_le_of_ne (hbase hy.1) ?_
        intro he
        exact (not_le_of_gt ha) (hy.2.trans (hzmax ⟨hy.1, he⟩))
      have hc : Continuous (fun t : ℝ => base y + t * (direction v - a)) :=
        continuous_const.add (continuous_id.mul continuous_const)
      have htend : Tendsto (fun t : ℝ => base y + t * (direction v - a))
          (𝓝[>] (0 : ℝ)) (𝓝 (base y)) := by
        simpa only [zero_mul, add_zero] using
          (hc.tendsto 0).mono_left
            (nhdsWithin_le_nhds (s := Ioi (0 : ℝ)))
      filter_upwards [htend.eventually_lt_const hstrict,
        self_mem_nhdsWithin (s := Ioi (0 : ℝ)) (a := (0 : ℝ))] with t ht htpos
      obtain ⟨x, hx, hvalue⟩ := (hmax t).1
      have hp : 0 < t := htpos
      rw [slope_def_field, sub_zero, div_lt_iff₀ hp, ← hvalue]
      change base x + t * direction x - value 0 < a * t
      by_cases hxa : a ≤ direction x
      · have hxy : base x ≤ base y := hymax ⟨hx, hxa⟩
        nlinarith only [ht, hxy, mul_le_mul_of_nonneg_left (hvmax hx) hp.le]
      · nlinarith only [hbase hx, mul_lt_mul_of_pos_left (lt_of_not_ge hxa) hp]
    · filter_upwards [self_mem_nhdsWithin (s := Ioi (0 : ℝ)) (a := (0 : ℝ))] with t htpos
      obtain ⟨x, hx, hvalue⟩ := (hmax t).1
      have hp : 0 < t := htpos
      have hxa : direction x < a := lt_of_not_ge fun h => hbne ⟨x, hx, h⟩
      rw [slope_def_field, sub_zero, div_lt_iff₀ hp, ← hvalue]
      change base x + t * direction x - value 0 < a * t
      nlinarith only [hbase hx, mul_lt_mul_of_pos_left hxa hp]

example : HasDerivWithinAt (fun t : ℝ => |t|) 1 (Ioi 0) 0 := by
  let K : Set ℝ := {1, -1}
  have hK : IsCompact K := isCompact_singleton.insert _
  have hmax (t : ℝ) : IsGreatest ((fun z : ℝ => (0 : ℝ) + t * id z) '' K) |t| := by
    constructor
    · by_cases ht : 0 ≤ t
      · exact ⟨1, by simp [K], by simp [abs_of_nonneg ht]⟩
      · exact ⟨-1, by simp [K], by simp [abs_of_nonpos (le_of_not_ge ht)]⟩
    · rintro _ ⟨z, hz, rfl⟩
      simp only [K, mem_insert_iff, mem_singleton_iff] at hz
      rcases hz with rfl | rfl
      · simpa only [id_eq, mul_one, zero_add] using le_abs_self t
      · simpa only [id_eq, mul_neg, mul_one, zero_add] using neg_le_abs t
  obtain ⟨z, hz, _, hdir, hderiv⟩ :=
    hasDerivWithinAt_compact_affine_max hK (fun _ => 0) id continuous_const continuous_id hmax
  have hlow : 1 ≤ z := hdir 1 (by simp [K]) (by simp)
  have hhigh : z ≤ 1 := by
    simp only [K, mem_insert_iff, mem_singleton_iff] at hz
    rcases hz with rfl | rfl <;> norm_num
  exact (le_antisymm hhigh hlow) ▸ hderiv

end Transformer.Grokking.FlatSpectrum.Training.Scope
