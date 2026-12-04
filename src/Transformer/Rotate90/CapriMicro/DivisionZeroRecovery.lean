module

public import Transformer.Rotate90.CapriMicro.DivisionZeroCompareHull
public import Transformer.Rotate90.CapriMicro.DivisionCoordinateRecovery

/-!
# The exact signed division recovery test for all labels

Source: `review/flat_spectrum.md`, *The closest phase on zero-answer rows*
and *Scalar recovery tests for nonzero answers*. At a zero label, the most
aligned nonzero phase suffices for the comparison hull test. Nonzero labels
use the two scalar coordinate comparisons.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Set
open Grokking.FiniteRecovery (comparisonHull)
open scoped ComplexConjugate

/-- An aligned maximizer exists among the nonzero answers. The zero
comparison hulls in `review/flat_spectrum.md` are all avoided exactly when
the hull for this most aligned wrong phase is avoided. -/
theorem division_zero_avoids_hulls_iff_aligned (χ : MulChar (ZMod 97) ℂ) (x : ℂ × ℝ) :
    (∀ wrong : Token, wrong ≠ 0 → x ∉ comparisonHull (divisionProbeCode χ) 0 wrong) ↔
      ∃ wrong : Token, wrong ≠ 0 ∧
        (∀ other : Token, other ≠ 0 →
          (conj (divisionProbeCode χ other).1 * x.1).re ≤
            (conj (divisionProbeCode χ wrong).1 * x.1).re) ∧
        x ∉ comparisonHull (divisionProbeCode χ) 0 wrong := by
  constructor
  · intro h
    let score (q : Token) := (conj (divisionProbeCode χ q).1 * x.1).re
    let labels := (Finset.univ : Finset Token).erase 0
    have hlabels : labels.Nonempty := ⟨1, by
      simp only [labels, Finset.mem_erase, Finset.mem_univ, and_true]
      decide⟩
    obtain ⟨wrong, hw, hmax⟩ := Finset.exists_max_image labels score hlabels
    have hw' := (Finset.mem_erase.mp hw).1
    exact ⟨wrong, hw', fun other ho =>
      hmax other (Finset.mem_erase.mpr ⟨ho, Finset.mem_univ _⟩), h wrong hw'⟩
  · rintro ⟨wrong, hw, hmax, hhull⟩ other ho hother
    exact hhull (division_zero_comparisonHull_transfer χ ho hw (hmax other ho) hother)

/-- The complete native signed recovery certificate of `review/flat_spectrum.md`
uses two scalar inequalities on nonzero-label rows and one hull on
zero-label rows. Each test uses the same phase and principal probes
at the supplied native weights. -/
theorem division_affineRecovery_iff_aligned_coordinates (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (observed : Finset (Token × Fin 96)) (w : Weights 8 16 4) :
    HasDivisionAffineRecovery χ observed w ↔
      ∀ cell ∉ observed, let correct := division97Label cell.1 (divisionDenominator cell.2)
        let x := divisionProbePair χ w cell
        if correct = 0 then
          ∃ wrong : Token, wrong ≠ 0 ∧
            (∀ other : Token, other ≠ 0 →
              (conj (divisionProbeCode χ other).1 * x.1).re ≤
                (conj (divisionProbeCode χ wrong).1 * x.1).re) ∧
            x ∉ comparisonHull (divisionProbeCode χ) 0 wrong
        else
          let u := (divisionProbeCode χ correct).1
          1 - x.2 < divisionApexCoordinate u x ∧
            x.2 + |(star u * x.1).im| / divisionPhaseSine < 3 * divisionApexCoordinate u x := by
  rw [division_affineRecovery_iff_phase_coordinates χ hfive]
  apply forall_congr'
  intro cell
  apply imp_congr_right
  intro _
  dsimp only
  split
  · rename_i hzero
    rw [hzero]
    exact division_zero_avoids_hulls_iff_aligned χ _
  · exact division_phase_coordinates_iff _ _

private theorem divisionNonzeroPhaseHull_norm_le (χ : MulChar (ZMod 97) ℂ)
    {z : ℂ} (hz : z ∈ divisionNonzeroPhaseHull χ) : ‖z‖ ≤ 1 := by
  let f := LinearMap.fst ℝ ℂ ℝ
  have h : (z, (1 : ℝ)) ∈ f ⁻¹' Metric.closedBall (0 : ℂ) 1 := by
    apply convexHull_min _ ((convex_closedBall (0 : ℂ) 1).linear_preimage f) hz
    rintro _ ⟨q, hq, rfl⟩
    change (divisionProbeCode χ q).1 ∈ Metric.closedBall (0 : ℂ) 1
    rw [Metric.mem_closedBall, dist_zero_right, divisionProbeCode_nonzero_norm χ hq]
  change z ∈ Metric.closedBall (0 : ℂ) 1 at h
  rwa [Metric.mem_closedBall, dist_zero_right] at h

/-- A small phase norm permits principal mass above one half on a zero
answer. Source: `review/flat_spectrum.md`, *Distance to a recovery boundary*. -/
theorem division_zero_avoids_comparisonHull_of_norm (χ : MulChar (ZMod 97) ℂ)
    {wrong : Token} (hw : wrong ≠ 0) {x : ℂ × ℝ} (hx : 3 * x.2 + ‖x.1‖ < 2) :
    x ∉ comparisonHull (divisionProbeCode χ) 0 wrong := by
  rcases x with ⟨X, M⟩
  rw [division_zero_comparisonHull_slice χ hw]
  rintro ⟨hm, hm', z, hz, he⟩
  let u := (divisionProbeCode χ wrong).1
  have hn : ‖u‖ = 1 := divisionProbeCode_nonzero_norm χ hw
  have hdis : X - (2 * M - 1) • z = (1 - M) • u := by
    change X = (1 - M) • u + (2 * M - 1) • z at he
    rw [he, add_sub_cancel_right]
  have hh := norm_sub_le X ((2 * M - 1) • z)
  rw [hdis, norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
    abs_of_nonneg (sub_nonneg.mpr hm'), abs_of_nonneg (by linarith only [hm] : 0 ≤ 2 * M - 1),
    hn, mul_one] at hh
  have hb := mul_le_mul_of_nonneg_left (divisionNonzeroPhaseHull_norm_le χ hz)
    (by linarith only [hm] : 0 ≤ 2 * M - 1)
  change 3 * M + ‖X‖ < 2 at hx
  linarith only [hh, hb, hx]

/-- Every nonzero answer phase belongs to the phase hull. -/
theorem divisionPhase_mem_baseHull (χ : MulChar (ZMod 97) ℂ) {q : Token} (hq : q ≠ 0) :
    (divisionProbeCode χ q).1 ∈ divisionNonzeroPhaseHull χ := by
  change ((divisionProbeCode χ q).1, (1 : ℝ)) ∈
    convexHull ℝ (divisionProbeCode χ '' {q | q ≠ 0})
  rw [← divisionProbeCode_nonzero_snd χ hq]
  exact subset_convexHull ℝ _ (mem_image_of_mem _ hq)

private theorem divisionNegPhase_mem_baseHull (χ : MulChar (ZMod 97) ℂ)
    (hχ : Function.Injective χ) {q : Token} (hq : q ≠ 0) :
    -(divisionProbeCode χ q).1 ∈ divisionNonzeroPhaseHull χ := by
  let : Fact (Nat.Prime 97) := ⟨by decide⟩
  have hχSq : χ (-1) ^ 2 = (1 : ℂ) ^ 2 := by rw [← map_pow, neg_one_sq, map_one, one_pow]
  have hsign : χ (-1) = -1 := by
    rcases sq_eq_sq_iff_eq_or_eq_neg.mp hχSq with h | h
    · have he : (-1 : ZMod 97) = 1 := hχ (h.trans (map_one χ).symm)
      exact ((by decide : (-1 : ZMod 97) ≠ 1) he).elim
    · exact h
  let z : ZMod 97 := -(q.val : ZMod 97)
  let other : Token := ⟨z.val, ZMod.val_lt z⟩
  have hc : (other.val : ZMod 97) = z := ZMod.natCast_zmod_val z
  have ho : other ≠ 0 := by
    intro he
    apply neg_ne_zero.mpr (divisionProbeToken_cast_ne_zero hq)
    rw [← show (other.val : ZMod 97) = -(q.val : ZMod 97) from hc, he]
    rfl
  have hphase : (divisionProbeCode χ other).1 = -(divisionProbeCode χ q).1 := by
    change χ (other.val : ZMod 97) = -χ (q.val : ZMod 97)
    rw [hc, show z = (-1 : ZMod 97) * (q.val : ZMod 97) by simp [z], map_mul, hsign, neg_one_mul]
  rw [← hphase]
  exact divisionPhase_mem_baseHull χ ho

/-- Opposite phases put zero in the phase hull of the injective character. -/
theorem division_zero_mem_nonzeroPhaseHull (χ : MulChar (ZMod 97) ℂ)
    (hχ : Function.Injective χ) : (0 : ℂ) ∈ divisionNonzeroPhaseHull χ := by
  have hq : (1 : Token) ≠ 0 := by decide
  have hmid := convex_divisionNonzeroPhaseHull χ (divisionPhase_mem_baseHull χ hq)
    (divisionNegPhase_mem_baseHull χ hχ hq)
    (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num : (0 : ℝ) ≤ 1 / 2)
    (by norm_num : (1 / 2 : ℝ) + 1 / 2 = 1)
  simpa only [smul_neg, add_neg_cancel] using hmid

/-- On a zero-answer row with complete phase cancellation, the strict
signed test permits nonzero mass exactly below two thirds. Source:
`review/flat_spectrum.md`, *The closest phase on zero-answer rows*. -/
theorem division_zero_centered_avoids_hull_iff (χ : MulChar (ZMod 97) ℂ)
    (hχ : Function.Injective χ) {q : Token} (hq : q ≠ 0) {M : ℝ} (hM : M ≤ 1) :
    ((0 : ℂ), M) ∉ comparisonHull (divisionProbeCode χ) 0 q ↔ M < 2 / 3 := by
  let u := (divisionProbeCode χ q).1
  have hu : ‖u‖ = 1 := divisionProbeCode_nonzero_norm χ hq
  have he : ((0 : ℂ), M) ∈ comparisonHull (divisionProbeCode χ) 0 q ↔ 2 / 3 ≤ M := by
    rw [division_zero_comparisonHull_slice χ hq]
    change (1 / 2 ≤ M ∧ M ≤ 1 ∧ ∃ z ∈ divisionNonzeroPhaseHull χ,
      0 = (1 - M) • u + (2 * M - 1) • z) ↔ _
    constructor
    · rintro ⟨hm, hm', z, hz, hphase⟩
      have hsecond : 0 ≤ 2 * M - 1 := by linarith
      have hphase' : (1 - M) • u = -((2 * M - 1) • z) :=
        eq_neg_of_add_eq_zero_left hphase.symm
      have hn := congrArg norm hphase'
      rw [norm_neg, norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
        abs_of_nonneg (sub_nonneg.mpr hm'), abs_of_nonneg hsecond, hu, mul_one] at hn
      have hbound := mul_le_mul_of_nonneg_left (divisionNonzeroPhaseHull_norm_le χ hz) hsecond
      linarith only [hn, hbound]
    · intro hm
      have hsecond : 0 < 2 * M - 1 := by linarith
      let a : ℝ := (1 - M) / (2 * M - 1)
      have ha : 0 ≤ a := div_nonneg (sub_nonneg.mpr hM) hsecond.le
      have ha' : a ≤ 1 := (div_le_one₀ hsecond).mpr (by linarith)
      have haneg : -u ∈ divisionNonzeroPhaseHull χ := divisionNegPhase_mem_baseHull χ hχ hq
      have hmem := convex_divisionNonzeroPhaseHull χ haneg (division_zero_mem_nonzeroPhaseHull χ hχ)
        ha (sub_nonneg.mpr ha')
        (by ring : a + (1 - a) = 1)
      refine ⟨by linarith, hM, a • (-u), by simpa only [smul_zero, add_zero] using hmem, ?_⟩
      have hm' : (2 * M - 1) * a = 1 - M := by
        rw [mul_comm]
        exact div_mul_cancel₀ _ hsecond.ne'
      rw [smul_smul, hm', smul_neg, add_neg_cancel]
  exact (not_congr he).trans not_le

example (χ : MulChar (ZMod 97) ℂ) :=
  divisionPhase_mem_baseHull χ (q := 1) (by decide)

example (χ : MulChar (ZMod 97) ℂ) :=
  division_zero_avoids_comparisonHull_of_norm χ (wrong := 1) (by decide) (x := (0, 0))
    (by simp)

example : ∃ χ : MulChar (ZMod 97) ℂ, (0 : ℂ) ∈ divisionNonzeroPhaseHull χ := by
  obtain ⟨χ, hχ, _⟩ := exists_divisionCharacter
  exact ⟨χ, division_zero_mem_nonzeroPhaseHull χ hχ⟩

example (χ : MulChar (ZMod 97) ℂ) (x : ℂ × ℝ) (h : x.2 < 1 / 2) :
    ∃ wrong : Token, wrong ≠ 0 ∧ x ∉ comparisonHull (divisionProbeCode χ) 0 wrong := by
  obtain ⟨wrong, hw, _, hx⟩ := (division_zero_avoids_hulls_iff_aligned χ x).mp
    (fun q hq => division_zero_avoids_comparisonHull χ q hq x h)
  exact ⟨wrong, hw, hx⟩

example (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I)) (w : Weights 8 16 4) :=
  division_affineRecovery_iff_aligned_coordinates χ hfive Finset.univ w

example (χ : MulChar (ZMod 97) ℂ) (hχ : Function.Injective χ) :
    ((0 : ℂ), (3 / 5 : ℝ)) ∉ comparisonHull (divisionProbeCode χ) 0 1 :=
  (division_zero_centered_avoids_hull_iff χ hχ (by decide : (1 : Token) ≠ 0)
    (by norm_num)).mpr (by norm_num)

end Transformer.Rotate90.CapriMicro
