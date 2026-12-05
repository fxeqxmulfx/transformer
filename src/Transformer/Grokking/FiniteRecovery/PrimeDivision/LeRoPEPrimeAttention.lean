module

public import Transformer.Grokking.FiniteRecovery.PrimeDivision.AttentionLawComparison
public import Transformer.MHC.PeriRMS.Scores
public import Transformer.Capri.Defs

/-!
# A sampled LeRoPE, Q/K RMSNorm and SSMax head

Capri.Block normalizes the projected query and keys before their
position-dependent rotations and uses the learned scale times
log(i + e)/sqrt(d) on zero-based query row i. We hold this head fixed and sample independent
signed prime-product keys. The shifted exponential preserves all
normalized weights and gives a unit bound for Bernstein's inequality.
-/

@[expose] public section

open Finset MeasureTheory ProbabilityTheory Transformer.MHC.PeriRMS
open scoped ENNReal

namespace Transformer.Grokking.FiniteRecovery

local notation "Units97" => (ZMod 97)ˣ
local notation "Head" => Transformer.EucSpace
local instance (priority := 2000) instLeRoPEUnitsSpace97 : MeasurableSpace Units97 :=
  unitQuotientMeasurableSpace97

/-- The real Capri head score with Q/K RMSNorm, learned rotary frequencies,
and the learned SSMax scale. Compare Capri.positionedHead and Capri.headScores. -/
noncomputable def primeLeRoPESSMaxQKScore97 {d : ℕ} (eps scale : ℝ)
    (θ : Fin (d / 2) → ℝ) (query : Head d) (key : Units97 → Head d)
    (i : ℕ) (j : Fin (i + 1)) (q : Units97) : ℝ :=
  Transformer.Capri.ssmaxRowLog i * ((scale / Real.sqrt (d : ℝ)) *
    inner ℝ (rotatedQK eps (fun k => (i : ℝ) * θ k) query)
      (rotatedQK eps (fun k => (j.val : ℝ) * θ k) (key q)))

/-- Q/K RMS bounds the absolute score at the square-root head gain. -/
theorem abs_primeLeRoPESSMaxQKScore97_le {d : ℕ} (hd : 0 < d) {eps : ℝ} (he : 0 < eps)
    (scale : ℝ) (θ : Fin (d / 2) → ℝ) (query : Head d) (key : Units97 → Head d)
    (i : ℕ) (j : Fin (i + 1)) (q : Units97) :
    |primeLeRoPESSMaxQKScore97 eps scale θ query key i j q| ≤
      Transformer.Capri.ssmaxRowLog i * (|scale| * Real.sqrt (d : ℝ)) := by
  have hd' : 0 < (d : ℝ) := Nat.cast_pos.mpr hd
  have hs := Real.sqrt_pos.mpr hd'
  have hco : |scale / Real.sqrt (d : ℝ)| * (d : ℝ) = |scale| * Real.sqrt (d : ℝ) := by
    rw [abs_div, abs_of_pos hs]
    field_simp [hs.ne']
    rw [Real.sq_sqrt hd'.le]
  have hlog : 0 ≤ Transformer.Capri.ssmaxRowLog i :=
    (by norm_num : (0 : ℝ) ≤ 1).trans (Transformer.Capri.one_le_ssmaxRowLog i)
  rw [primeLeRoPESSMaxQKScore97, abs_mul, abs_of_nonneg hlog, ← hco]
  exact mul_le_mul_of_nonneg_left (normalized_score eps (scale / Real.sqrt (d : ℝ)) he hd
    (fun k => (i : ℝ) * θ k) (fun k => (j.val : ℝ) * θ k) query (key q)) hlog

/-- Subtract the same score envelope from all logits before exponentiation. -/
noncomputable def primeLeRoPESSMaxQKWeight97 {d : ℕ} (eps scale : ℝ)
    (θ : Fin (d / 2) → ℝ) (query : Head d) (key : Units97 → Head d)
    (i : ℕ) (j : Fin (i + 1)) (q : Units97) : ℝ :=
  Real.exp (primeLeRoPESSMaxQKScore97 eps scale θ query key i j q -
    Transformer.Capri.ssmaxRowLog i * (|scale| * Real.sqrt (d : ℝ)))

/-- The common exponential shift leaves the exact normalized head output unchanged. -/
theorem primeLeRoPESSMaxQKWeight97_ratio_eq {d : ℕ} (eps scale : ℝ)
    (θ : Fin (d / 2) → ℝ) (query : Head d) (key : Units97 → Head d)
    (i : ℕ) (keys : Fin (i + 1) → Units97) (V : Fin (i + 1) → ℝ) :
    let W := fun j => primeLeRoPESSMaxQKWeight97 eps scale θ query key i j (keys j)
    let E := fun j => Real.exp (primeLeRoPESSMaxQKScore97 eps scale θ query key i j (keys j))
    ((∑ j, W j * V j) / ∑ j, W j) = (∑ j, E j * V j) / ∑ j, E j := by
  dsimp only
  let C := Real.exp (-(Transformer.Capri.ssmaxRowLog i * (|scale| * Real.sqrt (d : ℝ))))
  let E (j : Fin (i + 1)) := Real.exp (primeLeRoPESSMaxQKScore97 eps scale θ query key i j (keys j))
  have hW (j : Fin (i + 1)) :
      primeLeRoPESSMaxQKWeight97 eps scale θ query key i j (keys j) = C * E j := by
    dsimp only [primeLeRoPESSMaxQKWeight97, C, E]
    rw [sub_eq_add_neg, Real.exp_add, mul_comm]
  simp_rw [hW, mul_assoc, ← Finset.mul_sum]
  exact mul_div_mul_left _ _ (Real.exp_pos _).ne'

/-- The shifted weights are positive and at most one. -/
theorem primeLeRoPESSMaxQKWeight97_bounds {d : ℕ} (hd : 0 < d) {eps : ℝ} (he : 0 < eps)
    (scale : ℝ) (θ : Fin (d / 2) → ℝ) (query : Head d) (key : Units97 → Head d)
    (i : ℕ) (j : Fin (i + 1)) (q : Units97) :
    primeLeRoPESSMaxQKWeight97 eps scale θ query key i j q ∈ Set.Ioc (0 : ℝ) 1 := by
  unfold primeLeRoPESSMaxQKWeight97
  refine ⟨Real.exp_pos _, Real.exp_le_one_iff.mpr (sub_nonpos.mpr ?_)⟩
  exact (le_abs_self _).trans (abs_primeLeRoPESSMaxQKScore97_le hd he scale θ query key i j q)

/-- The deviation radius that makes four Bernstein tails add to at most δ. -/
noncomputable def attentionBernsteinThreshold (S δ : ℝ) : ℝ :=
  Real.sqrt (2 * S * Real.log (4 / δ)) + 2 * Real.log (4 / δ) / 3

private theorem attentionBernsteinThreshold_bound {S δ : ℝ} (hS : 0 < S)
    (hδ : δ ∈ Set.Ioo (0 : ℝ) 1) :
    0 < attentionBernsteinThreshold S δ ∧
      4 * Real.exp (-(attentionBernsteinThreshold S δ) ^ 2 /
        (2 * (S + attentionBernsteinThreshold S δ / 3))) ≤ δ := by
  let L := Real.log (4 / δ)
  let y := Real.sqrt (2 * S * L)
  have hL : 0 < L := Real.log_pos ((lt_div_iff₀ hδ.1).mpr (by linarith [hδ.2]))
  have hy : 0 ≤ y := Real.sqrt_nonneg _
  have hy₂ : y ^ 2 = 2 * S * L := Real.sq_sqrt (by positivity)
  let t := y + 2 * L / 3
  have ht : 0 < t := by dsimp [t]; linarith
  have hD : 0 < 2 * (S + t / 3) := by positivity
  have hs : 2 * (S + t / 3) * L ≤ t ^ 2 := by
    dsimp only [t]
    nlinarith only [hy₂, mul_nonneg hy hL.le]
  have he : -t ^ 2 / (2 * (S + t / 3)) ≤ -L := by
    apply (div_le_iff₀ hD).mpr
    calc
      _ ≤ -(2 * (S + t / 3) * L) := neg_le_neg hs
      _ = _ := by ring
  refine ⟨ht, (mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr he) (by norm_num)).trans_eq ?_⟩
  dsimp only [L]
  rw [Real.exp_neg, Real.exp_log (div_pos (by norm_num) hδ.1)]
  field_simp

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

/-- A fixed LeRoPE + SSMax + Q/K RMSNorm head on independent signed
prime-product keys differs from the uniform-law population head by
the arithmetic bias plus the self-normalized sampling radius.
The sample-size condition concerns the sum of expected shifted weights. -/
theorem measureReal_primeLeRoPESSMaxQK_deviation_le {d n : ℕ} (hd : 0 < d) (hn : 0 < n)
    {eps x : ℝ} (he : 0 < eps) (hx : 2 ≤ x) (hε : primeDivisionRelativeError97 1 x < 1)
    (scale : ℝ) (θ : Fin (d / 2) → ℝ) (query : Head d) (key : Units97 → Head d)
    (i : ℕ) (draw : Fin (i + 1) → Ω → Units97) (invert : Fin (i + 1) → Fin n → Bool)
    (hm : ∀ j, Measurable (draw j)) (hind : iIndepFun draw μ)
    (hLaw : ∀ j q, μ.real {ω | draw j ω = q} = primeSignedProductFrequency97 x n (invert j) q)
    (V : Fin (i + 1) → Units97 → ℝ) (hV : ∀ j q, V j q ∈ Set.Icc (0 : ℝ) 1)
    {δ : ℝ} (hδ : δ ∈ Set.Ioo (0 : ℝ) 1) :
    let W := primeLeRoPESSMaxQKWeight97 eps scale θ query key i
    let S := ∑ j, ∫ ω, W j (draw j ω) ∂μ
    let t := attentionBernsteinThreshold S δ
    let η := primeDivisionRelativeError97 1 x ^ n
    t ≤ S / 2 →
      μ.real {ω | 4 * t / S + 2 * η / (1 - η) <
        |((∑ j, W j (draw j ω) * V j (draw j ω)) / ∑ j, W j (draw j ω)) -
          uniformQuotientAttention97 W V|} ≤ δ := by
  dsimp only
  intro hSmall
  let W := primeLeRoPESSMaxQKWeight97 eps scale θ query key i
  let S := ∑ j, ∫ ω, W j (draw j ω) ∂μ
  let t := attentionBernsteinThreshold S δ
  let η := primeDivisionRelativeError97 1 x ^ n
  have hε₀ := (abs_nonneg _).trans (abs_primeDivisionFrequency97_le 1 1 x)
  have hη₀ : 0 ≤ η := pow_nonneg hε₀ _
  have hη : η < 1 := pow_lt_one₀ hε₀ hε hn.ne'
  have hp (j : Fin (i + 1)) (q : Units97) :
      |96 * primeSignedProductFrequency97 x n (invert j) q - 1| ≤ η :=
    abs_primeSignedProductFrequency97_relative_le hx hn (invert j) q
  have hW (j : Fin (i + 1)) (q : Units97) : W j q ∈ Set.Icc (0 : ℝ) 1 :=
    ⟨(primeLeRoPESSMaxQKWeight97_bounds hd he scale θ query key i j q).1.le,
      (primeLeRoPESSMaxQKWeight97_bounds hd he scale θ query key i j q).2⟩
  have hL : 0 < Real.log (4 / δ) := Real.log_pos ((lt_div_iff₀ hδ.1).mpr (by linarith [hδ.2]))
  have ht : 0 < t := by dsimp [t, attentionBernsteinThreshold]; positivity
  have hS : 0 < S := by change t ≤ S / 2 at hSmall; linarith
  exact (measureReal_primeQuotientAttention_deviation_le draw hm hind _ W V hLaw hW hV
    hη₀ hη hp ht hSmall).trans (attentionBernsteinThreshold_bound hS hδ).2

example := abs_primeLeRoPESSMaxQKScore97_le (d := 2) (by decide) (eps := 1 / 1000000)
  (by norm_num) 1 (fun _ => 1) 0 (fun _ => 0) 1 0 1

end Transformer.Grokking.FiniteRecovery
