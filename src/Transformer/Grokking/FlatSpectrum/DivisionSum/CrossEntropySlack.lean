module

public import Transformer.Grokking.FlatSpectrum.DivisionSum.CrossEntropyThreshold
public import Transformer.Grokking.FlatSpectrum.Training.MarginDirection

/-!
# A unique product of largest margin attracts the trained fits of small weight decay

Source: the task `(a / b + c) mod 97` of `experiments/capri_milli_v3/README.md`; the argument
sharpens `review/flat_spectrum.md`, *Training with cross-entropy*, item XE10, which is about
sequences of trained fits.

Suppose that in the unit ball of the nuclear norm only `target` has the largest margin `μ*`. The
ball is compact and the margin is continuous, so a margin close to `μ*` puts a product close to
`target`: for every neighbourhood there is a `slack > 0` such that the products of the ball with
the margin at least `μ* − slack` lie in it (`exists_slack_of_unique`). Below the
weight decay `decayThreshold` for this slack every trained fit, of any width, has the normalized
margin at least `μ* − slack`. So its direction lies in the neighbourhood
(`exists_decayBound_forall_isDecayedMin_mem`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix Filter Topology Transformer.Grokking.FlatSpectrum.Training

variable {m n S C : Type*} [Fintype m] [Fintype n] [DecidableEq m] [DecidableEq n]
  [Fintype S] [Fintype C] [Nonempty S] [Nontrivial C] {probe : S → C → Matrix m n ℂ}
  {label : S → C} {target : Matrix m n ℂ} {near : Set (Matrix m n ℂ)}

/-- **A margin close to the largest puts a product close to the unique maximizer**: if `target` is
the only product of the unit ball with the largest margin, every neighbourhood of `target`
contains the products of the ball whose margin is at least the largest minus some `slack > 0`. -/
theorem exists_slack_of_unique
    (unique : ∀ Z : Matrix m n ℂ, nuclearNorm Z ≤ 1 →
      margin probe label Z = maxMargin probe label → Z = target)
    (near_mem : near ∈ 𝓝 target) :
    ∃ slack > 0, ∀ Z : Matrix m n ℂ, nuclearNorm Z ≤ 1 →
      maxMargin probe label - slack ≤ margin probe label Z → Z ∈ near := by
  by_contra none
  push Not at none
  choose Z ball margin_ge outside using fun step : ℕ =>
    none (1 / ((step : ℝ) + 1)) (by positivity)
  have : FirstCountableTopology (Matrix m n ℂ) :=
    inferInstanceAs (FirstCountableTopology (m → n → ℂ))
  obtain ⟨limit, -, subsequence, increasing, converges⟩ :=
    (isCompact_setOf_norm_apply_le (m := m) (n := n) 1).tendsto_subseq (x := Z)
      fun step row column => (norm_apply_le_nuclearNorm _ row column).trans (ball step)
  have margins : Tendsto (fun step => margin probe label (Z step)) atTop
      (𝓝 (maxMargin probe label)) := by
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le ?_ tendsto_const_nhds margin_ge
      fun step => margin_le_maxMargin (ball step)
    simpa using tendsto_const_nhds.sub (tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ))
  obtain ⟨limit_ball, limit_margin⟩ := margin_eq_maxMargin_of_tendsto converges
    (fun step => ball (subsequence step)) (margins.comp increasing.tendsto_atTop)
  rw [unique limit limit_ball limit_margin] at converges
  obtain ⟨step, inside⟩ := (converges.eventually_mem near_mem).exists
  exact outside _ inside

/-- **The trained fits of small weight decay point near the unique product of largest margin**: if
some product has a positive margin and `target` is the only product of the unit ball with the
largest margin, then for every neighbourhood of `target` there is a bound on the weight decay
below which every factorization of least weight-decayed cross-entropy, of any width, has its
normalized product in that neighbourhood. -/
theorem exists_decayBound_forall_isDecayedMin_mem (separated : 0 < maxMargin probe label)
    (unique : ∀ Z : Matrix m n ℂ, nuclearNorm Z ≤ 1 →
      margin probe label Z = maxMargin probe label → Z = target)
    (near_mem : near ∈ 𝓝 target) :
    ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound →
      ∀ (k : Type*) [Fintype k] (U : Matrix m k ℂ) (V : Matrix n k ℂ),
        IsDecayedMin (ceLoss probe label) decay U V →
          0 < nuclearNorm (U * Vᴴ) ∧ (nuclearNorm (U * Vᴴ))⁻¹ • (U * Vᴴ) ∈ near := by
  obtain ⟨slack, slack_pos, slack_near⟩ := exists_slack_of_unique unique near_mem
  obtain ⟨competitor, competitor_le, competitor_margin⟩ := exists_margin_eq_maxMargin probe label
  obtain ⟨scale, scale_nonneg, probe_le⟩ := exists_forall_frobeniusSq_le probe
  have smaller_pos := lt_min slack_pos separated
  refine ⟨_, decayThreshold_pos (one_le_wrongCount S C) scale_nonneg separated smaller_pos,
    fun decay decay_pos decay_lt k _ U V trained => ?_⟩
  obtain ⟨norm_pos, margin_ge⟩ := sub_slack_le_margin_of_isDecayedMin scale_nonneg probe_le
    competitor_le (fun sample candidate wrong => competitor_margin ▸ margin_le_gap _ wrong)
    smaller_pos (min_le_right _ _) decay_pos decay_lt trained
  exact ⟨norm_pos, slack_near _ (nuclearNorm_inv_smul_le _)
    ((sub_le_sub_left (min_le_left _ _) _).trans margin_ge)⟩

/-! The witness: one sample of a `1 × 1` product read with the code `±1`, where `1` is the only
product of the unit ball with the largest margin `2`. -/

example := exists_slack_of_unique (probe := signProbe) (label := fun _ => true)
  (fun _ => eq_one_of_margin_signProbe) (Filter.univ_mem)

example := exists_decayBound_forall_isDecayedMin_mem (probe := signProbe)
  (label := fun _ => true) (two_pos.trans_eq maxMargin_signProbe.symm)
  (fun _ => eq_one_of_margin_signProbe) (Filter.univ_mem)

end Transformer.Grokking.FlatSpectrum.DivisionSum
