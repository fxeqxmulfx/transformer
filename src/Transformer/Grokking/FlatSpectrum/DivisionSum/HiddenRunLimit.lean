module

public import Transformer.Grokking.FlatSpectrum.Training.Recovery

/-!
# Small weight decay: trained products come close to a recovered kernel

Source: `review/flat_spectrum.md`, *Training reaches the optimal fit* (added), item WD7, proved
there for the squared loss on the seen cells (`Training.Recovery`). Here the loss `L` is any
continuous nonnegative function whose zeros are the matrices equal to `K` on `Ω`.

A trained fit `U Vᴴ` with weight decay `λ > 0` is compared with the exact fit `K`:

    L (U Vᴴ) + λ ‖U Vᴴ‖_S1 ≤ λ ‖K‖_S1,

as `L K = 0` (`loss_add_nuclearNorm_le_of_isDecayedMin`). So `‖U Vᴴ‖_S1 ≤ ‖K‖_S1` and
`L (U Vᴴ) ≤ λ ‖K‖_S1`. Let `K` be the only matrix of least nuclear norm among those equal to it
on `Ω`. Then matrices of nuclear norm at most `‖K‖_S1` whose loss tends to `0` converge to `K`
(`tendsto_of_loss_tendsto_zero`): they stay in a compact set, and a limit point has loss `0` and
nuclear norm at most `‖K‖_S1`, so it is `K`. Hence every open set around `K` holds the trained
products of all weight decays below some bound, of every width
(`exists_decayBound_mul_conjTranspose_mem`).
-/

@[expose] public section

namespace Transformer.Grokking.FlatSpectrum.DivisionSum

open Matrix Filter Topology
open Transformer.Grokking.FlatSpectrum.Training

variable {m n k : Type*} [Fintype m] [Fintype n] [Fintype k] [DecidableEq n]
  {loss : Matrix m n ℂ → ℝ} {K : Matrix m n ℂ}

/-- **A trained fit against an exact fit** (`review/flat_spectrum.md`, item WD7, for any loss):
for `λ ≥ 0` and `L K = 0`, `L (U Vᴴ) + λ ‖U Vᴴ‖_S1 ≤ λ ‖K‖_S1`. -/
theorem loss_add_nuclearNorm_le_of_isDecayedMin {decay : ℝ} (decay_nonneg : 0 ≤ decay)
    {U : Matrix m k ℂ} {V : Matrix n k ℂ} (minimum : IsDecayedMin loss decay U V)
    (exact_fit : loss K = 0) :
    loss (U * Vᴴ) + decay * nuclearNorm (U * Vᴴ) ≤ decay * nuclearNorm K := by
  have compared := minimum.add_nuclearNorm_le decay_nonneg K
  rwa [exact_fit, zero_add] at compared

/-- The `1 × 1` kernel `1` at `λ = ¾`: the trained product `¼` against the exact fit `1`. -/
example := loss_add_nuclearNorm_le_of_isDecayedMin (K := 1) (by norm_num)
  (isDecayedMin_one_sub (s := 1 / 2) (by norm_num) (by norm_num))
  (fitLoss_eq_zero_iff.mpr fun _ _ => rfl)

variable [DecidableEq m] {Ω : Set (m × n)}

/-- **Vanishing loss below `‖K‖_S1` forces convergence to a recovered kernel**
(`review/flat_spectrum.md`, item WD7, for any continuous loss that vanishes only at the matrices
equal to `K` on `Ω`): if `K` is the only matrix of least nuclear norm among those equal to it on
`Ω`, matrices of nuclear norm at most `‖K‖_S1` whose loss tends to `0` converge to `K`. -/
theorem tendsto_of_loss_tendsto_zero (continuous_loss : Continuous loss)
    (zeros : ∀ X, loss X = 0 → ∀ cell ∈ Ω, X cell.1 cell.2 = K cell.1 cell.2)
    (recovery : ∀ X ∈ {X : Matrix m n ℂ | ∀ cell ∈ Ω, X cell.1 cell.2 = K cell.1 cell.2},
      (IsMinOn nuclearNorm {X | ∀ cell ∈ Ω, X cell.1 cell.2 = K cell.1 cell.2} X ↔ X = K))
    {products : ℕ → Matrix m n ℂ}
    (loss_limit : Tendsto (fun index => loss (products index)) atTop (𝓝 0))
    (norm_bound : ∀ index, nuclearNorm (products index) ≤ nuclearNorm K) :
    Tendsto products atTop (𝓝 K) := by
  have least := (recovery K fun _ _ => rfl).mpr rfl
  have : FirstCountableTopology (Matrix m n ℂ) :=
    inferInstanceAs (FirstCountableTopology (m → n → ℂ))
  refine tendsto_of_subseq_tendsto fun subsequence subsequence_limit => ?_
  obtain ⟨X, -, extraction, extraction_mono, X_limit⟩ :=
    (isCompact_setOf_norm_apply_le (nuclearNorm K)).tendsto_subseq
      (x := fun index => products (subsequence index)) fun index row column =>
        (norm_apply_le_nuclearNorm _ row column).trans (norm_bound _)
  have X_fits : ∀ cell ∈ Ω, X cell.1 cell.2 = K cell.1 cell.2 :=
    zeros X (tendsto_nhds_unique ((continuous_loss.tendsto X).comp X_limit)
      (loss_limit.comp (subsequence_limit.comp extraction_mono.tendsto_atTop)))
  have X_norm : nuclearNorm X ≤ nuclearNorm K := by
    obtain ⟨Z, contraction, trace_eq⟩ := exists_isContraction_trace_eq X
    have pairing_limit : Tendsto
        (fun index => pairing Z (products (subsequence (extraction index)))) atTop
        (𝓝 (pairing Z X)) :=
      ((continuous_pairing (f := fun _ : Matrix m n ℂ => Z) (g := fun Y => Y) continuous_const
        continuous_id).tendsto X).comp X_limit
    have pairing_eq : pairing Z X = nuclearNorm X := by rw [pairing, trace_eq, Complex.ofReal_re]
    rw [pairing_eq] at pairing_limit
    exact le_of_tendsto' pairing_limit fun index => ((Complex.re_le_norm _).trans
      (norm_trace_le_nuclearNorm contraction _)).trans (norm_bound _)
  have X_eq : X = K := (recovery X X_fits).mp
    (isMinOn_iff.mpr fun Y Y_fits => X_norm.trans (isMinOn_iff.mp least Y Y_fits))
  exact ⟨extraction, X_eq ▸ X_limit⟩

/-- **Small weight decay brings every trained product close to a recovered kernel**
(`review/flat_spectrum.md`, item WD7): let the loss be continuous, nonnegative and zero exactly
at the matrices equal to `K` on `Ω`, and let `K` be the only matrix of least nuclear norm among
those. Every open set around `K` then has a bound such that for every weight decay below it the
products of all decayed minima, of every width, lie in the set. -/
theorem exists_decayBound_mul_conjTranspose_mem (continuous_loss : Continuous loss)
    (nonneg : ∀ X, 0 ≤ loss X)
    (zeros : ∀ X, loss X = 0 ↔ ∀ cell ∈ Ω, X cell.1 cell.2 = K cell.1 cell.2)
    (recovery : ∀ X ∈ {X : Matrix m n ℂ | ∀ cell ∈ Ω, X cell.1 cell.2 = K cell.1 cell.2},
      (IsMinOn nuclearNorm {X | ∀ cell ∈ Ω, X cell.1 cell.2 = K cell.1 cell.2} X ↔ X = K))
    {target : Set (Matrix m n ℂ)} (target_open : IsOpen target) (K_mem : K ∈ target) :
    ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound →
      ∀ {width : Type*} [Fintype width] (U : Matrix m width ℂ) (V : Matrix n width ℂ),
        IsDecayedMin loss decay U V → U * Vᴴ ∈ target := by
  have near : ∃ decayBound > 0, ∀ decay, 0 < decay → decay < decayBound → ∀ X,
      loss X + decay * nuclearNorm X ≤ decay * nuclearNorm K → X ∈ target := by
    by_contra none
    push Not at none
    choose decays decays_pos decays_lt products products_le products_notMem using
      fun index : ℕ => none (1 / ((index : ℝ) + 1)) (by positivity)
    have decays_limit : Tendsto decays atTop (𝓝 0) :=
      squeeze_zero (fun index => (decays_pos index).le) (fun index => (decays_lt index).le)
        tendsto_one_div_add_atTop_nhds_zero_nat
    have norm_bound (index : ℕ) : nuclearNorm (products index) ≤ nuclearNorm K :=
      le_of_mul_le_mul_left (by linarith [products_le index, nonneg (products index)])
        (decays_pos index)
    have loss_bound (index : ℕ) : loss (products index) ≤ decays index * nuclearNorm K := by
      linarith [products_le index,
        mul_nonneg (decays_pos index).le (nuclearNorm_nonneg (products index))]
    have products_limit := tendsto_of_loss_tendsto_zero continuous_loss
      (fun X => (zeros X).mp) recovery (squeeze_zero (fun index => nonneg _) loss_bound
        (by simpa using decays_limit.mul_const (nuclearNorm K))) norm_bound
    obtain ⟨index, mem⟩ := (products_limit.eventually (target_open.mem_nhds K_mem)).exists
    exact products_notMem index mem
  obtain ⟨decayBound, decayBound_pos, bound⟩ := near
  exact ⟨decayBound, decayBound_pos, fun decay decay_pos decay_lt _ _ U V minimum =>
    bound decay decay_pos decay_lt _ (loss_add_nuclearNorm_le_of_isDecayedMin decay_pos.le minimum
      ((zeros K).mpr fun _ _ => rfl))⟩

/-! The witness: with every cell seen, `K` is the only matrix equal to it on the seen cells, so
the squared loss on all cells recovers it. -/

omit [DecidableEq m] in
/-- With every cell seen, `K` is the only fit, hence the only one of least nuclear norm. -/
lemma recovery_univ (K : Matrix m n ℂ) : ∀ X ∈ {X : Matrix m n ℂ |
    ∀ cell ∈ (Set.univ : Set (m × n)), X cell.1 cell.2 = K cell.1 cell.2},
    (IsMinOn nuclearNorm {X | ∀ cell ∈ (Set.univ : Set (m × n)),
      X cell.1 cell.2 = K cell.1 cell.2} X ↔ X = K) := by
  have only (X : Matrix m n ℂ) (fits : ∀ cell ∈ (Set.univ : Set (m × n)),
      X cell.1 cell.2 = K cell.1 cell.2) : X = K :=
    Matrix.ext fun row column => fits (row, column) (Set.mem_univ _)
  exact fun X fits => ⟨fun _ => only X fits, fun equal =>
    isMinOn_iff.mpr fun Y Y_fits => by rw [equal, only Y Y_fits]⟩

example := tendsto_of_loss_tendsto_zero (Ω := Set.univ) (K := (1 : Matrix (Fin 2) (Fin 2) ℂ))
  (continuous_fitLoss Set.univ 1) (fun _ => fitLoss_eq_zero_iff.mp) (recovery_univ 1)
  (products := fun _ => 1) (by simp [fitLoss, mask, frobeniusSq]) fun _ => le_rfl

/-- Trained fits of the `2 × 2` identity from all its cells come within `1` of it. -/
example := exists_decayBound_mul_conjTranspose_mem (Ω := Set.univ)
  (K := (1 : Matrix (Fin 2) (Fin 2) ℂ)) (continuous_fitLoss Set.univ 1)
  (fitLoss_nonneg Set.univ 1) (fun _ => fitLoss_eq_zero_iff) (recovery_univ 1)
  (target := {X | ‖X 0 0 - 1‖ < 1})
  (isOpen_lt ((continuous_id.matrix_elem 0 0).sub continuous_const).norm continuous_const)
  (by simp)

end Transformer.Grokking.FlatSpectrum.DivisionSum
