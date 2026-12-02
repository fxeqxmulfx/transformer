module

public import Transformer.Rotate90.CapriMicro.DivisionLossBounds
public import Transformer.Rotate90.CapriMicro.BlockMargins
public import Transformer.Rotate90.CapriMini.Total

/-!
# A suboptimal invariant state for the Capri Micro AdamW update

Source: `review/flat_spectrum.md`, *From the joint code to Capri Micro*,
stage 2, *Minibatch AdamW on the same split*, and WD13. With a zero tied
embedding the normalized input, hidden states, logits, and every row
gradient vanish, even when the FFN weights are nonzero. The all-zero
native AdamW state then retains zero weights on every minibatch while
the optimizer clock and sampler advance. The independently proved
expressivity witness has lower cross-entropy on every division row.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Landscape.Neural (crossEntropy dense rmsNorm rotate90 sum_exp_pos tiedInput tiedReadout)
open Grokking.AdamW (scalar_native_zero_step zeroScalarStateAt)

namespace CapriNorm

variable {pairs ffnWidth depth : ℕ+}

private theorem rows_zero :
    rows (0 : Weights pairs ffnWidth depth) = 0 := by
  ext q i
  simp [rows, CapriMini.Projected.embedding, rmsNorm]

/-- With a zero tied table, the bias-free residual stack leaves its
zero input unchanged in the exact mask-675 forward pass. -/
theorem hidden_eq_zero_of_rows_eq_zero (w : Weights pairs ffnWidth depth)
    (hrows : rows w = 0) (a b : Token) : hidden w a b = 0 := by
  rw [hidden_eq_fold, hrows]
  have hinput : tiedInput (0 : Token → Channel pairs → ℝ) a b = 0 := by
    ext i
    simp [tiedInput, rotate90]
  rw [hinput]
  let step (x : Channel pairs → ℝ)
      (block : Scale.ProjectedLayer (Channel pairs) (Inner ffnWidth)) : Channel pairs → ℝ :=
    fun i => x i + CapriMini.residualGain depth * rmsNorm CapriMini.epsilon
      (dense block.down (rmsNorm CapriMini.epsilon (fun j => max 0 (dense block.up x j)))) i
  change (layers w).foldl step 0 = 0
  have hs (block : Scale.ProjectedLayer (Channel pairs) (Inner ffnWidth)) : step 0 block = 0 := by
    ext i
    simp [step, dense, rmsNorm]
  induction layers w with
  | nil => rfl
  | cons block blocks ih => rw [List.foldl_cons, hs, ih]

example := hidden_eq_zero_of_rows_eq_zero (0 : Weights 8 16 4) rows_zero 0 1

private theorem l2_le_zero_imp {ι : Type*} [Fintype ι] (x : ι → ℝ) (h : l2 x ≤ 0) :
    x = 0 := by
  have hz : (WithLp.toLp 2 x : EuclideanSpace ℝ ι) = 0 :=
    norm_eq_zero.mp (le_antisymm h (l2_nonneg x))
  funext i
  exact congrArg (fun v : EuclideanSpace ℝ ι => WithLp.ofLp v i) hz

private theorem frobenius_le_zero_imp {ι κ : Type*} [Fintype ι] [Fintype κ]
    (x : ι → κ → ℝ) (h : frobenius x ≤ 0) : x = 0 := by
  have hz := l2_le_zero_imp (fun ij : ι × κ => x ij.1 ij.2) h
  funext i j
  exact congrFun hz (i, j)

/-- Every parameter cotangent vanishes when the normalized tied table
is zero. This uses the mask-675 reverse pass, including the readout and
both operand contributions to the embedding. -/
theorem rowGradient_eq_zero_of_rows_eq_zero (w : Weights pairs ffnWidth depth)
    (hrows : rows w = 0) (a b target : Token) : rowGradient w a b target = 0 := by
  let d := rowLossCotangent w a b target
  have hhidden : l2 (hidden w a b) = 0 := by
    rw [hidden_eq_zero_of_rows_eq_zero w hrows a b]
    simp [l2_eq]
  have htable : frobenius (rows w) = 0 := by rw [hrows]; simp [frobenius_eq]
  funext i
  rcases i with ⟨q, i⟩ | ⟨j, ⟨i, k⟩ | ⟨k, i⟩⟩
  · have h := embeddingPullback_bound w a b d q
    dsimp only at h
    have hz := l2_le_zero_imp (embeddingPullback w a b d q) (by
      simpa only [hhidden, htable, zero_mul, mul_zero, add_zero, zero_div] using h)
    exact congrFun hz i
  · have h := (layerPullback_bounds w a b d j).1
    dsimp only [d] at h
    have hz := frobenius_le_zero_imp (layerPullback w a b d j).up (by
      simpa only [htable, zero_mul, mul_zero] using h)
    exact congrFun (congrFun hz i) k
  · have h := (layerPullback_bounds w a b d j).2
    dsimp only [d] at h
    have hz := frobenius_le_zero_imp (layerPullback w a b d j).down (by
      simpa only [htable, zero_mul, mul_zero] using h)
    exact congrFun (congrFun hz k) i

example := rowGradient_eq_zero_of_rows_eq_zero (0 : Weights 8 16 4) rows_zero 0 1 0

/-- A zero tied table forces all logits to tie on the same input. -/
theorem logits_eq_zero_of_rows_eq_zero (w : Weights pairs ffnWidth depth)
    (hrows : rows w = 0) (a b : Token) : logits w a b = 0 := by
  ext q
  simp [logits, hrows, tiedReadout]

example := logits_eq_zero_of_rows_eq_zero (0 : Weights 8 16 4) rows_zero 0 1

end CapriNorm

/-- The exact division minibatch update leaves zero weights and zero
buffers invariant while still consuming a batch and advancing the clock.
The statement holds for every rate and sampler. -/
theorem divisionAdamW_zero_step (rate : ℝ) (completed clock : ℕ)
    (s : DivisionAdamWState) (hs : ∀ i, s.optimizer i = zeroScalarStateAt clock) :
    ∃ next, divisionAdamWStepWithRate rate completed s = some next ∧
      next.table = s.table ∧ ∀ i, next.optimizer i = zeroScalarStateAt (clock + 1) := by
  obtain ⟨⟨sampler, batch⟩, hbatch⟩ :=
    CapriMini.scheduledBatch_total CapriMini.fullTraining completed s.table s.sampler
  have hw : s.weights = 0 := by
    funext i
    rw [DivisionAdamWState.weights, hs i]
    rfl
  have hg (a b target : Token) : CapriNorm.rowGradient s.weights a b target = 0 := by
    rw [hw]
    exact CapriNorm.rowGradient_eq_zero_of_rows_eq_zero _ CapriNorm.rows_zero a b target
  refine ⟨{ s with sampler, optimizer := fun _ => zeroScalarStateAt (clock + 1) }, ?_, rfl, fun _ => rfl⟩
  simp [divisionAdamWStepWithRate, hbatch, hg, hs, scalar_native_zero_step]

example (table : Vector (Fin 9312) 9312) (sampler : Reference.Shuffle CapriMini.fullTraining.rows) :=
  divisionAdamW_zero_step (1 / 1000) 2000 2000 ⟨table, sampler, fun _ => zeroScalarStateAt 2000⟩
    (fun _ => rfl)

/-- The zero state is suboptimal for the loss of every division row.
The loss there is `log 97`, and the positive-margin witness of stage 2
has strictly smaller loss at every row. -/
theorem division_zero_suboptimal :
    ∃ good : Weights 8 16 4, ∀ (a : Token) (b : Fin 96),
      CapriNorm.rowGradient (0 : Weights 8 16 4) a (divisionDenominator b)
        (division97Label a (divisionDenominator b)) = 0 ∧
      divisionRowLoss good a b < divisionRowLoss 0 a b := by
  obtain ⟨w, margin, hm, hw⟩ := fourBlock_division97_positiveMargin
  refine ⟨w, fun a b => ⟨CapriNorm.rowGradient_eq_zero_of_rows_eq_zero _ CapriNorm.rows_zero _ _ _, ?_⟩⟩
  let z := CapriNorm.logits w a (divisionDenominator b)
  let y := division97Label a (divisionDenominator b)
  have hb : divisionDenominator b ≠ 0 := by
    intro h
    have hv := congrArg Fin.val h
    change b.val + 1 = 0 at hv
    omega
  have hstrict (q : Token) (hq : q ≠ y) : Real.exp (z q - z y) < 1 :=
    Real.exp_lt_one_iff.mpr (by linarith [hw a (divisionDenominator b) hb q hq])
  obtain ⟨q, hq⟩ := exists_ne y
  have hsum : (∑ q : Token, Real.exp (z q - z y)) < 97 := by
    calc
      _ < ∑ _ : Token, (1 : ℝ) := Finset.sum_lt_sum (fun j _ => by
        by_cases hj : j = y
        · simp [hj]
        · exact (hstrict j hj).le) ⟨q, Finset.mem_univ q, hstrict q hq⟩
      _ = _ := by simp [Token, CapriMini.Token]
  have hzero : divisionRowLoss 0 a b = Real.log 97 := by
    unfold divisionRowLoss
    rw [CapriNorm.logits_eq_zero_of_rows_eq_zero _ CapriNorm.rows_zero]
    simp [crossEntropy, Token, CapriMini.Token]
  rw [hzero]
  change crossEntropy z y < Real.log 97
  unfold crossEntropy
  rw [← Real.log_exp (z y), ← Real.log_div (sum_exp_pos z y).ne' (Real.exp_ne_zero _),
    Finset.sum_div]
  simp_rw [← Real.exp_sub]
  exact Real.log_lt_log (sum_exp_pos (fun q => z q - z y) y) hsum

/-- The summed training loss on any nonempty split is also suboptimal
at the stationary zero state. The native row gradients vanish before
any averaging, so no minibatch order can generate a direction there. -/
theorem division_zero_suboptimal_on (observed : Finset (Token × Fin 96))
    (hne : observed.Nonempty) :
    ∃ good : Weights 8 16 4,
      (∀ i : Coordinate 8 16 4, (∑ cell ∈ observed,
        CapriNorm.rowGradient 0 cell.1 (divisionDenominator cell.2)
          (division97Label cell.1 (divisionDenominator cell.2)) i) = 0) ∧
      (∑ cell ∈ observed, divisionRowLoss good cell.1 cell.2) <
        ∑ cell ∈ observed, divisionRowLoss 0 cell.1 cell.2 := by
  obtain ⟨good, hg⟩ := division_zero_suboptimal
  obtain ⟨cell, hcell⟩ := hne
  refine ⟨good, fun i => Finset.sum_eq_zero (fun c _ => congrFun (hg c.1 c.2).1 i),
    Finset.sum_lt_sum (fun c _ => (hg c.1 c.2).2.le) ⟨cell, hcell, (hg cell.1 cell.2).2⟩⟩

example := division_zero_suboptimal_on {(0, 0)} (Finset.singleton_nonempty _)

end Transformer.Rotate90.CapriMicro
