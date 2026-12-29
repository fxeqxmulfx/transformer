module

public import Transformer.CapriMilli.V7.Writers

/-!
# The scale of an individual projection and of a residual read

Field Notes, *Normalize on write, scale on read*, “How can attention start
as addition?” and “What if the two arrows live in a matrix?”. The finite
sample assumption below is the exact second-moment version of the article's
uncorrelated, centered inputs of unit variance. The conclusions concern
the forward map. They impose no distributional assumption on trained runs.
-/

@[expose] public noncomputable section

namespace Transformer.CapriMilli.V7

open AttentionResiduals (attend depthWeight depthPartition)

variable {width inputs outputs : ℕ}

/-- A nonzero column becomes a unit direction. Source: `directions.kernite`,
`measure_column` and `apply_column`. -/
theorem direction_unit (column : Vector outputs)
    (positive : 0 < ∑ index, column index ^ 2) :
    ∑ index, direction column index ^ 2 = 1 := by
  simp only [direction, div_pow, Real.sq_sqrt positive.le]
  rw [← Finset.sum_div, div_self positive.ne']

example : 0 < ∑ index : Fin 2, (![3, 4] : Vector 2) index ^ 2 := by
  norm_num [Fin.sum_univ_two]

/-- Positive rescaling of a stored column leaves its direction unchanged,
including the zero vector. Source: Field Notes, “What if the two arrows
live in a matrix?”. -/
theorem direction_rescale (column : Vector outputs) (scale : ℝ) (positive : 0 < scale) :
    direction (fun index => scale * column index) = direction column := by
  funext channel
  simp only [direction, mul_pow, ← Finset.mul_sum]
  rw [Real.sqrt_mul (sq_nonneg scale), Real.sqrt_sq positive.le,
    mul_div_mul_left _ _ positive.ne']

example : (0 : ℝ) < 3 := by norm_num

/-- The same invariance holds for a separate positive multiplier per
input, before any gate gain. Source: Field Notes, column projection rule. -/
theorem project_rescale (columns : Columns inputs outputs) (scale : Vector inputs)
    (positive : ∀ index, 0 < scale index) (input : Vector inputs) :
    project (fun index channel => scale index * columns index channel) input =
      project columns input := by
  funext channel
  unfold project
  simp_rw [direction_rescale _ _ (positive _)]

example : ∀ index : Fin 3, 0 < (index.val : ℝ) + 1 := by
  intro index
  positivity

variable {Sample : Type} [Fintype Sample]

/-- Expanding one output coordinate leaves only diagonal terms when the
empirical Gram matrix is a multiple of the identity. Source: Field Notes,
“What if the two arrows live in a matrix?”, cross-term calculation. -/
theorem sum_squared_read (samples : Sample → Vector inputs) (coefficients : Vector inputs)
    (moments : ∀ first second, ∑ sample, samples sample first * samples sample second =
      if first = second then (Fintype.card Sample : ℝ) else 0) :
    ∑ sample, (∑ index, samples sample index * coefficients index) ^ 2 =
      Fintype.card Sample * ∑ index, coefficients index ^ 2 := by
  simp only [sq, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl ?_
  intro first _
  rw [Finset.sum_comm]
  have entry (second : Fin inputs) :
      (∑ sample, samples sample second * coefficients second *
        (samples sample first * coefficients first)) =
      (if first = second then (Fintype.card Sample : ℝ) else 0) *
        (coefficients first * coefficients second) := by
    rw [← moments, Finset.sum_mul]
    exact Finset.sum_congr rfl (fun sample _ => by ring)
  simp_rw [entry, ite_mul, zero_mul]
  rw [Finset.sum_ite_eq]
  simp

example : ∀ first second : Fin 1,
    ∑ sample : Fin 2, (if sample.val = 0 then (1 : ℝ) else -1) *
      (if sample.val = 0 then 1 else -1) =
    if first = second then (Fintype.card (Fin 2) : ℝ) else 0 := by
  intro first second
  fin_cases first
  fin_cases second
  norm_num [Fin.sum_univ_two]

/-- The factor √(outputs/inputs) gives mean square one across samples
and output coordinates, expressed without division by the sample count.
Source: Field Notes, “What if the two arrows live in a matrix?”. -/
theorem project_energy (columns : Columns inputs outputs) (samples : Sample → Vector inputs)
    (nonempty : 0 < inputs)
    (positive : ∀ index, 0 < ∑ channel, columns index channel ^ 2)
    (moments : ∀ first second, ∑ sample, samples sample first * samples sample second =
      if first = second then (Fintype.card Sample : ℝ) else 0) :
    ∑ sample, ∑ channel, project columns (samples sample) channel ^ 2 =
      (Fintype.card Sample : ℝ) * outputs := by
  have scale : 0 ≤ (outputs : ℝ) / inputs := by positivity
  have count : (inputs : ℝ) ≠ 0 := by positivity
  rw [Finset.sum_comm]
  simp only [project, mul_pow, Real.sq_sqrt scale, ← Finset.mul_sum]
  have perChannel (channel : Fin outputs) := sum_squared_read samples
    (fun index => direction (columns index) channel) moments
  simp_rw [perChannel]
  rw [← Finset.mul_sum, Finset.sum_comm]
  simp_rw [direction_unit _ (positive _)]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp

example : 0 < 1 ∧
    (∀ index : Fin 1, 0 < ∑ channel : Fin 2, ((fun _ _ => (1 : ℝ)) index channel) ^ 2) ∧
    (∀ first second : Fin 1, ∑ _ : Fin 1, (1 : ℝ) * 1 =
      if first = second then (Fintype.card (Fin 1) : ℝ) else 0) := by
  refine ⟨by decide, fun index => ?_, fun first second => ?_⟩
  · norm_num
  · fin_cases first
    fin_cases second
    norm_num

/-- A zero depth query recovers each prior coefficient exactly after
the outer scaling. Source: Field Notes, “How can attention start as addition?”. -/
theorem read_initial {Source : Type} [Fintype Source] [Nonempty Source]
    (weights : Source → ℝ) (positive : ∀ source, 0 < weights source)
    (rows : Source → Vector width) :
    read weights 0 rows = ∑ source, weights source • rows source := by
  have total : 0 < ∑ source, weights source :=
    Finset.sum_pos (fun source _ => positive source) Finset.univ_nonempty
  unfold read attend Residual.weightedSum depthWeight depthPartition
  have exponent (source : Source) :
      Real.exp (Real.log (weights source) + similarity 0 (rows source)) = weights source := by
    simp [similarity, Real.exp_log (positive source)]
  simp_rw [exponent]
  rw [Finset.smul_sum]
  exact Finset.sum_congr rfl (fun source _ => by rw [smul_smul, mul_div_cancel₀ _ total.ne'])

example : ∀ source : Option (Fin 8), 0 < prior source := by
  intro source
  cases source <;> unfold prior <;> positivity

/-- The memory read at initialization is one half the sum of the four
writes, equivalently twice their mean. Source: Field Notes, “Why does a loop
read twice the mean?”. -/
theorem message_initial (memory : Memory) :
    message 0 memory = (1 / 2 : ℝ) • ∑ index, memory index := by
  have scores : (fun index => similarity 0 (memory index)) = fun _ => 0 := by
    funext index
    simp [similarity]
  unfold message
  rw [scores]
  simp only [attend, Residual.weightedSum, depthWeight, depthPartition, Real.exp_zero,
    Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, ← Finset.smul_sum, smul_smul]
  norm_num

/-- The exact depth mass with one embedding. In particular the final
read has mass 1 + 8/√8 independently of the number of core passes.
Source: Field Notes, “Why does a loop read twice the mean?”. -/
theorem depth_mass (count : ℕ) :
    (∑ source : Option (Fin count), prior source) =
      1 + (count : ℝ) * (1 / Real.sqrt 8) := by
  rw [Fintype.sum_option]
  simp [prior]

/-- A depth read starts with the embedding plus the scaled sum of branch
writes. Source: Field Notes, “How can attention start as addition?”. -/
theorem depth_initial {count : ℕ} (history : History count) :
    history.readDepth 0 =
      history.embedding + (1 / Real.sqrt 8) • ∑ index, history.writes index := by
  have positive : ∀ source : Option (Fin count), 0 < prior source := by
    intro source
    cases source <;> unfold prior <;> positivity
  unfold History.readDepth
  rw [read_initial prior positive, Fintype.sum_option]
  simp only [prior, History.sources, one_smul, Finset.smul_sum]

/-- For a learned query the implementation's doubled mean is exactly the
same read as assigning each source prior 1/2. Source: Field Notes, “Why
does a loop read twice the mean?”. -/
theorem message_eq_read (query : State) (memory : Memory) :
    message query memory = read (fun _ => 1 / 2) query memory := by
  have mass : (∑ _ : Fin 4, (1 / 2 : ℝ)) = 2 := by norm_num
  unfold message read
  rw [mass]
  unfold attend Residual.weightedSum depthWeight depthPartition
  simp only [Real.exp_add, Real.exp_log (by norm_num : (0 : ℝ) < 1 / 2),
    ← Finset.mul_sum, mul_div_mul_left _ _ (by norm_num : (1 / 2 : ℝ) ≠ 0)]

end Transformer.CapriMilli.V7
