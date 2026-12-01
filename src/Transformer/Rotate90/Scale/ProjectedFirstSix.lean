module

public import Transformer.Rotate90.CapriMini.Defs
public import Transformer.Rotate90.Scale.ProjectedForward

/-!
# The joint forward pass selected by steps 1–6

Source: steps 1–6 of “Normalization order and residual scaling matter” in
`experiments/rotate90_analytic/blog/src/normalization-order.ts`.
The switches and depth gain are those of the projected ReLU implementation
in `src/stacks/program.rs` and `Shape::at_depth` in `src/stacks/run.rs`
of the same experiment. All computations here are over the reals.

The writes in the budget are evaluated on one actual forward trajectory.
The first six choices leave the final-state RMSNorm and the other
unselected mask sites free.
-/

@[expose] public section

namespace Transformer.Rotate90.Scale

open Landscape.Neural

/-- The five normalization choices in steps 2–6. Step 1 supplies
`CapriMini.residualGain depth` separately. -/
def firstSixSites (sites : ProjectedSites) : ProjectedSites :=
  { sites with
    afterScale := false
    downOutput := true
    skip := false
    afterAddition := false
    logits := false }

variable {C H : Type*} [Fintype C] [Fintype H]

/-- Each block adds the scaled RMSNorm of its actual Down output. -/
theorem projectedBlock_firstSix_eq (eps gain : ℝ) (sites : ProjectedSites)
    (w : ProjectedLayer C H) (x : C → ℝ) :
    projectedBlock eps gain (firstSixSites sites) w x =
      fun i => x i + gain * rmsNorm eps (projectedDown eps sites w x) i := rfl

/-- Writes along the same state trajectory as the projected forward pass. -/
noncomputable def firstSixWrites (eps gain : ℝ) (sites : ProjectedSites) :
    List (ProjectedLayer C H) → (C → ℝ) → List (C → ℝ)
  | [], _ => []
  | w :: ws, x =>
      projectedWrite eps gain (firstSixSites sites) w x ::
        firstSixWrites eps gain sites ws (projectedBlock eps gain (firstSixSites sites) w x)

private theorem firstSixWrites_length (eps gain : ℝ) (sites : ProjectedSites)
    (layers : List (ProjectedLayer C H)) (x : C → ℝ) :
    (firstSixWrites eps gain sites layers x).length = layers.length := by
  induction layers generalizing x with
  | nil => rfl
  | cons w ws ih => simp only [firstSixWrites, List.length_cons, ih]

private theorem firstSix_foldl_add (eps gain : ℝ) (sites : ProjectedSites)
    (layers : List (ProjectedLayer C H)) (x : C → ℝ) :
    layers.foldl (fun h w => projectedBlock eps gain (firstSixSites sites) w h) x =
      fun i => x i + ((firstSixWrites eps gain sites layers x).map (fun δ => δ i)).sum := by
  induction layers generalizing x with
  | nil =>
    funext i
    simp [firstSixWrites]
  | cons w ws ih =>
    let next := projectedBlock eps gain (firstSixSites sites) w x
    change ws.foldl (fun h layer => projectedBlock eps gain (firstSixSites sites) layer h) next = _
    rw [ih]
    funext i
    simp only [firstSixWrites, List.map_cons, List.sum_cons]
    have hnext : next i = x i + projectedWrite eps gain (firstSixSites sites) w x i := rfl
    rw [hnext]
    ring

private theorem firstSix_write_meanSquare_lt {eps gain : ℝ} (heps : 0 < eps) (hg : 0 < gain)
    (sites : ProjectedSites) (w : ProjectedLayer C H) (x : C → ℝ) :
    meanSquare (projectedWrite eps gain (firstSixSites sites) w x) < gain ^ 2 := by
  let raw := projectedDown eps sites w x
  change meanSquare (projectedScaledWrite eps gain { sites with downOutput := true } w x) < _
  rw [(projectedScaledWrite_downOutput_meanSquares heps gain sites w x).2]
  have hnorm : meanSquare raw / (eps + meanSquare raw) < 1 :=
    (div_lt_one (rmsNorm_radicand_pos heps raw)).mpr (by linarith)
  calc
    _ < gain ^ 2 * 1 := mul_lt_mul_of_pos_left hnorm (by positivity)
    _ = gain ^ 2 := mul_one _

private theorem firstSixWrites_meanSquare_lt {eps gain : ℝ} (heps : 0 < eps) (hg : 0 < gain)
    (sites : ProjectedSites) (layers : List (ProjectedLayer C H)) (x δ : C → ℝ)
    (hδ : δ ∈ firstSixWrites eps gain sites layers x) : meanSquare δ < gain ^ 2 := by
  induction layers generalizing x with
  | nil => simp [firstSixWrites] at hδ
  | cons w ws ih =>
    rw [firstSixWrites, List.mem_cons] at hδ
    rcases hδ with h | h
    · subst δ
      exact firstSix_write_meanSquare_lt heps hg sites w x
    · exact ih _ h

private theorem depth_mul_residualGain_sq (depth : ℕ+) :
    ((depth : ℕ) : ℝ) * CapriMini.residualGain depth ^ 2 = 1 / 2 := by
  have hd : 0 < ((depth : ℕ) : ℝ) := by exact_mod_cast depth.pos
  rw [CapriMini.residualGain, div_pow, Real.sq_sqrt (by positivity)]
  field_simp [hd.ne']

/-- The joint steps 1–6 on a single forward pass. The actual local writes
each have RMS below the depth gain and total squared RMS below one half.
Their sum gives the final residual state. The tied readout uses the given
final-state setting and supplies its scores directly as logits. -/
theorem projectedFirstSix_forward {K V : Type*} [Fintype K] [Fintype V]
    {eps : ℝ} (heps : 0 < eps) (depth : ℕ+) (sites : ProjectedSites)
    (layers : List (ProjectedLayer (Channels K) H)) (hdepth : layers.length = (depth : ℕ))
    (E : V → Channels K → ℝ) (a b : V) :
    let gain := CapriMini.residualGain depth
    let rows := fun q => normAt eps sites.embeddingRows (E q)
    let x := normAt eps sites.operandSum (tiedInput rows a b)
    let writes := firstSixWrites eps gain sites layers x
    let h := projectedLastState eps gain (firstSixSites sites) layers E a b
    (∀ δ ∈ writes, Real.sqrt (meanSquare δ) < gain) ∧
      (writes.map meanSquare).sum < 1 / 2 ∧
      (h = fun i => x i + (writes.map (fun δ => δ i)).sum) ∧
      ∀ q, projectedLogits eps gain (firstSixSites sites) layers E a b q =
        tiedReadout rows (normAt eps sites.finalState h) q := by
  dsimp only
  let gain := CapriMini.residualGain depth
  let rows := fun q => normAt eps sites.embeddingRows (E q)
  let x := normAt eps sites.operandSum (tiedInput rows a b)
  let writes := firstSixWrites eps gain sites layers x
  let h := projectedLastState eps gain (firstSixSites sites) layers E a b
  have hd : 0 < ((depth : ℕ) : ℝ) := by exact_mod_cast depth.pos
  have hg : 0 < gain := by
    unfold gain CapriMini.residualGain
    positivity
  have hlocal (δ) (hδ : δ ∈ writes) : meanSquare δ < gain ^ 2 :=
    firstSixWrites_meanSquare_lt heps hg sites layers x δ hδ
  have hlength : writes.length = (depth : ℕ) :=
    (firstSixWrites_length eps gain sites layers x).trans hdepth
  have hne : writes ≠ [] := List.length_pos_iff_ne_nil.mp (by rw [hlength]; exact depth.pos)
  have hsum : (writes.map meanSquare).sum < 1 / 2 := calc
    _ < (writes.map (Function.const (Channels K → ℝ) (gain ^ 2))).sum :=
      List.sum_lt_sum_of_ne_nil hne meanSquare _ hlocal
    _ = _ := by
      rw [List.map_const, List.sum_replicate, nsmul_eq_mul, hlength]
      exact depth_mul_residualGain_sq depth
  have hstate : h = fun i => x i + (writes.map (fun δ => δ i)).sum :=
    firstSix_foldl_add eps gain sites layers x
  refine ⟨fun δ hδ => (Real.sqrt_lt' hg).mpr (hlocal δ hδ), hsum, hstate, ?_⟩
  intro q
  rfl

example (w : ProjectedLayer (Channels (Fin 16)) (Fin 32))
    (E : Fin 97 → Channels (Fin 16) → ℝ) (finalNorm : Bool) :
    let eps : ℝ := 1 / 100000
    let gain := CapriMini.residualGain 32
    let sites : ProjectedSites := { embeddingRows := true, ffnInput := true, finalState := finalNorm }
    let rows := fun q => rmsNorm eps (E q)
    let x := tiedInput rows 0 1
    let layers := List.replicate 32 w
    ((firstSixWrites eps gain sites layers x).map meanSquare).sum < 1 / 2 :=
  (projectedFirstSix_forward (by norm_num) 32
    { embeddingRows := true, ffnInput := true, finalState := finalNorm }
    (List.replicate 32 w) (by simp) E 0 1).2.1

end Transformer.Rotate90.Scale
