module

public import Transformer.Quartet.Section3_SRRotation
public import Transformer.Quartet.Section3_Unbiased

/-!
# Capri backward rounding on 32-entry power-of-two-scaled blocks

OCP Microscaling Formats v1.0, §§5.2–5.4, specifies MXFP4. The second
format here is a custom symmetric signed INT4 port on the same E8M0 scales.
A block peak and a shared rotation are fixed before drawing either operand.
All decoded numbers and all accumulations in this file are real.
-/

@[expose] public section
open MeasureTheory
namespace Transformer.CapriFourBit

/-- MXFP4 or the experimental symmetric integer grid used in the Capri port. -/
inductive Format where | mx | int4

/-- Unsigned scale byte 0–254 in OCP §5.4.1. Byte 255 encodes NaN. -/
noncomputable def scaleValue (c : Fin 255) : ℝ := (2 : ℝ) ^ ((c.val : ℤ) - 127)

/-- The largest magnitude code for a fixed block scale. -/
def cap : Format → ℝ | .mx => 6 | .int4 => 7

/-- Finite signed grids. INT4 leaves the two's-complement code −8 unused. -/
def grid : Format → Set ℝ
  | .mx => Quartet.fp4
  | .int4 => {-7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7}

/-- Codes for which the entire block fits before stochastic rounding. -/
noncomputable def eligible (f : Format) (peak : ℝ) : Finset (Fin 255) :=
  Finset.univ.filter fun c => peak ≤ cap f * scaleValue c

/-- Pick the least legal covering scale code, saturating on out-of-range inputs. -/
noncomputable def scaleCode (f : Format) (peak : ℝ) : Fin 255 :=
  if h : (eligible f peak).Nonempty then (eligible f peak).min' h else 254

/-- For a representable block peak, the policy covers it and selects the
least byte with that property. OCP §5.4.1 and the Capri backward scale rule. -/
theorem scaleCode_spec (f : Format) {m : ℝ} (hm : m ≤ cap f * scaleValue 254) :
    m ≤ cap f * scaleValue (scaleCode f m) ∧
    ∀ c, m ≤ cap f * scaleValue c → scaleCode f m ≤ c := by
  have h : (eligible f m).Nonempty := ⟨254, by simpa [eligible] using hm⟩
  rw [scaleCode, dite_eq_left h]
  exact ⟨(Finset.mem_filter.mp ((eligible f m).min'_mem h)).2,
    fun c hc => (eligible f m).min'_le c (by simpa [eligible] using hc)⟩

example : (0 : ℝ) ≤ cap .mx * scaleValue 254 := by norm_num [cap, scaleValue]

/-- One covered entry, using a fresh uniform scalar coin in the backward pass. -/
noncomputable def rounded (f : Format) (m x u : ℝ) : ℝ :=
  let s := scaleValue (scaleCode f m)
  Quartet.sr (grid f) (x / s) u * s

/-- For either grid the conditional entry mean is the input, including on a
minimum E8M0 scale, at a code boundary, and for a zero block. -/
theorem rounded_mean (f : Format) {x m : ℝ} (hx : |x| ≤ m)
    (hm : m ≤ cap f * scaleValue 254) :
    ∫ u in (0 : ℝ)..1, rounded f m x u = x := by
  let s := scaleValue (scaleCode f m)
  have hs : 0 < s := by dsimp [s, scaleValue]; positivity
  have hb : |x / s| ≤ cap f := by
    rw [abs_div, abs_of_pos hs, div_le_iff₀ hs]
    exact hx.trans (scaleCode_spec f hm).1
  have hfin : (grid f).Finite := by
    cases f <;> simp only [grid, Quartet.fp4] <;> exact Set.toFinite _
  have hlo : -cap f ∈ grid f := by cases f <;> norm_num [grid, cap, Quartet.fp4]
  have hhi : cap f ∈ grid f := by cases f <;> norm_num [grid, cap, Quartet.fp4]
  change (∫ u in (0 : ℝ)..1, Quartet.sr (grid f) (x / s) u * s) = x
  rw [intervalIntegral.integral_mul_const,
    Quartet.integral_sr hfin ⟨_, hlo, (abs_le.mp hb).1⟩ ⟨_, hhi, (abs_le.mp hb).2⟩,
    div_mul_cancel₀ _ hs.ne']

example : |(-5.5 : ℝ)| ≤ 7 ∧ (7 : ℝ) ≤ cap .int4 * scaleValue 254 := by
  norm_num [cap, scaleValue]

/-- A cube of uniform coins indexed by the coordinates of one contraction. -/
def coins (ι : Type*) : Set (ι → ℝ) := Set.univ.pi fun _ => Set.Icc 0 1

/-- Conditional expectation of an entire backward dot with independent
operand coins. The peaks can differ per operand and block. This applies in
either matrix layout, including a contraction padded before a shared RHT. -/
theorem backward_dot_mean {ι : Type*} [Fintype ι] (f : Format)
    (a b ma mb : ι → ℝ)
    (ha : ∀ i, |a i| ≤ ma i ∧ ma i ≤ cap f * scaleValue 254)
    (hb : ∀ i, |b i| ≤ mb i ∧ mb i ≤ cap f * scaleValue 254) :
    (∫ u in coins ι, ∫ v in coins ι,
      ∑ i, rounded f (ma i) (a i) (u i) * rounded f (mb i) (b i) (v i)) =
      ∑ i, a i * b i := by
  classical
  have mean (x m : ι → ℝ) (h : ∀ i, |x i| ≤ m i ∧ m i ≤ cap f * scaleValue 254) (i : ι) :
      (∫ u in coins ι, rounded f (m i) (x i) (u i)) = x i :=
    (Quartet.integral_srCoinCube_eval _ i).trans (rounded_mean f (h i).1 (h i).2)
  have ig (x m : ι → ℝ) (i : ι) : Integrable (fun u : ι → ℝ => rounded f (m i) (x i) (u i))
      (volume.restrict (coins ι)) := by
    apply Quartet.integrable_srCoinCube_eval
    exact (Quartet.integrable_sr _ _).mul_const _
  have inner (u : ι → ℝ) : (∫ v in coins ι,
      ∑ i, rounded f (ma i) (a i) (u i) * rounded f (mb i) (b i) (v i)) =
      ∑ i, rounded f (ma i) (a i) (u i) * b i := by
    rw [integral_finsetSum _ fun i _ => (ig b mb i).const_mul _]
    simp only [integral_const_mul, mean b mb hb]
  simp_rw [inner]
  rw [integral_finsetSum _ fun i _ => (ig a ma i).mul_const _]
  simp only [integral_mul_const, mean a ma ha]

example (i : Fin 32) : |((fun _ : Fin 32 => (1 : ℝ)) i)| ≤ 2 ∧
    (2 : ℝ) ≤ cap .mx * scaleValue 254 := by norm_num [cap, scaleValue]

/-- A 128-lane tile in the repository's Hadamard indexing. Two consecutive
rows of 16 form one OCP block of 32. -/
abbrev Lane := Fin 8 × Fin 16

/-- The peak over precisely the 32 transformed entries sharing a scale. -/
noncomputable def blockPeak (x : Lane → ℝ) (i : Lane) : ℝ :=
  Finset.univ.sup' Finset.univ_nonempty fun j : Lane =>
    if j.1.val / 2 = i.1.val / 2 then |x j| else 0

/-- A block covers each of its lanes. The OCP scale range is tested on the
rotated blocks entering the encoder. -/
theorem lane_le_peak (x : Lane → ℝ) (i : Lane) : |x i| ≤ blockPeak x i := by
  simp [blockPeak]
  exact ⟨i.1, i.2, by simp⟩

/-- Shared 128-point RHT, grouping by 32, then independent SR on both
operands gives the original dot under the finite E8M0 range condition. -/
theorem rotated_dot_mean (f : Format) (x y : Fin 8 → Fin 16 → ℝ)
    (signs : Fin 8 → Fin 16 → Bool)
    (hx : ∀ i, blockPeak (Function.uncurry (Quartet.rht 3 signs x)) i ≤ cap f * scaleValue 254)
    (hy : ∀ i, blockPeak (Function.uncurry (Quartet.rht 3 signs y)) i ≤ cap f * scaleValue 254) :
    let a := Function.uncurry (Quartet.rht 3 signs x)
    let b := Function.uncurry (Quartet.rht 3 signs y)
    (∫ u in coins Lane, ∫ v in coins Lane,
      ∑ i, rounded f (blockPeak a i) (a i) (u i) * rounded f (blockPeak b i) (b i) (v i)) =
      ∑ j, ∑ k, x j k * y j k := by
  dsimp only
  rw [backward_dot_mean f _ _ _ _ (fun i => ⟨lane_le_peak _ i, hx i⟩)
    (fun i => ⟨lane_le_peak _ i, hy i⟩), Fintype.sum_prod_type]
  exact Quartet.sum_rht_mul_rht (k := 3) signs x y

example (f : Format) (signs : Fin 8 → Fin 16 → Bool) (i : Lane) :
    blockPeak (Function.uncurry (Quartet.rht 3 signs (fun _ _ => 0))) i ≤ cap f * scaleValue 254 := by
  unfold blockPeak
  apply Finset.sup'_le
  intro b _
  cases f <;> simp [Function.uncurry, Quartet.rht, cap, scaleValue]

end Transformer.CapriFourBit
