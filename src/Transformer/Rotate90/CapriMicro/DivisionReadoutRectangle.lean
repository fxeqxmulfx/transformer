module

public import Transformer.Rotate90.CapriMicro.DivisionResidualRecovery
public import Transformer.Rotate90.CapriMicro.ForwardBounds
public import Mathlib.Analysis.Real.Pi.Bounds
public import Mathlib.Analysis.Complex.ExponentialBounds

/-!
# Readout separation forced by opposite division answers

Source: `review/flat_spectrum.md`, *Readout separation on held-out
rectangles*. One signed comparison forces a large score gap against the
opposite phase. On four equations with alternating answers, the tied
operand contributions cancel, so this gap has to come from the bounded
residual writes and the separation of the two answer rows.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriMicro

open Finset CapriNorm Scale
open CapriMini (residualGain)
open Landscape.Neural (Channels tiedInput tiedReadout)

private theorem oppositeOddsWeight_gt_exp :
    Real.exp 7 < 3 / (1 - divisionPhaseCap) - 1 := by
  let x := Real.pi / 96
  have hx : 0 ≤ x := div_nonneg Real.pi_pos.le (by norm_num)
  have hsin := Real.abs_sin_le_abs (x := x)
  rw [abs_of_nonneg hx] at hsin
  have hs : Real.sin x ^ 2 ≤ x ^ 2 := sq_le_sq.mpr (by rwa [abs_of_nonneg hx])
  have hδ : 1 - divisionPhaseCap ≤ 2 * x ^ 2 := by
    rw [show divisionPhaseCap = Real.cos (2 * x) by simp only [divisionPhaseCap, x, mul_div_assoc],
      Real.cos_two_mul]
    nlinarith only [hs, Real.sin_sq_add_cos_sq x]
  have hπ : x ≤ (3.15 : ℝ) / 96 :=
    div_le_div_of_nonneg_right Real.pi_lt_d2.le (by norm_num)
  have hb : 1 - divisionPhaseCap ≤ 2 * ((3.15 : ℝ) / 96) ^ 2 :=
    hδ.trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hx hπ 2) (by norm_num))
  have he : Real.exp 7 ≤ (2.7182818286 : ℝ) ^ (7 : ℕ) := by
    rw [show Real.exp 7 = Real.exp 1 ^ (7 : ℕ) by simp [← Real.exp_natCast_mul]]
    exact pow_le_pow_left₀ (Real.exp_pos _).le Real.exp_one_lt_d9.le _
  apply lt_sub_iff_add_lt.mpr
  apply (lt_div_iff₀ (sub_pos.mpr divisionPhaseCap_lt_one)).mpr
  calc
    (Real.exp 7 + 1) * (1 - divisionPhaseCap) ≤
        ((2.7182818286 : ℝ) ^ (7 : ℕ) + 1) * (2 * ((3.15 : ℝ) / 96) ^ 2) :=
      mul_le_mul (add_le_add he le_rfl) hb (sub_nonneg.mpr divisionPhaseCap_lt_one.le)
        (by norm_num)
    _ < 3 := by norm_num

/-- A held-out nonzero answer that passes the signed tests beats a
competitor with the opposite phase by more than seven native logit units. -/
theorem division_opposite_logit_gap (χ : MulChar (ZMod 97) ℂ)
    (hfive : χ 5 = Complex.exp ((2 * Real.pi / 96 : ℝ) * Complex.I))
    (observed : Finset (Token × Fin 96)) (w : Weights 8 16 4)
    (hrec : HasDivisionAffineRecovery χ observed w)
    (cell : Token × Fin 96) (hcell : cell ∉ observed) (q : Token) (hq : q ≠ 0)
    (hy : division97Label cell.1 (divisionDenominator cell.2) ≠ 0)
    (hopp : (divisionProbeCode χ q).1 =
      -(divisionProbeCode χ (division97Label cell.1 (divisionDenominator cell.2))).1) :
    let z := logits w cell.1 (divisionDenominator cell.2)
    let y := division97Label cell.1 (divisionDenominator cell.2)
    7 < z y - z q := by
  let y := division97Label cell.1 (divisionDenominator cell.2)
  let z := logits w cell.1 (divisionDenominator cell.2)
  let u := (divisionProbeCode χ y).1
  let x := divisionProbeCode χ q
  have hu : ‖u‖ = 1 := divisionProbeCode_nonzero_norm χ hy
  have hself : star u * u = 1 := by
    rw [Complex.star_def, Complex.conj_mul', hu]
    norm_num
  have hne : q ≠ y := by
    intro he
    change (divisionProbeCode χ q).1 = -u at hopp
    rw [he] at hopp
    have hzero : u = 0 := by linear_combination (1 / 2 : ℂ) * hopp
    rw [hzero, norm_zero] at hu
    exact zero_ne_one hu
  have hphase : star u * x.1 = -1 := by
    rw [show x.1 = -u from hopp, mul_neg, hself]
  have hA : divisionApexCoordinate u x = 1 - 2 / (1 - divisionPhaseCap) := by
    rw [divisionApexCoordinate_apply, hphase, Complex.neg_re, Complex.one_re,
      show x.2 = 1 from divisionProbeCode_nonzero_snd χ hq, mul_one]
    field_simp [sub_ne_zero.mpr divisionPhaseCap_lt_one.ne']
    ring
  have hweight : divisionCoordinateOddsWeight χ y 0 q = 3 / (1 - divisionPhaseCap) - 1 := by
    change divisionFaceCoordinate u 0 x - divisionApexCoordinate u x = _
    rw [(divisionFaceCoordinate_apply u x).1, hA,
      show x.2 = 1 from divisionProbeCode_nonzero_snd χ hq, hphase, Complex.neg_im,
      Complex.one_im, neg_zero, zero_div, add_zero]
    ring
  have hsum := (division_affineRecovery_iff_logit_sums χ hfive observed w).mp hrec cell hcell
  simp only [ite_eq_right hy] at hsum
  have hlt := hsum 0
  rw [divisionCoordinateExponentialSum_eq_weighted] at hlt
  have hterm := single_le_sum
    (s := univ.erase y) (f := fun j => divisionCoordinateOddsWeight χ y 0 j * Real.exp (z j - z y))
    (fun j hj => mul_nonneg (divisionCoordinateOddsWeight_nonneg χ hfive hy 0 (mem_erase.mp hj).1)
      (Real.exp_pos _).le)
    (mem_erase.mpr ⟨hne, mem_univ q⟩)
  have h := (mul_lt_mul_of_pos_right oppositeOddsWeight_gt_exp (Real.exp_pos (z q - z y))).trans
    ((hweight ▸ hterm).trans_lt hlt)
  rw [← Real.exp_add, ← Real.exp_zero] at h
  have hh := Real.exp_lt_exp.mp h
  change 7 < z y - z q
  linarith only [hh]

/-- On a rectangle with alternating pairwise gaps greater than a common
threshold, the answer-row distance must exceed that threshold divided
by the available residual displacement. The operands need no norm bound. -/
theorem division_rectangle_readout_gap (w : Weights 8 16 4) (a c b d y q : Token) {m : ℝ}
    (hab : m < logits w a b y - logits w a b q)
    (hcd : m < logits w c d y - logits w c d q)
    (had : m < logits w a d q - logits w a d y)
    (hcb : m < logits w c b q - logits w c b y) :
    m < (16 / Real.sqrt 8) * l2 (fun i => rows w y i - rows w q i) := by
  let v := fun i => rows w y i - rows w q i
  let base (a b : Token) := ∑ i, tiedInput (rows w) a b i * v i
  let rest (a b : Token) := ∑ i, (hidden w a b i - tiedInput (rows w) a b i) * v i
  let B := (16 / Real.sqrt 8) * l2 v
  have hbase : base a b + base c d = base a d + base c b := by
    simp only [base, ← sum_add_distrib, tiedInput]
    exact sum_congr rfl fun i _ => by ring
  have hsplit (aa bb : Token) :
      logits w aa bb y - logits w aa bb q = base aa bb + rest aa bb := by
    simp only [logits, tiedReadout, base, rest, v, ← sum_sub_distrib, ← sum_add_distrib]
    exact sum_congr rfl fun i _ => by ring
  have hrest (aa bb : Token) : |rest aa bb| ≤ B := by
    have hd := hidden_displacement_l2_le w aa bb
    refine (abs_dot_le _ _).trans (mul_le_mul_of_nonneg_right (hd.trans_eq ?_) (l2_nonneg _))
    norm_num [residualGain, CapriMini.Paired.Channel, Channels, Fintype.card_prod,
      Fintype.card_fin, div_mul_eq_mul_div, mul_div_assoc]
    ring
  rw [hsplit] at hab hcd
  rw [← neg_sub, hsplit] at had hcb
  have ha := (abs_le.mp (hrest a b)).2
  have hc := (abs_le.mp (hrest c d)).2
  have hb := (abs_le.mp (hrest a d)).1
  have hd := (abs_le.mp (hrest c b)).1
  change m < B
  linarith only [hab, hcd, had, hcb, ha, hc, hb, hd, hbase]

example (w : Weights 8 16 4) :=
  division_rectangle_readout_gap w 11 86 11 86 1 1 (m := -1)
    (by simp) (by simp) (by simp) (by simp)

end Transformer.Rotate90.CapriMicro
