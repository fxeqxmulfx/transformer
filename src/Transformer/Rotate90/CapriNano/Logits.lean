module

public import Transformer.Rotate90.CapriNano.Cotangent
public import Transformer.Rotate90.CapriNano.Dense
public import Transformer.Rotate90.CapriNano.SiteSound

/-!
# The tied readout on the grid

The table is packed by rows for the pullback of a logit cotangent and by
columns for the logits.
-/

@[expose] public section

namespace Transformer.Rotate90.CapriNano

open Transformer.Rotate90.CapriMini Paired Finset Landscape.Neural

noncomputable section

/-- The tied table, packed by rows and by columns, with the radius of its
rows and an upper bound of their norms with 32 fractional bits. -/
structure Table where
  rows : List ℕ
  rowSums : List ℕ
  cols : List ℕ
  colSums : List ℕ
  radius : ℕ
  size : ℕ

/-- The values of a table of digits. -/
abbrev tab (p : ℕ) (A : List (List ℕ)) : Token → Channel → ℝ := matv p A

/-- The values of a table of digits, listed by columns. -/
abbrev tabT (p : ℕ) (C : List (List ℕ)) : Channel → Token → ℝ := matv p C

/-- What the packed table says about the real one. -/
structure TableNear (p : ℕ) (T : Table) (E : Token → Channel → ℝ) (A : List (List ℕ)) : Prop where
  mat : IsMat p 97 32 A
  packed : Packed p 32 A T.rows T.rowSums
  columns : ∃ C : List (List ℕ), IsMat p 32 97 C ∧ Packed p 97 C T.cols T.colSums ∧
    ∀ (q : Token) (i : Channel), tabT p C i q = tab p A q i
  near : ∀ q, nrm (fun i => E q i - tab p A q i) ≤ T.radius * ulp p
  size : ∀ q, nrm (E q) ≤ fx T.size
  sizeGrid : ∀ q, nrm (tab p A q) ≤ fx T.size

/-- The logits at the last state, with the data of its RMSNorm and a radius for each logit. -/
def logitsK (p : ℕ) (T : Table) (ρ : ℕ) (x : List ℕ) (k : ℕ → ℕ → ℕ → List ℕ → List ℕ → ℕ → Bool) : Bool :=
  normK p ρ x fun I j ρh H =>
  linK p (Nat.add p 10) (Nat.add (Nat.mul 2 p) 32) H (Table.cols T) (Table.colSums T) fun Z =>
  force (Nat.add (Nat.add (mulUp ρh (Table.size T)) (Nat.shiftRight (Nat.mul 1449 (Table.radius T)) 8)) 2) fun ζ =>
  k I j ρh H Z ζ

theorem logitsK_spec {p ρ : ℕ} {T : Table} {E : Token → Channel → ℝ} {A : List (List ℕ)} {X : List ℕ}
    {x : Channel → ℝ} (hT : TableNear p T E A) (hx : Near p ρ X x)
    {k : ℕ → ℕ → ℕ → List ℕ → List ℕ → ℕ → Bool} (h : logitsK p T ρ X k = true) :
    ∃ I j ρh H Z, ∃ ζ : ℕ, Site p I j ρh H x ∧ Z.length = 97 ∧
      (∀ q : Token, |tiedReadout E (rmsNorm epsilon x) q - (vec p Z : Token → ℝ) q| ≤ ζ * ulp p) ∧
      k I j ρh H Z ζ = true := by
  simp only [logitsK, force_eq] at h
  obtain ⟨I, j, ρh, H, hs, h⟩ := normK_spec hx h
  obtain ⟨C, hC, hP, hCA⟩ := hT.columns
  obtain ⟨Z, hlen, hdig, hZ, hk⟩ := linK_matv (κ := Channel) (ι := Token) hC hP hs.near.length hs.near.digits
    (by norm_num) h
  refine ⟨I, j, ρh, H, Z, _, hs, hlen, fun q => ?_, hk⟩
  have : Nonempty Channel := ⟨(0, 0)⟩
  have hu := ulp_pos p
  have hh : nrm (rmsNorm epsilon x) ≤ 1449 / 256 := (nrm_rmsNorm_le epsilon_pos x).trans sqrt_card_le
  have e : tiedReadout E (rmsNorm epsilon x) q - dense (tabT p C) (vec p H) q =
      (∑ i, rmsNorm epsilon x i * (E q i - tab p A q i)) +
        ∑ i, (rmsNorm epsilon x i - vec p H i) * tab p A q i := by
    rw [← sum_add_distrib, tiedReadout, dense, ← sum_sub_distrib]
    refine sum_congr rfl fun i _ => ?_
    rw [hCA q i]
    ring
  have h₁ : |∑ i, rmsNorm epsilon x i * (E q i - tab p A q i)| ≤ 1449 / 256 * (T.radius * ulp p) :=
    (abs_inner_le _ _).trans (mul_le_mul hh (hT.near q) (nrm_nonneg _) (by norm_num))
  have h₂ : |∑ i, (rmsNorm epsilon x i - vec p H i) * tab p A q i| ≤ ρh * ulp p * fx T.size :=
    (abs_inner_le _ _).trans (mul_le_mul hs.near.near (hT.sizeGrid q) (nrm_nonneg _) (by positivity))
  have h₃ := hZ q
  have h₄ := abs_sub_le (tiedReadout E (rmsNorm epsilon x) q) (dense (tabT p C) (vec p H) q)
    (vec p Z q)
  have h₅ := abs_add_le (∑ i, rmsNorm epsilon x i * (E q i - tab p A q i))
    (∑ i, (rmsNorm epsilon x i - vec p H i) * tab p A q i)
  rw [← e] at h₅
  have h₆ := mul_fx_le_mulUp ρh T.size
  have h₇ := shift_mul_bound (c := 1449) (R := T.radius) (s := 8)
  change _ ≤ ((mulUp ρh T.size + Nat.shiftRight (Nat.mul 1449 T.radius) 8 + 2 : ℕ) : ℝ) * ulp p
  push_cast at h₇ ⊢
  generalize (Nat.shiftRight (Nat.mul 1449 T.radius) 8 : ℕ) = b at h₇ ⊢
  generalize mulUp ρh T.size = a at h₆ ⊢
  nlinarith

/-- Upper bounds of the sizes of the values, with 32 fractional bits. -/
def sizesK (G s : ℕ) (D : List ℕ) : (List ℕ → Bool) → Bool :=
  List.rec (motive := fun _ => (List ℕ → Bool) → Bool) (fun k => k [])
    (fun d _ ih k => force (Nat.succ (Nat.shiftRight (Nat.add (Nat.sub d G) (Nat.sub G d)) s)) fun a =>
      ih fun l => k (List.cons a l)) D

theorem sizesK_spec {G s : ℕ} (D : List ℕ) : ∀ {k : List ℕ → Bool}, sizesK G s D k = true →
    ∃ a : List ℕ, a.length = D.length ∧ (∀ i, i < D.length →
      at' a i = ((at' D i - G) + (G - at' D i)) / 2 ^ s + 1) ∧ k a = true := by
  induction D with
  | nil => exact fun h => ⟨[], rfl, fun i hi => absurd hi (Nat.not_lt_zero i), h⟩
  | cons d D ih =>
    intro k h
    change force (Nat.succ (Nat.shiftRight (Nat.add (Nat.sub d G) (Nat.sub G d)) s)) (fun a =>
      sizesK G s D fun l => k (List.cons a l)) = true at h
    rw [force_eq] at h
    obtain ⟨a, hlen, ha, hk⟩ := ih h
    refine ⟨_, by simp [hlen], fun i hi => ?_, hk⟩
    cases i with
    | zero => exact congrArg Nat.succ (Nat.shiftRight_eq_div_pow _ s)
    | succ i => exact ha i (by simpa using hi)

theorem abs_dec_le_fx {p D a : ℕ} (hp : 32 ≤ p) (ha : a = ((D - 2 ^ (p + 10)) + (2 ^ (p + 10) - D)) / 2 ^ (p - 32) + 1) :
    |dec p (p + 10) D| ≤ fx a := by
  have hlt := (Nat.lt_mul_div_succ ((D - 2 ^ (p + 10)) + (2 ^ (p + 10) - D)) (show 0 < 2 ^ (p - 32) by positivity)).le
  rw [← ha] at hlt
  have habs : |(D : ℝ) - 2 ^ (p + 10)| = ((D - 2 ^ (p + 10)) + (2 ^ (p + 10) - D) : ℕ) := by
    rcases le_total D (2 ^ (p + 10)) with h | h
    · have hr : (D : ℝ) ≤ 2 ^ (p + 10) := by exact_mod_cast h
      rw [abs_of_nonpos (by linarith), Nat.sub_eq_zero_of_le h, zero_add, Nat.cast_sub h]
      push_cast
      ring
    · have hr : (2 : ℝ) ^ (p + 10) ≤ D := by exact_mod_cast h
      rw [abs_of_nonneg (by linarith), Nat.sub_eq_zero_of_le h, add_zero, Nat.cast_sub h]
      push_cast
      ring
  have hpp : (2 : ℝ) ^ p = 2 ^ (p - 32) * 2 ^ 32 := by
    rw [← pow_add]
    congr 1
    omega
  rw [dec, abs_div, abs_of_pos (by positivity : (0 : ℝ) < 2 ^ p), habs, fx, hpp,
    div_le_div_iff₀ (by positivity) (by positivity)]
  have : (((D - 2 ^ (p + 10)) + (2 ^ (p + 10) - D) : ℕ) : ℝ) ≤ 2 ^ (p - 32) * a := by exact_mod_cast hlt
  nlinarith

end

end Transformer.Rotate90.CapriNano
