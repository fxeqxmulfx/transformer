module

public import Transformer.Weil.MulMod

/-!
# `c_n = 0` for `n ≥ deg (P Q)`: the weight of `χ(P^e Q)` modulo `P Q`

The weight `w(g) = χ(Res(g, f))` of `f = P^e Q` sees `g` only modulo `P Q`:
`Res(P^e Q, h) = Res(P, h)^e Res(Q, h)`, and `Res(P, h)`, `Res(Q, h)` depend on `h` modulo `P` and
modulo `Q`, up to powers of the leading coefficients from the formal degrees. So `MulMod`'s map
`g ↦ g + ((u g) mod P Q − g mod P Q)` keeps the monics of each degree `n ≥ deg (P Q)` and
multiplies `w` by `χ(Res(f, u)) / χ(λ)^N`: if that ratio is not `1`, then `c_n = 0` for every
`n ≥ deg (P Q)`, not only for `n ≥ deg f` as in `MulMod`.
-/

@[expose] public section

namespace Transformer.Weil

open Polynomial Finset

variable {K : Type*} [Field K]


variable {K : Type*} [Field K]

/-- `λ^N Res(f, h) = Res(f, u) Res(f, g)` whenever `f ∣ h − u g`, with the formal degrees `deg f`,
`N ≥ deg u` and `n ≥ deg h, deg g`, `λ` the leading coefficient of `f`. -/
theorem resultant_eq_of_dvd_sub {f h u g : K[X]} (hf : f ≠ 0) (hd : f ∣ h - u * g) {N n : ℕ}
    (hu : u.natDegree ≤ N) (hh : h.natDegree ≤ n) (hg : g.natDegree ≤ n) :
    f.leadingCoeff ^ N * resultant f h f.natDegree n =
      resultant f u f.natDegree N * resultant f g f.natDegree n := by
  obtain ⟨R, hR⟩ := hd
  have hug : (u * g).natDegree ≤ u.natDegree + g.natDegree := natDegree_mul_le
  have hhR : h = u * g + f * R := by linear_combination hR
  have h0 : resultant f h f.natDegree (n + N) = resultant f (u * g) f.natDegree (n + N) := by
    rcases eq_or_ne R 0 with rfl | hR0
    · rw [hhR, mul_zero, add_zero]
    have hdeg : (f * R).natDegree ≤ n + N := by
      rw [← hR]
      exact (natDegree_sub_le _ _).trans (max_le (by omega) (by omega))
    rw [natDegree_mul hf hR0] at hdeg
    rw [hhR, resultant_add_mul_right _ _ _ _ _ (by omega) le_rfl]
  have h1 := resultant_add_right_deg f h f.natDegree n N hh
  have h2 : resultant f (u * g) f.natDegree (n + N) = f.leadingCoeff ^ (N - u.natDegree) *
      f.leadingCoeff ^ (n - g.natDegree) *
        (resultant f u f.natDegree u.natDegree * resultant f g f.natDegree g.natDegree) := by
    rw [show n + N = u.natDegree + g.natDegree + (N - u.natDegree + (n - g.natDegree)) by omega,
      resultant_add_right_deg _ _ _ _ _ hug, resultant_mul_right _ _ _ _ le_rfl, coeff_natDegree,
      pow_add]
  have h3 : resultant f u f.natDegree N =
      f.leadingCoeff ^ (N - u.natDegree) * resultant f u f.natDegree u.natDegree := by
    rw [← coeff_natDegree, ← resultant_add_right_deg _ _ _ _ _ le_rfl]
    congr 1
    omega
  have h4 : resultant f g f.natDegree n =
      f.leadingCoeff ^ (n - g.natDegree) * resultant f g f.natDegree g.natDegree := by
    rw [← coeff_natDegree, ← resultant_add_right_deg _ _ _ _ _ le_rfl]
    congr 1
    omega
  rw [coeff_natDegree] at h1
  rw [← h1, h0, h2, h3, h4]
  ring

example := resultant_eq_of_dvd_sub (K := ℚ) X_ne_zero (h := 1) (u := 1) (g := 1) (by simp)
  (N := 0) (n := 0) (by simp) (by simp) (by simp)

/-- `F ∣ g' − u g` for `g' = mulMod F u g`. -/
theorem dvd_mulMod_sub (F u g : K[X]) : F ∣ mulMod F u g - u * g :=
  ⟨g / F - u * g / F, by
    rw [mulMod]
    linear_combination EuclideanDomain.mod_add_div (u * g) F - EuclideanDomain.mod_add_div g F⟩

/-- `λ^N Res(f, h) = Res(f, u) Res(f, g)` for `f = P^e Q` whenever `P ∣ F`, `Q ∣ F` and
`F ∣ h − u g`: `Res(P^e Q, ·) = Res(P, ·)^e Res(Q, ·)`, and `resultant_eq_of_dvd_sub` for each. -/
theorem resultant_pow_mul_eq_of_dvd_sub {P Q F h u g : K[X]} (hP : P ≠ 0) (hQ : Q ≠ 0)
    (hPF : P ∣ F) (hQF : Q ∣ F) (hd : F ∣ h - u * g) (e : ℕ) {N n : ℕ} (hu : u.natDegree ≤ N)
    (hh : h.natDegree ≤ n) (hg : g.natDegree ≤ n) :
    (P ^ e * Q).leadingCoeff ^ N * resultant (P ^ e * Q) h (P ^ e * Q).natDegree n =
      resultant (P ^ e * Q) u (P ^ e * Q).natDegree N *
        resultant (P ^ e * Q) g (P ^ e * Q).natDegree n := by
  have hPe : P ^ e ≠ 0 := pow_ne_zero _ hP
  have hlc : P.leadingCoeff ^ e ≠ 0 := pow_ne_zero _ (leadingCoeff_ne_zero.mpr hP)
  have hPr := resultant_eq_of_dvd_sub hP (hPF.trans hd) hu hh hg
  have hQr := resultant_eq_of_dvd_sub hQ (hQF.trans hd) hu hh hg
  rw [natDegree_mul hPe hQ, resultant_mul_left _ _ _ _ hh, resultant_mul_left _ _ _ _ hu,
    resultant_mul_left _ _ _ _ hg, resultant_pow_left _ _ _ _ hlc hh, resultant_pow_left _ _ _ _ hlc hu,
    resultant_pow_left _ _ _ _ hlc hg, leadingCoeff_mul, leadingCoeff_pow,
    show (P.leadingCoeff ^ e * Q.leadingCoeff) ^ N *
        (resultant P h P.natDegree n ^ e * resultant Q h Q.natDegree n) =
      (P.leadingCoeff ^ N * resultant P h P.natDegree n) ^ e *
        (Q.leadingCoeff ^ N * resultant Q h Q.natDegree n) by ring, hPr, hQr]
  ring

example := resultant_pow_mul_eq_of_dvd_sub (K := ℚ) X_ne_zero one_ne_zero (dvd_refl X)
  (one_dvd X) (h := 1) (u := 1) (g := 1) (by simp) 1 (N := 0) (n := 0) (by simp) (by simp)
  (by simp)

/-- **`L` is a polynomial of degree `< deg (P Q)` for `χ(P^e Q)`**: if `u` is prime to `P Q`,
`deg u ≤ N` and `χ(Res(f, u)) ≠ χ(λ)^N` for `f = P^e Q` with leading coefficient `λ`, then
`c_n = 0` for every `n ≥ deg (P Q)`. -/
theorem lCoeff_mulWeight_pow_mul_eq_zero [Fintype K] {χ : MulChar K ℂ} {P Q u : K[X]} {e : ℕ}
    (hP : P ≠ 0) (hQ : Q ≠ 0) (hu : IsCoprime u (P * Q)) {N : ℕ} (hN : u.natDegree ≤ N)
    (hχ : χ (resultant (P ^ e * Q) u (P ^ e * Q).natDegree N) ≠ χ (P ^ e * Q).leadingCoeff ^ N)
    {n : ℕ} (hn : (P * Q).natDegree ≤ n) : lCoeff (mulWeight χ (P ^ e * Q)) n = 0 := by
  have hF : P * Q ≠ 0 := mul_ne_zero hP hQ
  obtain ⟨a, b, hab⟩ := hu
  have hmem (v g : K[X]) (hg : g ∈ monics K n) : mulMod (P * Q) v g ∈ monics K n := by
    obtain ⟨hgm, hgn⟩ := mem_monics.mp hg
    exact mem_monics.mpr ⟨monic_mulMod hF hgm (hgn ▸ hn) v,
      (natDegree_mulMod hF hgm.ne_zero (hgn ▸ hn) v).trans hgn⟩
  have hw (g : K[X]) (hg : g ∈ monics K n) :
      χ (P ^ e * Q).leadingCoeff ^ N * mulWeight χ (P ^ e * Q) (mulMod (P * Q) u g) =
        χ (resultant (P ^ e * Q) u (P ^ e * Q).natDegree N) * mulWeight χ (P ^ e * Q) g := by
    obtain ⟨hgm, hgn⟩ := mem_monics.mp hg
    have hdeg := natDegree_mulMod hF hgm.ne_zero (hgn ▸ hn) u
    have hR := resultant_pow_mul_eq_of_dvd_sub hP hQ (dvd_mul_right P Q) (dvd_mul_left Q P)
      (dvd_mulMod_sub (P * Q) u g) e hN hdeg.le le_rfl
    rw [mulWeight, mulWeight, hdeg, resultant_comm, resultant_comm g, ← map_pow, ← map_mul,
      ← map_mul]
    congr 1
    linear_combination (-1) ^ (g.natDegree * (P ^ e * Q).natDegree) * hR
  have key : χ (P ^ e * Q).leadingCoeff ^ N * lCoeff (mulWeight χ (P ^ e * Q)) n =
      χ (resultant (P ^ e * Q) u (P ^ e * Q).natDegree N) * lCoeff (mulWeight χ (P ^ e * Q)) n := by
    rw [lCoeff, mul_sum, mul_sum, ← sum_congr rfl hw]
    exact (sum_nbij' (mulMod (P * Q) u) (mulMod (P * Q) a) (hmem u) (hmem a)
      (fun g _ => mulMod_mulMod hF hab g)
      (fun g _ => mulMod_mulMod hF (b := b) (by linear_combination hab) g) fun _ _ => rfl).symm
  have h1 : (χ (P ^ e * Q).leadingCoeff ^ N - χ (resultant (P ^ e * Q) u (P ^ e * Q).natDegree N)) *
      lCoeff (mulWeight χ (P ^ e * Q)) n = 0 := by
    rw [sub_mul, key, sub_self]
  exact (mul_eq_zero.mp h1).resolve_left (sub_ne_zero.mpr (Ne.symm hχ))

/-- For the Legendre symbol of `𝔽₃`, `P = X`, `Q = 1` and the unit `u = t`, `t` a non-square:
`c_1 = 0`. -/
example : lCoeff (mulWeight ((quadraticChar (ZMod 3)).ringHomComp (Int.castRingHom ℂ))
    ((X : (ZMod 3)[X]) ^ 1 * 1)) 1 = 0 := by
  obtain ⟨t, ht⟩ := quadraticChar_exists_neg_one (F := ZMod 3)
    (by rw [ZMod.ringChar_zmod_n]; norm_num)
  have ht0 : t ≠ 0 := fun h => by rw [h, quadraticChar_zero] at ht; exact absurd ht (by norm_num)
  refine lCoeff_mulWeight_pow_mul_eq_zero X_ne_zero one_ne_zero (u := C t)
    ⟨C t⁻¹, 0, by rw [zero_mul, add_zero, ← C_mul, inv_mul_cancel₀ ht0, C_1]⟩ (N := 0)
    (by rw [natDegree_C]) ?_ (by rw [mul_one, natDegree_X])
  rw [pow_one, mul_one, natDegree_X, resultant_C_right, MulChar.ringHomComp_apply, pow_zero,
    pow_zero, pow_one, one_mul, ht]
  norm_num


end Transformer.Weil
