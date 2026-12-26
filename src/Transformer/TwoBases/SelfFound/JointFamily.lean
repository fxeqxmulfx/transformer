module

public import Transformer.TwoBases.SelfFound.JointTableLoss

/-!
# The networks with one wave and a table, as a space of their own

Source: the question whether a network that learns `a / b + c` modulo 97 finds its two bases by
itself, for the training of all units at once in `TrainingJoint`.

* `tableFamily`: the networks `tableNetwork` with a fixed table and wave and any scales. They form a
  linear space (`mem_tableFamily`).
* `blind_of_orthogonal`: a direction orthogonal to this space has six sums that are zero
  (`IsBlind`), one for each scale. In `JointSlope` these sums make the loss flat in the direction.
-/

@[expose] public section

namespace Transformer.TwoBases.SelfFound

open Finset
open scoped ComplexConjugate
open Transformer.Grokking.FlatSpectrum.DivisionSum

attribute [local instance] fact97

variable {k l : Type*} {living : Finset (ZMod 97)ˣ}
  (wave : AddChar (ZMod 97) ℂ) (place : living ↪ k) (unit : l)

/-- The network with one wave and a table depends linearly on the scales. -/
noncomputable def tableMap : (Fin 3 → ℂ) × (Fin 3 → ℂ) →ₗ[ℝ] AllWeights k l where
  toFun scales := tableNetwork wave place unit scales.1 scales.2
  map_add' x y := by
    ext index
    rcases index with ⟨j, a | b | channel⟩ | ⟨u, channel | c | q⟩ <;>
      simp only [tableNetwork, tableWeight, PiLp.add_apply, Prod.fst_add, Prod.snd_add,
        Pi.add_apply, ← sum_add_distrib] <;>
      first
      | (refine sum_congr rfl fun b _ => ?_; split_ifs <;> ring)
      | (split_ifs <;> ring)
  map_smul' scale x := by
    ext index
    rcases index with ⟨j, a | b | channel⟩ | ⟨u, channel | c | q⟩ <;>
      simp only [tableNetwork, tableWeight, PiLp.smul_apply, Prod.smul_fst, Prod.smul_snd,
        Pi.smul_apply, smul_sum, RingHom.id_apply, Complex.real_smul] <;>
      first
      | (refine sum_congr rfl fun b _ => ?_; split_ifs <;> ring)
      | (split_ifs <;> ring)

/-- The networks with one wave and a table, at all scales. -/
noncomputable def tableFamily : Submodule ℝ (AllWeights k l) :=
  LinearMap.range (tableMap wave place unit)

lemma mem_tableFamily {weights : AllWeights k l} : weights ∈ tableFamily wave place unit ↔
    ∃ first second, tableNetwork wave place unit first second = weights := by
  simp only [tableFamily, LinearMap.mem_range, Prod.exists]
  rfl

lemma tableNetwork_add (first second first' second' : Fin 3 → ℂ) :
    tableNetwork wave place unit first second + tableNetwork wave place unit first' second' =
      tableNetwork wave place unit (first + first') (second + second') :=
  ((tableMap wave place unit).map_add (first, second) (first', second')).symm

lemma smul_tableNetwork (scale : ℝ) (first second : Fin 3 → ℂ) :
    scale • tableNetwork wave place unit first second =
      tableNetwork wave place unit (scale • first) (scale • second) :=
  ((tableMap wave place unit).map_smul scale (first, second)).symm

/-- The six sums that see a change of the scales are zero for this direction. -/
structure IsBlind (direction : AllWeights k l) : Prop where
  numerators : ∑ b : living, ∑ a, conj (wave (a / ((b : (ZMod 97)ˣ) : ZMod 97))) *
    numerators direction (place b) a = 0
  denominators : ∑ b : living, denominators direction (place b) b = 0
  writes : ∑ b : living, writes direction (place b) 0 = 0
  reads : reads direction unit 0 = 0
  summands : ∑ c, conj (wave c) * summands direction unit c = 0
  outs : ∑ q, wave q * outs direction unit q = 0

variable {wave place unit} [Fintype k] [Fintype l]

/-- The real inner product of a network of the family with any other. -/
lemma inner_tableNetwork (first second : Fin 3 → ℂ) (direction : AllWeights k l) :
    inner ℝ (tableNetwork wave place unit first second) direction =
      (conj (first 0) * (((√97 : ℝ) : ℂ)⁻¹ * ∑ b : living,
          ∑ a, conj (wave (a / ((b : (ZMod 97)ˣ) : ZMod 97))) *
            numerators direction (place b) a) +
        conj (first 1) * ∑ b : living, denominators direction (place b) b +
        conj (first 2) * ∑ b : living, writes direction (place b) 0 +
        conj (second 0) * reads direction unit 0 +
        conj (second 1) * (((√97 : ℝ) : ℂ)⁻¹ * ∑ c, conj (wave c) * summands direction unit c) +
        conj (second 2) * (((√97 : ℝ) : ℂ)⁻¹ * ∑ q, wave q * outs direction unit q)).re := by
  classical
  have pointwise : inner ℝ (tableNetwork wave place unit first second) direction =
      (∑ index, conj (tableNetwork wave place unit first second index) * direction index).re := by
    rw [PiLp.inner_apply, Complex.re_sum]
    exact sum_congr rfl fun index _ => (Complex.inner _ _).trans (by rw [mul_comm])
  have firstPart {A : Type} [Fintype A] (own : k → A → ℂ) (value : living → A → ℂ) :
      ∑ j, ∑ x, conj (∑ b, if place b = j then value b x else 0) * own j x =
        ∑ b, ∑ x, conj (value b x) * own (place b) x := by
    have h (j : k) (x : A) : conj (∑ b, if place b = j then value b x else 0) * own j x =
        ∑ b, if place b = j then conj (value b x) * own j x else 0 := by
      rw [map_sum, sum_mul]
      exact sum_congr rfl fun b _ => by split_ifs <;> simp
    simp only [h]
    calc _ = ∑ j, ∑ b, ∑ x, if place b = j then conj (value b x) * own j x else 0 :=
          sum_congr rfl fun j _ => sum_comm
      _ = ∑ b, ∑ j, ∑ x, if place b = j then conj (value b x) * own j x else 0 := sum_comm
      _ = _ := sum_congr rfl fun b _ => by
          rw [Fintype.sum_eq_single (place b) fun j hj => by simp [hj.symm]]
          simp
  have secondPart {A : Type} [Fintype A] (own : l → A → ℂ) (value : A → ℂ) :
      ∑ u, ∑ x, conj (if u = unit then value x else 0) * own u x =
        ∑ x, conj (value x) * own unit x := by
    rw [Fintype.sum_eq_single unit fun u hu => by simp [hu]]
    simp
  rw [pointwise]
  congr 1
  rw [Fintype.sum_sum_type, Fintype.sum_prod_type, Fintype.sum_prod_type]
  simp only [Fintype.sum_sum_type, sum_add_distrib, tableNetwork, tableWeight]
  rw [firstPart (A := ZMod 97) (fun j a => direction (.inl (j, .inl a)))
      fun b a => first 0 * (((√97 : ℝ) : ℂ)⁻¹ * wave (a / ((b : (ZMod 97)ˣ) : ZMod 97))),
    firstPart (A := (ZMod 97)ˣ) (fun j b => direction (.inl (j, .inr (.inl b))))
      fun b b' => if (b : (ZMod 97)ˣ) = b' then first 1 else 0,
    firstPart (A := ZMod 97) (fun j channel => direction (.inl (j, .inr (.inr channel))))
      fun _ channel => if channel = 0 then first 2 else 0,
    secondPart (A := ZMod 97) (fun u channel => direction (.inr (u, .inl channel)))
      fun channel => if channel = 0 then second 0 else 0,
    secondPart (A := ZMod 97) (fun u c => direction (.inr (u, .inr (.inl c))))
      fun c => second 1 * (((√97 : ℝ) : ℂ)⁻¹ * wave c),
    secondPart (A := ZMod 97) (fun u q => direction (.inr (u, .inr (.inr q))))
      fun q => second 2 * (((√97 : ℝ) : ℂ)⁻¹ * conj (wave q))]
  simp only [map_mul, map_inv₀, Complex.conj_ofReal, Complex.conj_conj, apply_ite conj, map_zero,
    ite_mul, zero_mul, sum_ite_eq, sum_ite_eq', mem_univ, ite_true, mul_sum, numerators,
    denominators, writes, reads, summands, outs, mul_assoc, add_assoc]

/-- **Orthogonal to the family means blind to its scales.** -/
lemma blind_of_orthogonal {direction : AllWeights k l}
    (orthogonal : direction ∈ (tableFamily wave place unit)ᗮ) :
    IsBlind wave place unit direction := by
  have zero (first second : Fin 3 → ℂ) :
      inner ℝ (tableNetwork wave place unit first second) direction = 0 :=
    (Submodule.mem_orthogonal _ _).mp orthogonal _
      ((mem_tableFamily wave place unit).mpr ⟨first, second, rfl⟩)
  simp only [inner_tableNetwork] at zero
  have own {z : ℂ} (h : (conj z * z).re = 0) : z = 0 := by
    rw [Complex.conj_mul', ← Complex.ofReal_pow, Complex.ofReal_re] at h
    exact norm_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp h)
  have root {z : ℂ} (h : ((√97 : ℝ) : ℂ)⁻¹ * z = 0) : z = 0 :=
    (mul_eq_zero.mp h).resolve_left (inv_ne_zero sqrt_ninety_seven_ne)
  refine ⟨root (own ?_), own ?_, own ?_, own ?_, root (own ?_), root (own ?_)⟩
  · simpa using zero ![((√97 : ℝ) : ℂ)⁻¹ * ∑ b : living,
      ∑ a, conj (wave (a / ((b : (ZMod 97)ˣ) : ZMod 97))) * numerators direction (place b) a,
        0, 0] 0
  · simpa using zero ![0, ∑ b : living, denominators direction (place b) b, 0] 0
  · simpa using zero ![0, 0, ∑ b : living, writes direction (place b) 0] 0
  · simpa using zero 0 ![reads direction unit 0, 0, 0]
  · simpa using zero 0 ![0, ((√97 : ℝ) : ℂ)⁻¹ * ∑ c, conj (wave c) * summands direction unit c, 0]
  · simpa using zero 0 ![0, 0, ((√97 : ℝ) : ℂ)⁻¹ * ∑ q, wave q * outs direction unit q]

end Transformer.TwoBases.SelfFound
