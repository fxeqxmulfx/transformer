module

public import Transformer.TwoBases.LeadsByDecay.ThreeUnitsNumbers

/-!
# The arithmetic of three real units, when the others pay more than the second

Source: `experiments/capri_milli_mixed/README.md`, § *Weight decay and the hidden pairs*. The second half of
the inequality of `ThreeUnitsNumbers`: the two loudest units have the volumes `a³ ≥ 1` and `1`, and the price
`rest` of all others is at least `1`, the price of the second.

* From `rest = 6/5` on it is enough that the volumes add up to at most `a³ + 1 + rest`.
* Below, either `a` is so near to `1` that this is enough again, or the two loudest units lose.

`three_mul_sq_le_cube` joins the two halves.
-/

@[expose] public section

namespace Transformer.TwoBases.LeadsByDecay

variable {a tail rest top : ℝ}

/-- Many other units: the volumes alone are enough. -/
lemma three_mul_sum_sq_le {all : ℝ} (first : 1 ≤ a) (many : 11 / 5 ≤ all) (closes : a ^ 3 ≤ all) :
    3 * (a ^ 3 + all) ^ 2 ≤ (a ^ 2 + all) ^ 3 := by
  obtain ⟨e, rfl⟩ : ∃ e, a = 1 + e := ⟨a - 1, by ring⟩
  have e_nonneg : 0 ≤ e := by linarith
  rcases le_total (3 / 10) e with far | near
  · obtain ⟨more, rfl⟩ : ∃ more, all = (1 + e) ^ 3 + more := ⟨all - (1 + e) ^ 3, by ring⟩
    have more_nonneg : 0 ≤ more := by linarith
    have last : 0 ≤ (1 + e) ^ 6 * ((2 + e) ^ 3 - 12) := by
      refine mul_nonneg (by positivity) ?_
      nlinarith only [pow_nonneg e_nonneg 3, sq_nonneg e, far, mul_nonneg e_nonneg (sub_nonneg.mpr far)]
    have middle : 0 ≤ 3 * (1 + e) ^ 3 * (e ^ 3 + 5 * e ^ 2 + 8 * e) * more := by positivity
    have square : 0 ≤ more ^ 2 * (3 * (1 + e) ^ 3 + 6 * e + 3 * e ^ 2) := by positivity
    have identity : ((1 + e) ^ 2 + ((1 + e) ^ 3 + more)) ^ 3 -
        3 * ((1 + e) ^ 3 + ((1 + e) ^ 3 + more)) ^ 2 =
        more ^ 3 + more ^ 2 * (3 * (1 + e) ^ 3 + 6 * e + 3 * e ^ 2) +
          3 * (1 + e) ^ 3 * (e ^ 3 + 5 * e ^ 2 + 8 * e) * more +
          (1 + e) ^ 6 * ((2 + e) ^ 3 - 12) := by ring
    linarith only [last, middle, square, identity, pow_nonneg more_nonneg 3]
  · obtain ⟨more, rfl⟩ : ∃ more, all = 11 / 5 + more := ⟨all - 11 / 5, by ring⟩
    have more_nonneg : 0 ≤ more := by linarith
    have second : e ^ 2 ≤ 3 / 10 * e := by nlinarith only [e_nonneg, near]
    have third : e ^ 3 ≤ 9 / 100 * e := by nlinarith only [e_nonneg, near, second, sq_nonneg e]
    have fourth : e ^ 4 ≤ 27 / 1000 * e := by
      nlinarith only [e_nonneg, near, third, pow_nonneg e_nonneg 3]
    have fifth : e ^ 5 ≤ 81 / 10000 * e := by
      nlinarith only [e_nonneg, near, fourth, pow_nonneg e_nonneg 4]
    have sixth : e ^ 6 ≤ 243 / 100000 * e := by
      nlinarith only [e_nonneg, near, fifth, pow_nonneg e_nonneg 5]
    have slope : 0 ≤ more ^ 2 + 33 / 5 * more + 363 / 25 +
        3 * (2 * e + e ^ 2) * (more + 22 / 5) + 3 * (1 + e) ^ 3 * (e - 1) := by
      nlinarith only [sq_nonneg more, mul_nonneg e_nonneg more_nonneg, second, third, fourth,
        pow_nonneg e_nonneg 3, pow_nonneg e_nonneg 4, more_nonneg, e_nonneg, near,
        mul_nonneg (sq_nonneg e) more_nonneg]
    have identity : ((1 + e) ^ 2 + (11 / 5 + more)) ^ 3 - 3 * ((1 + e) ^ 3 + (11 / 5 + more)) ^ 2 =
        more * (more ^ 2 + 33 / 5 * more + 363 / 25 + 3 * (2 * e + e ^ 2) * (more + 22 / 5) +
          3 * (1 + e) ^ 3 * (e - 1)) +
        (((1 + e) ^ 2 + 11 / 5) ^ 3 - 3 * ((1 + e) ^ 3 + 11 / 5) ^ 2) := by ring
    have fixed : 0 ≤ ((1 + e) ^ 2 + 11 / 5) ^ 3 - 3 * ((1 + e) ^ 3 + 11 / 5) ^ 2 := by
      nlinarith only [sq_nonneg (e - 333 / 1000), pow_nonneg e_nonneg 3, pow_nonneg e_nonneg 4, second,
        third, fourth, fifth, sixth]
    linarith only [identity, fixed, mul_nonneg more_nonneg slope]

/-- Few other units and a loud first one: the two loudest units lose. -/
lemma le_loss_of_loud {e u : ℝ} (e_nonneg : 0 ≤ e) (u_nonneg : 0 ≤ u) (u_le : u ≤ 1 / 5)
    (closes : (1 + e) ^ 3 ≤ 2 + u) (loud : u / 2 ≤ e ^ 2 + e ^ 3 / 2) (tail_nonneg : 0 ≤ tail)
    (tail_le : tail ≤ 1 + u) :
    0 ≤ (1 + e) ^ 6 + 1 - (1 + e) ^ 3 - tail ^ 2 ∧
      147 / 100 * e ^ 2 ≤ 3 * ((1 + e) ^ 6 + 1 - (1 + e) ^ 3 - tail ^ 2) ^ 2 /
        (2 * (1 + e) ^ 3 * ((1 + e) ^ 3 + 1)) := by
  have cube_nonneg := pow_nonneg e_nonneg 3
  have e_le : e ≤ 31 / 100 := by nlinarith only [closes, u_le, cube_nonneg, sq_nonneg e, e_nonneg]
  have third : e ^ 3 ≤ 31 / 100 * e ^ 2 := by nlinarith only [mul_nonneg (sq_nonneg e) (sub_nonneg.mpr e_le)]
  have second : e ^ 2 ≤ 31 / 100 * e := by nlinarith only [mul_nonneg e_nonneg (sub_nonneg.mpr e_le)]
  have paid : u * (2 + u) ≤ 8 / 5 * e := by nlinarith only [u_nonneg, u_le, loud, third, second, e_nonneg]
  have grows : 3 * e ≤ (1 + e) ^ 3 - 1 := by nlinarith only [cube_nonneg, sq_nonneg e]
  rw [show (1 + e) ^ 6 = ((1 + e) ^ 3) ^ 2 by ring]
  generalize (1 + e) ^ 3 = large at *
  have wide : large * (7 / 5 * e) ≤ large ^ 2 + 1 - large - tail ^ 2 := by
    have square := pow_le_pow_left₀ tail_nonneg tail_le 2
    nlinarith only [square, paid, mul_nonneg (show 0 ≤ large - 1 by linarith)
      (show 0 ≤ large - 1 - 7 / 5 * e by linarith), grows]
  have left_nonneg : 0 ≤ large * (7 / 5 * e) := mul_nonneg (by linarith) (by linarith)
  refine ⟨left_nonneg.trans wide, ?_⟩
  rw [le_div_iff₀ (mul_pos (by linarith) (by linarith))]
  have square := pow_le_pow_left₀ left_nonneg wide 2
  nlinarith only [square, mul_nonneg (mul_nonneg (sq_nonneg e) (show 0 ≤ large by linarith))
    (show 0 ≤ large - 1 by linarith)]

/-- The case in which the other units pay a little more than the second. -/
lemma three_mul_sq_le_cube_of_near {e u : ℝ} (e_nonneg : 0 ≤ e) (u_nonneg : 0 ≤ u) (u_le : u ≤ 1 / 5)
    (tail_nonneg : 0 ≤ tail) (tail_le : tail ≤ 1 + u) (closes : (1 + e) ^ 3 ≤ 1 + tail)
    (top_nonneg : 0 ≤ top) (top_le : top ≤ (1 + e) ^ 3 + 1)
    (bound : 0 ≤ (1 + e) ^ 6 + 1 - (1 + e) ^ 3 - tail ^ 2 → top ^ 2 ≤ ((1 + e) ^ 3 + 1) ^ 2 -
      3 * ((1 + e) ^ 6 + 1 - (1 + e) ^ 3 - tail ^ 2) ^ 2 / (1 + e) ^ 3) :
    3 * (top + tail) ^ 2 ≤ ((1 + e) ^ 2 + 1 + (1 + u)) ^ 3 := by
  have cube_nonneg := pow_nonneg e_nonneg 3
  have e_le : e ≤ 31 / 100 := by
    nlinarith only [closes, tail_le, u_le, cube_nonneg, sq_nonneg e, e_nonneg]
  have third : e ^ 3 ≤ 31 / 100 * e ^ 2 := by nlinarith only [mul_nonneg (sq_nonneg e) (sub_nonneg.mpr e_le)]
  have identity : 3 / 2 * (1 + e / 3 + u / 6) * ((1 + e) ^ 2 + 1 + (1 + u) - (1 + e / 3 + u / 6) ^ 2) =
      (1 + e) ^ 3 + 1 + (1 + u) + (u / 2 - e ^ 2 - e ^ 3 / 2 + e * u / 2 + u ^ 2 / 8 + e ^ 2 * u / 4 -
        (2 * e + u) ^ 3 / 144) := by ring
  have product : 0 ≤ e * u := mul_nonneg e_nonneg u_nonneg
  refine three_mul_sq_le_of_tangent (slope := 1 + e / 3 + u / 6) (by linarith) ?_ ?_
  · nlinarith only [e_nonneg, u_nonneg, e_le, u_le, product]
  rw [identity]
  rcases le_total (e ^ 2 + e ^ 3 / 2) (u / 2) with faint | loud
  · have fourth : e ^ 3 ≤ e * u / 2 := by
      nlinarith only [mul_le_mul_of_nonneg_left faint e_nonneg, pow_nonneg e_nonneg 4]
    have fifth : e ^ 2 * u ≤ 31 / 100 * (e * u) := by nlinarith only [product, e_le]
    have sixth : e * u ^ 2 ≤ e * u / 5 := by nlinarith only [product, u_le]
    have seventh : u ^ 3 ≤ u ^ 2 / 5 := by nlinarith only [sq_nonneg u, u_le]
    have expand : (2 * e + u) ^ 3 = 8 * e ^ 3 + 12 * (e ^ 2 * u) + 6 * (e * u ^ 2) + u ^ 3 := by ring
    rw [expand]
    linarith only [faint, fourth, fifth, sixth, seventh, top_le, tail_le, product, sq_nonneg u,
      mul_nonneg (sq_nonneg e) u_nonneg]
  · obtain ⟨gap_nonneg, less⟩ :=
      le_loss_of_loud e_nonneg u_nonneg u_le (by linarith) loud tail_nonneg tail_le
    have below := top_le_of_sq_le (one_le_pow₀ (by linarith)) (bound gap_nonneg)
    have both : 2 * e + u ≤ 28 / 10 * e := by nlinarith only [loud, third, e_nonneg, e_le]
    have cube := pow_le_pow_left₀ (by linarith) both 3
    linarith only [below, less, tail_le, cube, third, product, sq_nonneg u, sq_nonneg e, u_nonneg,
      mul_nonneg (sq_nonneg e) u_nonneg]

/-- **The inequality of the three units.** The two loudest units have the volumes `a³ ≥ 1` and `1` and write at
most `top` together, the others have the volume `tail` and the price `rest`. Then
`3 (top + tail)² ≤ (a² + 1 + rest)³`. -/
theorem three_mul_sq_le_cube (first : 1 ≤ a) (rest_nonneg : 0 ≤ rest) (tail_nonneg : 0 ≤ tail)
    (tail_le : tail ≤ rest) (tail_sq : tail ^ 2 ≤ rest ^ 3) (closes : a ^ 3 ≤ 1 + tail)
    (top_nonneg : 0 ≤ top) (top_le : top ≤ a ^ 3 + 1)
    (bound : 0 ≤ a ^ 6 + 1 - a ^ 3 - tail ^ 2 →
      top ^ 2 ≤ (a ^ 3 + 1) ^ 2 - 3 * (a ^ 6 + 1 - a ^ 3 - tail ^ 2) ^ 2 / a ^ 3) :
    3 * (top + tail) ^ 2 ≤ (a ^ 2 + 1 + rest) ^ 3 := by
  rcases le_total rest 1 with few | many
  · obtain ⟨c, c_nonneg, rfl⟩ : ∃ c : ℝ, 0 ≤ c ∧ rest = c ^ 2 :=
      ⟨√rest, Real.sqrt_nonneg _, (Real.sq_sqrt rest_nonneg).symm⟩
    have c_le : c ≤ 1 := by nlinarith only [few, c_nonneg]
    have below : tail ≤ c ^ 3 :=
      le_of_sq_le_sq (by rwa [← pow_mul, mul_comm 3 2, pow_mul]) (pow_nonneg c_nonneg 3)
    refine three_mul_sq_le_cube_of_small first c_nonneg c_le (by linarith) top_nonneg tail_nonneg below
      (bound ?_)
    have small : tail ^ 2 ≤ 1 := tail_sq.trans (pow_le_one₀ rest_nonneg few)
    nlinarith only [small, one_le_pow₀ (n := 3) first]
  · rcases le_total (6 / 5) rest with far | near
    · have h := three_mul_sum_sq_le (all := 1 + rest) first (by linarith) (by linarith)
      have sum : (top + tail) ^ 2 ≤ (a ^ 3 + (1 + rest)) ^ 2 :=
        pow_le_pow_left₀ (by linarith) (by linarith) 2
      rw [add_assoc]
      linarith
    · obtain ⟨e, rfl⟩ : ∃ e, a = 1 + e := ⟨a - 1, by ring⟩
      obtain ⟨u, rfl⟩ : ∃ u, rest = 1 + u := ⟨rest - 1, by ring⟩
      exact three_mul_sq_le_cube_of_near (by linarith) (by linarith) (by linarith) tail_nonneg tail_le
        closes top_nonneg top_le bound

/-- At three equal units it is an equality. -/
example : 3 * ((2 : ℝ) + 1) ^ 2 = (1 ^ 2 + 1 + 1) ^ 3 ∧ 3 * ((2 : ℝ) + 1) ^ 2 ≤ (1 ^ 2 + 1 + 1) ^ 3 :=
  ⟨by norm_num, three_mul_sq_le_cube le_rfl zero_le_one zero_le_one le_rfl (by norm_num) (by norm_num)
    zero_le_two (by norm_num) fun _ => by norm_num⟩

end Transformer.TwoBases.LeadsByDecay
