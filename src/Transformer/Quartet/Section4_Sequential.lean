module

public import Transformer.Quartet.Section4_Coupling

/-!
# Rounding the operands in sequence

An alternative to Quartet II (arXiv:2601.22813v2), §3.3 Algorithm 1 and §4.
Fix the inputs, their common rotation and their contraction order. The left
encoder can use the original right input. Once it draws the left matrix, the
right encoder can choose a different matching for every realization, using
fresh right pools and slots. Conditioning on the entire left realization
gives the correct mean for each right coordinate. This suffices for the
backward product and splits its squared error into two fitting objectives.
-/

@[expose] public section

namespace Transformer.Quartet.Sequential

open scoped BigOperators

variable {I J B D : Type*} [Fintype J] [Fintype B] [Fintype D]

/-- For §4's second operand, observe any function of one group word.
The right pool weights and words are the same for every left state, but
their slot permutations can depend on both the left state and the pool.
Indicators give the conditional word law, coordinates give its mean. -/
theorem conditional_word {W : Type*} (q : B → ℝ) (w : B → J → W)
    (σ : I → B → Equiv.Perm J) (f : W → ℝ) (i : I) :
    (∑ b, q b * (𝔼 j, f (w b (σ i b j)))) = ∑ b, q b * (𝔼 j, f (w b j)) := by
  simp_rw [Coupling.slot_observable]

/-- One §4 contraction in the common rotated and regrouped coordinates. -/
def contraction (x z : D → ℝ) : ℝ := ∑ d, x d * z d

/-- Linearity in the random right operand for a fixed realized left row. -/
theorem right_mean (q : J → ℝ) (v z : D → ℝ) (w : J → D → ℝ)
    (hz : ∀ d, ∑ j, q j * w j d = z d) :
    (∑ j, q j * contraction v (w j)) = contraction v z := by
  unfold contraction
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun d _ => ?_
  rw [← hz d, Finset.mul_sum]
  exact Finset.sum_congr rfl fun j _ => by ring

variable [Fintype I]

/-- Quartet II §4 backward entry for the sequential encoder. The right law
may depend on the entire left draw, provided each conditional coordinate
mean is its input value. The left law need only have the correct mean. -/
theorem backward_entry (p : I → ℝ) (q : I → J → ℝ) (x z : D → ℝ)
    (v : I → D → ℝ) (w : I → J → D → ℝ)
    (hx : ∀ d, ∑ i, p i * v i d = x d) (hz : ∀ i d, ∑ j, q i j * w i j d = z d) :
    (∑ i, p i * (∑ j, q i j * contraction (v i) (w i j))) = contraction x z := by
  simp_rw [right_mean _ _ _ _ (hz _)]
  simpa only [contraction, mul_comm (z _)] using right_mean p z x v hx

/-- A fixed exact row with a single slot realizes the mean hypotheses for
either operand and has normalized mass for the risk decomposition below. -/
example (x : D → ℝ) :
    (∑ _i : Fin 1, (1 : ℝ)) = 1 ∧ ∀ d, ∑ _i : Fin 1, (1 : ℝ) * x d = x d := by simp

/-- For a normalized right law, expand squared error around its mean. The
mixed term disappears on summing over that law. -/
theorem centered_risk (q s : J → ℝ) (m t : ℝ) (hmass : ∑ j, q j = 1)
    (hmean : ∑ j, q j * s j = m) :
    (∑ j, q j * (s j - t)^2) = (m - t)^2 + ∑ j, q j * (s j - m)^2 := by
  have expand (j : J) : q j * (s j - t)^2 =
      q j * (s j - m)^2 + (q j * s j) * (2 * (m - t)) + q j * (t^2 - m^2) := by ring
  simp_rw [expand, Finset.sum_add_distrib, ← Finset.sum_mul]
  rw [hmass, hmean]
  ring

/-- A fair coin quantizing 3/4 to either adjacent unit-scale FP4 value
realizes both hypotheses of the squared-error identity. -/
example : (∑ _b : Bool, (1/2 : ℝ)) = 1 ∧
    (∑ b : Bool, (1/2 : ℝ) * (if b then 1 else 1/2)) = 3/4 := by
  norm_num [Fintype.sum_bool]

/-- The sequential §4 product risk equals the sum of the left error
contracted with the original right row and the right error contracted with
the realized left row. Sum over output entries for squared Frobenius loss. -/
theorem product_risk (p : I → ℝ) (q : I → J → ℝ) (x z : D → ℝ)
    (v : I → D → ℝ) (w : I → J → D → ℝ)
    (hmass : ∀ i, ∑ j, q i j = 1) (hz : ∀ i d, ∑ j, q i j * w i j d = z d) :
    (∑ i, p i * ∑ j, q i j * (contraction (v i) (w i j) - contraction x z)^2) =
      (∑ i, p i * (contraction (v i) z - contraction x z)^2) +
      ∑ i, p i * ∑ j, q i j * (contraction (v i) (w i j) - contraction (v i) z)^2 := by
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← mul_add]
  exact congrArg (p i * ·) (centered_risk _ _ _ _ (hmass i)
    (right_mean _ _ _ _ (hz i)))

/-- With the left encoder fixed, minimizing the conditional right loss
over a finite family of admissible plans can only improve on committing
to one of those plans before the left draw. The implementation searches
by changing one group's permutation at a time. Taking the family to be
all permutations of that group gives its exact local comparison. -/
theorem conditional_choice {C : Type*} [Fintype C] [Nonempty C]
    (p : I → ℝ) (hp : ∀ i, 0 ≤ p i) (loss : I → C → ℝ) :
    ∃ choose : I → C, ∀ c : C, (∑ i, p i * loss i (choose i)) ≤ ∑ i, p i * loss i c := by
  classical
  have best (i : I) := Finset.exists_min_image Finset.univ (loss i) Finset.univ_nonempty
  choose plan _ h using best
  exact ⟨plan, fun c => Finset.sum_le_sum fun i _ =>
    mul_le_mul_of_nonneg_left (h i c (Finset.mem_univ _)) (hp i)⟩

example : ∀ _i : Bool, (0 : ℝ) ≤ 1/2 := fun _ => by norm_num

/-- Unit-scale §3.1 words with two live lanes. Their fair mixture has mean
(3/4, 3/4). The other fourteen lanes of a physical group can all be zero. -/
noncomputable def word (b : Bool) : ℝ × ℝ := if b then (1, 1/2) else (1/2, 1)

/-- The two live terms of the group contraction. -/
noncomputable def groupProduct (a b : Bool) : ℝ := (word a).1 * (word b).1 + (word a).2 * (word b).2

/-- The right orientation in group two that cancels group one's error
after observing the left orientation `a` in group two. -/
def partner (a c : Bool) : Bool := if a then !c else c

/-- The witness words are legal E2M1 values and have the stated input as
their uniform mean. -/
theorem word_law : (∀ b, (word b).1 ∈ fp4 ∧ (word b).2 ∈ fp4) ∧
    (𝔼 b, (word b).1) = 3/4 ∧ (𝔼 b, (word b).2) = 3/4 := by
  constructor
  · intro b
    cases b <;> norm_num [word, fp4]
  · norm_num [Finset.expect_eq_sum_div_card, Fintype.sum_bool, word]

/-- For every observed left orientation, the partner of a fresh fair coin
is fair, so the adaptive right groups keep the prescribed word laws. -/
theorem partner_law (a : Bool) (f : Bool → ℝ) : (𝔼 c, f (partner a c)) = 𝔼 c, f c := by
  cases a <;> simp [partner, Finset.expect_eq_sum_div_card, add_comm]

/-- Strict separation at fixed legal group laws. On the left, group one
is exact and group two draws a fair orientation. For *every* fixed pair
of right orientations, averaging over the left draw gives error 1/32.
Thus any independent mixture of such pairs has that risk. Choosing the
partner after the left draw gives the true product 9/4 on every outcome. -/
theorem adaptive_witness :
    (∀ c d, (𝔼 a, (groupProduct true c + groupProduct a d - 9/4)^2) = 1/32) ∧
    (∀ a c, groupProduct true c + groupProduct a (partner a c) = 9/4) := by
  constructor
  · intro c d
    cases c <;> cases d <;>
      norm_num [Finset.expect_eq_sum_div_card, Fintype.sum_bool, groupProduct, word]
  · intro a c
    cases a <;> cases c <;> norm_num [partner, groupProduct, word]

end Transformer.Quartet.Sequential
