module

public import Transformer.CapriMilli.Wide.JointSize

/-!
# A much wider Capri-Milli, all weights trained together: nearly the best last write

**The bound** (`rest_excess_le`). The last matrix rests for the loss of its stage (`RestsAt`: a
critical point that is no strict saddle), the features of the questions can be read off by rows
`duals` of squared length at most `reach²`, the features have squared length at most `size²`, the
rows of the table have mean square at most `1`, and there are more channels than classes. Then no
write of mean square at most `1` gives any question a loss smaller by more than

`restExcess = 3 N C reach² (decay eps + size² N reach √(2 scale eps decay))`,

with `N` questions and `C` channels. This holds for every positive decay, and `restExcess` tends to
`0` with the decay (`tendsto_restExcess`) while `reach` and `size` stay bounded.

The loss is convex in the write, so the bound is one on the slope. Up to small terms the first-order
equation leaves only the part of the slope along the write. Where it points against the write no
write of mean square at most `1` is better. Where it points along the write the second-order test
makes it small.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, in the real arithmetic
of `CapriMilli.V3.Defs`. The constants are those of this proof; nothing says that they are sharp.
-/

@[expose] public section

open Filter Topology
open Transformer.Landscape.Neural (crossEntropy meanSquare)

namespace Transformer.CapriMilli.Wide

/-- By how much the last write of a question may miss the best one at a point of rest. -/
noncomputable def restExcess (questions channels reach size scale eps decay : ℝ) : ℝ :=
  3 * questions * channels * reach ^ 2 *
    (decay * eps + size ^ 2 * questions * reach * √(2 * scale * eps * decay))

/-- **The excess tends to `0` with the decay.** -/
theorem tendsto_restExcess (questions channels reach size scale eps : ℝ) :
    Tendsto (restExcess questions channels reach size scale eps) (𝓝 0) (𝓝 0) := by
  have continuous : Continuous (restExcess questions channels reach size scale eps) := by
    unfold restExcess
    fun_prop
  simpa [restExcess] using continuous.tendsto 0

/-- The arithmetic of the bound: `along` is the slope along the write, `across` its pairing with
another write, and `growth` the squared length of the matrix. -/
theorem excess_arithmetic {questions channels reach size eps decay growth along across overlap cross
    root height : ℝ} (questions_pos : 0 < questions) (channels_pos : 0 < channels)
    (eps_pos : 0 < eps) (decay_pos : 0 < decay) (reach_nonneg : 0 ≤ reach)
    (height_nonneg : 0 ≤ height)
    (test : along ≤ questions * decay * channels * root ^ 2 * reach ^ 2)
    (equation : across - along * overlap / channels = -(questions * decay * root * cross))
    (overlap_le : |overlap| ≤ channels) (cross_le : cross ^ 2 ≤ growth * reach ^ 2 * channels)
    (root_le : root ^ 2 ≤ eps + growth * size ^ 2 / channels)
    (growth_le : decay * growth ≤ questions * channels * reach * height)
    (long : 1 ≤ reach ^ 2 * size ^ 2) :
    along - across ≤ 3 * questions * channels * reach ^ 2 *
      (decay * eps + size ^ 2 * questions * reach * height) := by
  set small := decay * eps + size ^ 2 * questions * reach * height with small_eq
  have small_nonneg : 0 ≤ small := by positivity
  have divisor : decay * root ^ 2 ≤ small := by
    calc decay * root ^ 2 ≤ decay * (eps + growth * size ^ 2 / channels) :=
          mul_le_mul_of_nonneg_left root_le decay_pos.le
      _ = decay * eps + decay * growth * (size ^ 2 / channels) := by ring
      _ ≤ decay * eps + questions * channels * reach * height * (size ^ 2 / channels) := by gcongr
      _ = small := by
        rw [small_eq]
        field_simp
  have decayed : decay * growth ≤ channels * reach ^ 2 * small := by
    calc decay * growth ≤ questions * channels * reach * height * 1 := by rwa [mul_one]
      _ ≤ questions * channels * reach * height * (reach ^ 2 * size ^ 2) := by gcongr
      _ = channels * reach ^ 2 * (size ^ 2 * questions * reach * height) := by ring
      _ ≤ _ := by
        rw [small_eq]
        gcongr
        linarith [mul_pos decay_pos eps_pos]
  have first : along ≤ questions * channels * reach ^ 2 * small := by
    refine test.trans ?_
    calc _ = questions * channels * reach ^ 2 * (decay * root ^ 2) := by ring
      _ ≤ _ := by gcongr
  have second : decay * root * cross ≤ channels * reach ^ 2 * small := by
    refine le_of_sq_le_sq ?_ (by positivity)
    calc (decay * root * cross) ^ 2 = decay * root ^ 2 * (decay * cross ^ 2) := by ring
      _ ≤ small * (decay * (growth * reach ^ 2 * channels)) := by gcongr
      _ = small * (reach ^ 2 * channels) * (decay * growth) := by ring
      _ ≤ small * (reach ^ 2 * channels) * (channels * reach ^ 2 * small) := by gcongr
      _ = _ := by ring
  have share : 0 ≤ 1 - overlap / channels ∧ 1 - overlap / channels ≤ 2 := by
    have both := abs_le.1 overlap_le
    constructor
    · linarith [(div_le_one channels_pos).2 both.2]
    · linarith [(le_div_iff₀ channels_pos).2 (by linarith : -1 * channels ≤ overlap)]
  have third : along * (1 - overlap / channels) ≤ questions * channels * reach ^ 2 * small * 2 :=
    (mul_le_mul_of_nonneg_right first share.1).trans (mul_le_mul_of_nonneg_left share.2
      (by positivity))
  have fourth := mul_le_mul_of_nonneg_left second questions_pos.le
  have split : along - across =
      along * (1 - overlap / channels) + questions * (decay * root * cross) := by
    rw [mul_sub, mul_one, ← mul_div_assoc]
    linarith
  rw [split]
  linarith

variable {question unit channel category : Type*} [Fintype question] [Fintype unit]
  [Fintype channel] [Fintype category] {eps scale decay : ℝ} {features : question → unit → ℝ}
  {base : question → channel → ℝ} {rows : category → channel → ℝ} {target : question → category}
  {down : EuclideanSpace ℝ (unit × channel)} {item : question} {reach size : ℝ}

omit [Fintype question] in
/-- A row that reads off a question is long when the features are short. -/
theorem ReadsOff.one_le {dual : unit → ℝ} (reads : ReadsOff features item dual)
    (dual_le : dual ⬝ᵥ dual ≤ reach ^ 2)
    (features_le : features item ⬝ᵥ features item ≤ size ^ 2) : 1 ≤ reach ^ 2 * size ^ 2 := by
  have product := dotProduct_sq_le dual (features item)
  rw [reads.1, one_pow] at product
  exact product.trans (mul_le_mul dual_le features_le (dotProduct_self_nonneg' _) (sq_nonneg _))

/-- **At rest every question has nearly the best last write.** -/
theorem rest_excess_le (eps_pos : 0 < eps) (decay_pos : 0 < decay)
    (scale_nonneg : 0 ≤ scale) (reach_nonneg : 0 ≤ reach)
    (room : Fintype.card category < Fintype.card channel)
    (rows_le : ∀ answer, rows answer ⬝ᵥ rows answer ≤ Fintype.card channel)
    (features_le : ∀ item, features item ⬝ᵥ features item ≤ size ^ 2)
    {duals : question → unit → ℝ} (reads : ∀ item, ReadsOff features item (duals item))
    (duals_le : ∀ item, duals item ⬝ᵥ duals item ≤ reach ^ 2)
    (rests : RestsAt (stageLoss eps scale decay features base rows target) down)
    (item : question) {write : channel → ℝ} (write_le : write ⬝ᵥ write ≤ Fintype.card channel) :
    crossEntropy (scoresAfter scale rows (base item) (written eps features down item))
        (target item) ≤
      crossEntropy (scoresAfter scale rows (base item) write) (target item) +
        restExcess (Fintype.card question) (Fintype.card channel) reach size scale eps decay := by
  have : Nonempty question := ⟨item⟩
  have : Nonempty channel := Fintype.card_pos_iff.1 ((Nat.zero_le _).trans_lt room)
  have questions : (0 : ℝ) < Fintype.card question := by exact_mod_cast Fintype.card_pos
  have channels : (0 : ℝ) < Fintype.card channel := by exact_mod_cast Fintype.card_pos
  have growth := rest_decay_le eps_pos decay_pos scale_nonneg reach_nonneg rows_le rests reads
    duals_le
  have test := rest_second_order eps_pos decay_pos room rests (reads item)
  have equation := rest_first_order eps_pos rests (reads item) write
  have convex := crossEntropy_sub_le (base item) (target item) scale rows
    (written eps features down item) write
  have pairing := (abs_le.1 (abs_dotProduct_le_of_le channels.le
    (written_dotProduct_self_le (features := features) eps_pos down item) write_le))
  have long := (reads item).one_le (duals_le item) (features_le item)
  have cross : (through down (duals item) ⬝ᵥ write) ^ 2 ≤
      ‖down‖ ^ 2 * reach ^ 2 * Fintype.card channel :=
    (dotProduct_sq_le _ _).trans (mul_le_mul ((through_dotProduct_self_le down _).trans
      (mul_le_mul_of_nonneg_left (duals_le item) (sq_nonneg _))) write_le
        (dotProduct_self_nonneg' _) (by positivity))
  have root_sq : writeRoot eps (through down (features item)) ^ 2 ≤
      eps + ‖down‖ ^ 2 * size ^ 2 / Fintype.card channel := by
    rw [writeRoot_sq eps_pos]
    gcongr
    exact (through_dotProduct_self_le down _).trans
      (mul_le_mul_of_nonneg_left (features_le item) (sq_nonneg _))
  simp only [stageSlope] at test equation
  have total := excess_arithmetic questions channels eps_pos decay_pos reach_nonneg
    (Real.sqrt_nonneg _) (test.trans (mul_le_mul_of_nonneg_left (duals_le item)
      (by positivity))) equation (abs_le.2 pairing) cross root_sq growth long
  rw [restExcess]
  linarith

/-! The witnesses. For the bound itself they are in `JointNearly.lean`. -/

example := excess_arithmetic (questions := 1) (channels := 1) (reach := 1) (size := 1) (eps := 1)
  (decay := 1) (growth := 0) (along := 0) (across := 0) (overlap := 0) (cross := 0) (root := 1)
  (height := 0) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)

example := (readsOff_one 0).one_le (reach := 1) (size := 1) (by simp [dotProduct])
  (by simp [dotProduct])

end Transformer.CapriMilli.Wide
