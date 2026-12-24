module

public import Transformer.CapriMilli.Wide.JointPaceQuiet
public import Transformer.CapriMilli.Wide.JointPaceReach
public import Transformer.CapriMilli.Wide.JointRateNetwork
public import Transformer.CapriMilli.Wide.JointRateTable

/-!
# A much wider Capri-Milli at one learning rate: a small table and a quiet attention

`Fit level weights`: the table starts at the level `level` (`LevelTable`), and the squares of the
matrix of the values times the squares of `Out` are below `level · eps / 2`. In a network with one
block and one pass such weights have nearly orthogonal class rows, and the stream before the last
write pairs little with them (`Fit.evenNetwork`): the own row of the last token gives at most
`2 size` and the attention at most `size`.

The condition is open in the weights (`isOpen_fit`), so it holds in a neighbourhood too.

Source: `experiments/capri_milli_v3/capri_milli_v3.cu`, `struct Reference`, in the real arithmetic
of `CapriMilli.V3`; the start is chosen here.
-/

@[expose] public section

open Transformer.Capri (Channel Token rowEps)
open Transformer.CapriMilli.V3
open Transformer.Landscape.Neural (meanSquare)

namespace Transformer.CapriMilli.Wide

variable {shape : Shape} {level : ℝ}

/-- A small table and a quiet attention. -/
structure Fit (level : ℝ) (weights : Weights (divisionShape shape)) : Prop where
  table : LevelTable level fun (token : Token (divisionShape shape).toShape) channel =>
    weights (.table token channel)
  quiet : valueSquares weights (lastBlock _) * outSquares weights (lastBlock _) <
    level * rowEps / 2

/-- **Such weights are an even network.** -/
theorem Fit.evenNetwork (one_block : shape.layers = 1) (one_pass : shape.passes = 1)
    {weights : Weights (divisionShape shape)} (fit : Fit level weights) (level_pos : 0 < level)
    (level_le : level ≤ 1 / 8) (activationBound : ℝ) :
    EvenNetwork (4 / 5 * level * (divisionShape shape).width) activationBound weights := by
  have eps_pos := rowEps_pos
  have count : (Fintype.card (Channel (divisionShape shape).toShape) : ℝ) =
      (divisionShape shape).width := by rw [card_channel]
  have channels : Nonempty (Channel (divisionShape shape).toShape) :=
    Fintype.card_pos_iff.1 (by
      rw [card_channel]
      exact Nat.mul_pos shape.heads.pos (Nat.mul_pos two_pos shape.bands.pos))
  have width_pos : (0 : ℝ) < (divisionShape shape).width := by
    rw [← count]
    exact_mod_cast Fintype.card_pos
  have rows := fit.table.evenRows level_pos level_le
  rw [count] at rows
  refine ⟨rows, fun question row => ?_⟩
  set size := 4 / 5 * level * (divisionShape shape).width with size_eq
  have size_pos : 0 < size := by positivity
  have scale_sq : writeScale (divisionShape shape) ^ 2 = 1 / 2 := by
    have square := writeScale_sq (divisionShape shape)
    rw [show (divisionShape shape).layers = 1 from one_block,
      show (divisionShape shape).passes = 1 from one_pass, PNat.one_coe, Nat.cast_one] at square
    linarith
  set before := attentionWrite weights (lastBlock (divisionShape shape)) 2 fun key =>
    tableRow weights (questionTokens question key) with before_eq
  have stream : lastStream activationBound weights question =
      tableRow weights (questionTokens question 2) + writeScale (divisionShape shape) • before := by
    rw [lastStream_of_one_block one_block]
    rfl
  have short : before ⬝ᵥ before ≤ 5 / 8 * size := by
    have quiet := meanSquare_attentionWrite_le weights (lastBlock (divisionShape shape)) 2
      (visible := fun key => tableRow weights (questionTokens question key))
        fun key => tableRow_dotProduct_self_le weights _
    have small : valueSquares weights (lastBlock _) * outSquares weights (lastBlock _) / rowEps ≤
        level / 2 := by
      rw [div_le_iff₀ eps_pos]
      linarith [fit.quiet]
    have := mul_le_mul_of_nonneg_left (quiet.trans small) width_pos.le
    rw [dotProduct_self_eq_card_mul, count]
    refine this.trans (le_of_eq ?_)
    rw [size_eq]
    ring
  have own : |tableRow weights (questionTokens question 2) ⬝ᵥ tableRow weights row| ≤ 2 * size :=
    abs_dotProduct_le_of_le (by positivity) (rows.high _) (rows.high _)
  have paired : |writeScale (divisionShape shape) * (before ⬝ᵥ tableRow weights row)| ≤ size := by
    refine abs_le_of_sq_le_sq ?_ size_pos.le
    have product := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ before (tableRow weights row)
    simp only [sq (before _), sq (tableRow weights row _)] at product
    rw [mul_pow, scale_sq]
    have bound := product.trans (mul_le_mul short (rows.high row)
      (dotProduct_self_nonneg _) (by positivity))
    change (before ⬝ᵥ tableRow weights row) ^ 2 ≤ _ at bound
    nlinarith [sq_nonneg size]
  rw [stream, add_dotProduct, smul_dotProduct, smul_eq_mul]
  exact (abs_add_le _ _).trans (by linarith)

/-- The condition is open. -/
theorem isOpen_fit (level : ℝ) :
    IsOpen {weights : Weights (divisionShape shape) | Fit level weights} := by
  have split : {weights : Weights (divisionShape shape) | Fit level weights} =
      (fun weights token channel => weights (.table token channel)) ⁻¹'
          {raw | LevelTable level raw} ∩
        {weights | valueSquares weights (lastBlock _) * outSquares weights (lastBlock _) <
          level * rowEps / 2} :=
    Set.ext fun weights => ⟨fun fit => ⟨fit.table, fit.quiet⟩, fun ⟨table, quiet⟩ => ⟨table, quiet⟩⟩
  rw [split]
  refine ((isOpen_levelTable level).preimage (by fun_prop)).inter (isOpen_lt ?_ continuous_const)
  unfold valueSquares outSquares
  fun_prop

/-! `JointRateStartFit.lean` applies `Fit.evenNetwork` to weights taken from their law. -/

end Transformer.CapriMilli.Wide
