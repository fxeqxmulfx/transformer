import type { Article } from "./articles.ts";
import protocol from "../../../capri/README.md?url&no-inline";
import cpuForward from "../../../capri/src/engine/milli_division/cpu/reference.rs?url&no-inline";
import summary from "../../../capri/examples/milli_division_summary.rs?url&no-inline";
import capriNorm from "../../../../src/Transformer/Rotate90/CapriMicro/CapriNorm.lean?url&no-inline";
import scoreNormalization from "../../../../src/Transformer/CapriMilli/ScoreNormalization.lean?url&no-inline";
import initializationLaw from "../../../../src/Transformer/CapriInitialization/Law.lean?url&no-inline";

export const attentionNormOrder: Article = {
  id: "capri-milli-attention-normalization-order",
  title: "Normalization order and residual scaling matter — Part 2 (WIP)",
  lead: "Does normalization help in the same places when the attention write uses a multiplier of 1? The original 20,736 runs give us a comparison. The expanded sweep starts every layout from initialization.",
  topic: "experiments",
  createdAt: "2026-12-04T15:44:16Z",
  updatedAt: "2026-12-05T21:27:07Z",
  minutes: 17,
  sections: [
    {
      title: "TL;DR",
      paragraphs: [
        "The planned GPU sweep crosses both attention residual gains with all four score normalization orders. Each of its 6,144 layouts starts from initialization at three depths and three seeds. The results below come from the earlier experiments.",
        "Capri-Milli keeps Capri-Norm on the tied embedding rows, after ReLU, and after Down. The earlier long-run comparison favored attention mask 12290. It uses one RMS divisor for projected Q and K, RMSNorm on the score row before SSMax, and RMSNorm after the output projection. Both residual writes are normalized before the depth multiplier. The Q, K and V projections read the raw residual state.",
        "Capri-Initialization gives each projection weight an independent centered Gaussian draw. Up and the four attention projections read the full model width d and use variance 1/d. Down reads H FFN channels and uses variance 1/H. The tied table uses 1/d from its row width. SSMax scales start at 1 and LeRoPE log-frequency offsets at 0.",
        "Each attention head has width d / head_count. The score RMSNorm in the tested layout receives the dot products divided by √(d / head_count). With up to 10,000 updates, 12290 solves every held-out division in six of nine runs. Adding RMSNorm on the V input gives five of nine. Switching to separate Q/K divisors gives three of nine.",
      ],
    },
    {
      title: "Follow one update through the graph",
      paragraphs: [
        "The graph opens on mask 0 with all optional switches off. The accuracy figures come from the original 1,000-update sweep. Follow the attention update and the skip as they meet at the residual addition. Two switches extend the graph beyond that sweep. Bit 16384 sets the attention residual gain to 1. The FFN write uses the depth multiplier in every layout. Bit 32768 normalizes the scores on both sides of SSMax. At depth 128, try the first switch and watch the attention multiplier change from 1/16 to 1.",
      ],
      capriMilliGraph: "division",
    },
    {
      title: "What are we adding?",
      paragraphs: [
        "What is 1 divided by 2 modulo 97? Look for something you can double to get a remainder of 1. Try 49. Doubling it gives 98, which leaves 1. The experiment hides half of the 9,312 answers and asks the model to fill them in.",
        "The model gets two tokens, the numerator and the nonzero denominator. In each block, attention takes the incoming state and computes an update. Give that update a depth multiplier, add it to the incoming state, and send the resulting vector to the feed-forward network. The branch that carries the incoming state to the addition is the skip.",
        "Picture the addition as a junction with two inputs and one output. You can normalize the sum after the junction, the skip before it, or the already scaled update before it. Try following both branches in the model graph as they reach the junction.",
      ],
      relatedArticle: "modular-division-mod-97",
    },
    {
      title: "What do we keep from Capri-Norm?",
      paragraphs: [
        "Try scoring the tied embedding rows (4, 0) and (2, 2) against a final state of (1, 1). Both raw dot products are 4. If the rows are normalized first, which one gives the larger score?",
        "Set epsilon to zero in these two-channel examples. The normalized rows are (√2, 0) and (1, 1), giving scores √2 and 2. With their RMS values matched, alignment with the state decides the result. The same normalized rows are used for the input lookup.",
        "Inside the FFN, take the Up outputs (−3, 2) and (−6, 4). ReLU gives (0, 2) and (0, 4). RMSNorm after ReLU makes both (0, √2), so Down sees the same activation in this example. After Down, a write with RMS 3 is brought to RMS 1. The depth multiplier then sets its RMS at the addition to 1/16 at depth 128. This is the same order we test for the attention write.",
      ],
      relatedArticle: "normalization-order-and-residual-scaling-matter",
    },
    {
      title: "How do we measure one switch?",
      paragraphs: [
        "Imagine two runs at depth 64 on seed 23. One normalizes the skip before the sum, and one leaves it alone. Keep all their other settings the same. Sharing the seed gives both runs the same split, starting weights and minibatch order at this depth. Now make that same comparison for every choice of the other settings, every seed and every depth.",
        "Peak accuracy is the highest held-out accuracy recorded for a run, including step zero. For each pair, subtract the peak with the norm off from the peak with it on. The table ranks settings by the size of their mean change in percentage points. For Q/K projection norms and score norms, we compare each mode with the setting that leaves that site unnormalized.",
        "After we choose a setting, we filter the saved grid for the next comparison. If we keep the skip norm off, for example, both runs in every later pair have the skip norm off. We then take the same peak difference for whichever switch we are testing next.",
      ],
      table: {
        caption: "Full-grid comparisons ranked by the absolute change in mean peak accuracy.",
        headings: ["What gets normalized", "Pairs", "Mean peak change", "Perfect runs, off → on"],
        rows: [
          ["4 · Residual sum", "10,368", "−9.88 pp", "196 → 0"],
          ["32 · Skip branch", "10,368", "−9.79 pp", "196 → 0"],
          ["256 · Output after depth gain", "10,368", "−9.21 pp", "196 → 0"],
          ["2048 · Scores after SSMax", "6,912", "+1.46 pp", "41 → 58"],
          ["8192 · Scores before SSMax", "6,912", "+1.40 pp", "41 → 97"],
          ["2 · Output before depth gain", "10,368", "+1.35 pp", "64 → 132"],
          ["24 · Separate projected Q/K", "6,912", "+0.43 pp", "53 → 65"],
          ["4096 · Shared projected Q/K", "6,912", "+0.41 pp", "53 → 78"],
          ["128 · Weighted value sum", "10,368", "−0.11 pp", "97 → 99"],
          ["V input", "10,368", "+0.09 pp", "98 → 98"],
          ["64 · Projected V", "10,368", "−0.04 pp", "92 → 104"],
          ["Q/K inputs", "10,368", "+0.01 pp", "89 → 107"],
        ],
      },
      attentionNormEffects: true,
      sources: [
        { label: "Grid protocol and results", href: protocol },
      ],
    },
    {
      title: "Bit 4 · What if we normalize the sum?",
      paragraphs: [
        "Imagine a two-channel skip of (2, 0) and an already scaled attention update of (0, 1). Their sum is (2, 1). Before reading on, try doubling both vectors. What changes about the sum, and what changes about its direction?",
        "The sum becomes (4, 2). Its direction is the same, and it is twice as long. RMSNorm divides each component by the square root of the mean of their squares plus a small epsilon. For (2, 1), that divisor is about 1.58. For (4, 2), it is about 3.16. Both vectors come out near (1.26, 0.63). We use two channels here so you can do the arithmetic by hand. The actual model has 32.",
        "Bit 4 does this after adding the attention update. The normalized sum supplies the FFN input and the skip around the FFN. A change in the size of the sum can therefore largely disappear at this junction, even when that change was created by the attention update.",
        "Across 10,368 pairs, enabling bit 4 lowered mean peak accuracy by 9.88 percentage points. At depth 64 on seed 23, mask 7746 got all 4,656 answers at step 700. Add just bit 4, giving mask 7750, and the best score over the entire run is 102.",
      ],
    },
    {
      title: "Bit 32 · What if we normalize the skip?",
      paragraphs: [
        "Suppose the skip has RMS 2 and the scaled attention update has RMS ⅛. The update is one-sixteenth the size of the skip in RMS units. Before reading on, shrink the skip to RMS 1. What fraction is the update now?",
        "It is one-eighth. The update stayed the same size while the incoming state became smaller at the addition. If the incoming state had RMS below 1, normalizing it could make the skip larger instead. In both cases, changing only the skip changes the balance between the two branches.",
        "Bit 32 uses the normalized incoming state on that branch. At this block the attention projections still read the input their own switches select. The sum now carries a different state into the FFN, so later blocks can see a different input too.",
        "Across the grid, bit 32 lowered mean peak accuracy by 9.79 percentage points. At the same depth and seed as before, turning on only bit 32 changes mask 7746 to 7778. Its best score is 101 of 4,656.",
      ],
    },
    {
      title: "Bit 256 · What if we normalize the scaled update?",
      paragraphs: [
        "At depth 128, imagine the output projection produces a vector with RMS 2. The depth multiplier is 1/16. The update that reaches the sum has RMS ⅛. Move RMSNorm between the multiplier and the sum. What is the update's RMS now?",
        "It comes back to nearly 1. Flip the order, normalizing first and multiplying second, and the update arrives with RMS near 1/16. The multiplier is one divided by the square root of twice the number of blocks. The more blocks there are, the smaller it makes each write when applied last. RMSNorm after that multiplier largely cancels its effect on the update's magnitude when the update's RMS is large relative to the square root of epsilon.",
        "Bit 256 puts RMSNorm after the multiplier. Its mean peak accuracy fell by 9.21 percentage points. Mask 7746 already normalizes before the multiplier. Adding bit 256 as well gives mask 8002, with a best score of 127 on the same seed and depth. All four runs in this comparison used the CPU.",
      ],
      sources: [
        { label: "Scalar reference for the attention and FFN updates", href: cpuForward },
      ],
    },
    {
      title: "Which switches do we leave off?",
      paragraphs: [
        "Take any of the 196 perfect runs and turn on just one of the three bits. Its paired run falls short of 100%, whichever bit we choose. Mean peak accuracy also fell in all nine depth and seed groups for each of the three comparisons.",
        "We fix bits 4, 32 and 256 off here. This keeps all 196 perfect runs and leaves 2,592 cases, with 288 masks per depth and seed. The next two entries in the full-grid ranking are the two score norm modes. We compare them within these 2,592 saved cases.",
      ],
    },
    {
      title: "Bit 2048 · What if we normalize after SSMax?",
      paragraphs: [
        "The last token can attend to two keys. Suppose their scores after SSMax are 3 and −3. The gap is 6, so softmax gives the stronger key about 99.8% of the attention weight. Before reading on, try dividing each score by their RMS. How much weight can the stronger key get now?",
        "The RMS is 3. Up to the small epsilon in RMSNorm, the scores become 1 and −1. The gap drops to 2. For two keys, the weight is 1 / (1 + exp(−gap)), meaning one divided by one plus the exponential of the negative score gap. At a gap of 2 the stronger key gets about 88.1%.",
        "That 88.1% is a ceiling for bit 2048 in this two-key comparison. After RMSNorm, the sum of the two squared scores is at most 2. The squared gap is at most twice that sum, so the gap can be at most 2. With bit 8192, we normalize before SSMax, so the learned SSMax multiplier can still stretch the normalized gap.",
        "Keep bits 4, 32 and 256 off. For each score mode, compare against the same runs with neither score norm enabled. This gives 864 pairs per comparison. The order by mean peak accuracy from the full grid carries over to the smaller set.",
      ],
      table: {
        caption: "Each score mode uses no score norm as its reference. The full grid has 6,912 pairs per comparison. Keeping three bits off leaves 864 pairs and retains all the perfect runs.",
        headings: ["Score normalization", "Full grid · mean peak change", "Three bits off · mean peak change", "Perfect runs"],
        rows: [
          ["Off", "—", "—", "41"],
          ["After SSMax · 2048", "+1.46 pp", "+11.12 pp", "58"],
          ["Before SSMax · 8192", "+1.40 pp", "+10.96 pp", "97"],
        ],
      },
      closingParagraphs: [
        "Try the score switches at depth 32 on seed 11. With score RMSNorm off, mask 4098 peaks at 693 correct answers. Moving to the norm after SSMax gives mask 6146 and a peak of 4,492. Both runs used CPU and share the rest of their settings.",
        "By mean peak accuracy, bit 2048 comes next after the three residual sites. With those sites off, its average gain is +21.22 percentage points at depth 32, +10.30 at depth 64 and +1.85 at depth 128. Bit 8192 leads if the question is how often a run solves every held-out division.",
      ],
    },
    {
      title: "Bit 8192 · Can SSMax sharpen scores after RMSNorm?",
      paragraphs: [
        "Take the same pair of scores, 3 and −3, this time before SSMax. RMSNorm brings them close to 1 and −1. The measured sweep used s × ln(n + 1), where s is the learned head gain and n is the zero-based query row. Two keys are visible on row 1, giving a multiplier of s × ln(2). What happens to the stronger key's weight when s goes from 1 to 2?",
        "With s = 1, the gap is about 2 × ln(2). Exponentiating that gap gives odds of 4 to 1, so the stronger key gets about 80% of the weight. With s = 2, the gap doubles. The odds become 16 to 1 and the weight rises to about 94.1%. Doing RMSNorm first lets the learned scale push the weight past the 88.1% ceiling we found for bit 2048.",
        "The current Capri-Milli v1 rule is s × ln(n + e), where e is Euler’s number. On the same row with s = 1, the gap is about 2 × ln(1 + e). That gives odds of about 13.8 to 1 and a weight of 93.3%. This is a calculation on the example scores. The measured accuracies below come from the earlier sweep.",
        "With the three residual norms off, bit 8192 gained 10.96 percentage points in mean peak accuracy in 864 pairs against runs without a score norm. Split those pairs by depth and the largest gain comes from 32 blocks.",
      ],
      table: {
        caption: "Bit 8192 compared with no score normalization, with bits 4, 32 and 256 off. Each row contains 288 pairs.",
        headings: ["Depth", "Change in mean peak accuracy", "Perfect runs, norm off → on"],
        rows: [
          ["32", "+24.51 pp", "28 → 69"],
          ["64", "+7.26 pp", "13 → 23"],
          ["128", "+1.13 pp", "0 → 5"],
        ],
      },
      closingParagraphs: [
        "On the same depth-32 and seed-11 comparison, move the norm before SSMax. Mask 12290 reaches all 4,656 answers at step 780. At depth 64 on seed 17, both modes reach 100% on CPU. Normalizing after SSMax gets there at step 510, and normalizing before SSMax gets there at step 790.",
        "Compare the two normalization orders directly at depth 64. There, 30 runs reached 100% with the norm after SSMax and 23 with it before. The overall advantage in perfect runs for bit 8192 comes from the shallower and deeper stacks. The example shows what the learned scale can do to the weights. The sweep measures how often each layout solves the division task.",
      ],
    },
    {
      title: "Which order preserves the multiplier?",
      paragraphs: [
        "Follow a write through Capri-Norm, mask 675. The Down projection produces a new update. RMSNorm sets its scale, the depth multiplier sets how big a step it takes, and the residual addition combines it with the existing state. At depth 128, applying the depth multiplier last means the normalized update reaches the sum with RMS close to 1/16.",
        "Use that same order when we want a multiplier to control what the next operation sees. In attention, the dot products produce the scores. RMSNorm sets their scale, SSMax can still change the gap, and softmax uses the result to assign weights. With the norm after SSMax, a common positive multiplier mostly cancels out of RMSNorm once the scores are large relative to the square root of epsilon.",
        "We keep bit 8192 on as our fourth choice. It preserves that control and gives 97 perfect runs compared with 58 after SSMax, where mean peak accuracy is 0.16 percentage points higher. This leaves 864 recorded runs for the next comparisons.",
      ],
      relatedArticle: "normalization-order-and-residual-scaling-matter",
      sources: [
        { label: "Capri-Norm mask 675 and its residual update in Lean", href: capriNorm },
      ],
    },
    {
      title: "Can we remove the head-width divisor?",
      paragraphs: [
        "Take two raw scores (6, −2) in a head with four channels. Dividing by √4 gives (3, −1), whose mean square is 5. Use ε = 1 for this example so we can do the arithmetic by hand. RMSNorm divides (3, −1) by √6. What ε would give the same normalized pair if we started from the raw scores?",
        "The raw scores have mean square 20. With ε = 4, RMSNorm divides them by √24, which is twice √6. Both the scores and their divisor are twice as large, so the normalized pair is the same.",
        "Let s be the row of dot products for one query and its visible keys in one head. Write d_head = d / head_count for the width of that head, and m for the mean of the squared scores in s. Dividing the scores by √(d_head) divides their mean square by d_head. RMSNorm with a positive ε then gives (s / √(d_head)) / √(m / d_head + ε). Multiply the numerator and denominator by √(d_head) to get s / √(m + d_head × ε). That is RMSNorm on the raw scores with epsilon d_head × ε.",
        "The division runs have d = 32, one head, and score ε = 0.00001. We can therefore remove the division by √32 and use score ε = 0.00032. In exact arithmetic the normalized scores are identical, so the learned SSMax multiplier and softmax give the same attention weights. The rearrangement can change floating-point rounding.",
      ],
      sources: [
        { label: "Lean: equality of score RMSNorm and SSMax weights", href: scoreNormalization },
        { label: "Scalar reference for score RMSNorm before SSMax", href: cpuForward },
      ],
    },
    {
      title: "Bit 2 · How big is the next write?",
      paragraphs: [
        "Imagine two outputs from the attention projection at depth 128. One has RMS 4 and the other has RMS ½. The depth multiplier is 1/16. Without a norm at this site, the writes that reach the skip addition have RMS ¼ and 1/32. What would happen to their sizes if we normalized each output before multiplying?",
        "Each output now has RMS close to 1, so each write arrives with RMS close to 1/16. Bit 2 puts RMSNorm at exactly that spot. This is the direct counterpart of the norm after Down in mask 675. The update has already been computed, and the depth multiplier still sets its size at the addition.",
        "Once the score site is chosen, bit 2 is the next setting in the full-grid ranking. It also has the largest mean peak effect when we hold the four chosen settings in place.",
      ],
      table: {
        caption: "Bit 2 compared with the same layout with bit 2 off. Each row uses saved pairs from the original sweep.",
        headings: ["Which pairs count", "Pairs", "Mean peak change", "Perfect runs, off → on"],
        rows: [
          ["Full grid", "10,368", "+1.35 pp", "64 → 132"],
          ["Bits 4, 32 and 256 off", "1,296", "+8.27 pp", "64 → 132"],
          ["Three bits off and bit 8192 on", "432", "+9.96 pp", "34 → 63"],
        ],
      },
      closingParagraphs: [
        "To revisit this comparison in the model graph, select 32 blocks. On seed 23, turning bit 2 on moves the peak from 4,455 correct answers in mask 12288 to 4,654 in mask 12290. Now select 64 blocks. For the same seed and masks, the peak drops from 1,492 to 779. Both pairs ran on CPU.",
        "Across the 432 pairs in the final row, 54 reach 100% only with bit 2 on, 25 only with it off, and 9 either way. The mean peak gains at depths 32, 64 and 128 are +11.64, +5.65 and +12.59 percentage points. So bit 2 is next under both rankings, and the individual runs show how varied the effect can be.",
      ],
    },
    {
      title: "Projected Q/K · What does a shared divisor keep?",
      paragraphs: [
        "Suppose a token produces a query (4, 0) and a key (1, 0). The query is four times as long as the key. If you normalize each vector by its own RMS, what happens to that ratio?",
        "Both vectors end up close to (√2, 0). Give them one divisor instead. The RMS of the four coordinates together is √(17/4), about 2.06. The query and key become roughly (1.94, 0) and (0.49, 0). Dividing both by the same number keeps their four-to-one length ratio.",
        "Each token and head gets its own divisor in the shared mode. Attention can still compare a query from one token with a key from another, so the preserved ratio is between the Q and K of the same token. The model applies the norm after the projections and before LeRoPE. Mask 24 sets bits 8 and 16 for two separate divisors. Bit 4096 selects the shared divisor.",
        "For a two-key example, take two tokens whose queries are both (1, 0) and whose keys are (4, 0) and (1, 0). Leave out the rotary angles and epsilon for this calculation. With separate divisors both keys become (√2, 0), so a query gives them equal scores. With a shared divisor per token, their first coordinates are about 1.94 and 1.41. The query can still tell the keys apart. Score RMSNorm rescales that difference but cannot create one from equal scores.",
        "In the model graph, select 32 blocks and look at seed 11. The shared divisor in 12290 reaches 100% at step 780. With separate divisors, mask 8218 peaks at 910 correct answers in the first 1,000 updates. Turning off Q/K projection norms gives mask 8194, which reaches 100% at step 850. These three runs used CPU and differ only at the projected Q/K site.",
      ],
      table: {
        caption: "Projected Q/K normalization. Each contrast uses 6,912 pairs in the full grid and 288 after the four choices. Bit 2 takes both values across the pairs.",
        headings: ["Comparison", "Full grid · mean peak change", "Four settings fixed · mean peak change", "Perfect runs · four fixed"],
        rows: [
          ["Raw → separate", "+0.43 pp", "+1.79 pp", "29 → 26"],
          ["Raw → shared", "+0.41 pp", "+4.46 pp", "29 → 42"],
          ["Separate → shared", "−0.01 pp", "+2.67 pp", "26 → 42"],
        ],
      },
      closingParagraphs: [
        "The full-grid mean peaks are nearly equal for the separate and shared modes. In the layouts we retain, the shared divisor has the higher mean peak and more perfect runs. Depth 64 shows why the two metrics are worth keeping. There, the shared mode reaches 100% in 11 runs rather than 5 with raw projections, while mean peak accuracy falls by 0.39 percentage points.",
      ],
    },
    {
      title: "Which five masks lead before the next choice?",
      paragraphs: [
        "With the first four settings in place, there are 96 masks and nine runs per mask. Suppose two masks each solve the test in three runs. Which does better if we also count correct answers in the other six? We rank by perfect runs first and use mean peak accuracy across all nine runs to break ties.",
      ],
      table: {
        caption: "Top five among the 96 masks with bits 4, 32 and 256 off and 8192 on. Each depth has three seeds.",
        headings: ["Mask", "Perfect runs at depths 32 / 64 / 128", "Mean peak accuracy", "Bit 2"],
        rows: [
          ["13827", "1 / 1 / 1", "64.93%", "On"],
          ["8386", "2 / 1 / 0", "62.47%", "On"],
          ["8347", "3 / 0 / 0", "57.20%", "On"],
          ["13889", "2 / 1 / 0", "56.56%", "Off"],
          ["8219", "1 / 1 / 1", "56.25%", "On"],
        ],
      },
      closingParagraphs: [
        "A ranking by mean peak accuracy alone would put mask 8258 first at 65.16%. It has two perfect runs. Mask 13827 has three, one at each depth, so it leads here.",
      ],
    },
    {
      title: "What do we keep after the top five?",
      paragraphs: [
        "We fix bit 2 on as the fifth choice. Its mean peak gain is positive at all three depths, and the matched count of perfect runs rises from 34 to 63. With bit 2 on, the first three masks keep their places, 8219 moves to fourth, and 8194 enters in fifth.",
        "This leaves 48 masks, or 432 runs. The remaining settings act on Q and K before or after their projections, and at three points in the value path. Mask 12290 uses raw inputs to Q, K and V and a shared divisor for projected Q and K. We can test the V input and the shared divisor separately by changing one site at a time.",
      ],
    },
    {
      title: "Do Q and K need RMSNorm before their projections?",
      paragraphs: [
        "Suppose one token has an input divisor of 2. Its raw query and key are (4, 0) and (2, 0). Normalize the input first and the linear projections give (2, 0) and (1, 0). What happens when the shared projected Q/K norm divides that pair by its own RMS?",
        "The raw pair has a joint RMS of √5, and the smaller pair has joint RMS √5/2. With epsilon set to zero for this example, both routes give the same normalized query and key. At finite epsilon, the scale change multiplies the projected norm's effective epsilon by four. The shared projected norm already removes the common input scale apart from that epsilon effect.",
        "Compare CPU runs at depth 32 on seed 11. Mask 12290 reaches 100% at step 780. Turn on the tied Q/K input norm to get 13826 and the peak is 783 of 4,656. On depth 64 and seed 11, the same change raises the peak from 540 to 1,823. The saved runs show how that choice depends on the case.",
      ],
    },
    {
      title: "Does each value need RMSNorm at the input?",
      paragraphs: [
        "Take two input rows (2, 0) and (0, 1). For this example, let the V projection copy its input and give both tokens attention weight ½. Their raw weighted sum is (1, ½). What changes if we normalize each input first?",
        "With epsilon set to zero, the inputs become (√2, 0) and (0, √2), so the weighted sum becomes (√2/2, √2/2). Normalizing each token separately erases the factor of two between the input rows in this example. The sum changes direction, and a later RMSNorm can change its length but cannot restore that direction.",
        "The effect on training varies with the pair. At depth 64 on seed 23, mask 13827 with V input RMSNorm reaches 100% at step 790, and 12290 peaks at 779 correct answers. Both runs use CPU. The longer comparison pools all nine pairs to compare the two settings.",
      ],
    },
    {
      title: "Bit 64 · What does projected V RMSNorm remove?",
      paragraphs: [
        "Give the V projection two equal-length inputs, (1, 0) and (0, 1). Let it triple the first coordinate and leave the second alone. With equal attention weights, the projected values (3, 0) and (0, 1) produce the sum (1.5, 0.5). What does bit 64 do to this sum?",
        "Ignoring epsilon for the example, bit 64 divides each projected value by its own RMS. They become (√2, 0) and (0, √2), and the sum points equally along both coordinates. Equal input lengths would give the input norm the same divisor for both tokens. The projected norm sees the length difference created by V and removes it before the values mix.",
        "At depth 64 on seed 17, 12290 reaches 100% at step 790 and 12354 reaches it at step 920. Both use CPU and only 12354 normalizes projected V.",
      ],
    },
    {
      title: "Does the value sum need a norm before the output projection?",
      paragraphs: [
        "Suppose the weighted sum is (1, 1) and the output projection doubles its first coordinate. At depth 128 the multiplier is 1/16. Before reading on, try placing RMSNorm on either side of the output projection. What RMS reaches the residual addition?",
        "Set epsilon to zero for this calculation. The weighted sum has RMS 1, so a norm before projection leaves it at (1, 1). The projection turns it into (2, 1), with RMS √(5/2), so the scaled write reaches the addition with RMS about 0.099. With the norm after projection, the multiplier acts on a vector of RMS 1 and the addition receives RMS 1/16, or 0.0625. This is the scale that the depth multiplier sets in mask 12290.",
        "In the 1,000-update grid, putting RMSNorm after the output projection gives a mean peak of 50.96% for mask 12290. Moving it before the projection gives 31.11% for mask 12416. At depth 64 on seed 23, both runs use CPU and the norm before the projection gives 26.78% against 16.73% after it.",
        "Keeping both norms gives three perfect runs and a mean peak of 47.16%. Keeping the norm after the projection alone gives two perfect runs and a higher mean peak. Mask 12290 keeps the output norm and leaves the weighted sum raw.",
      ],
    },
    {
      title: "What changes with 10,000 updates?",
      paragraphs: [
        "In the first 1,000 updates of the longer comparison, mask 8218 has yet to solve every division on any seed. How much of that gap closes if we train it for longer?",
        "Start with 12290. One alternative adds V input RMSNorm and gives mask 13827. The other uses separate Q/K divisors and gives mask 8218. Each comparison shares the nine depth and seed pairs, initial weights, minibatch order and peak rate of 0.01. Both members of a pair use the same device. Depths 32 and 64 run on CPU, and depth 128 runs on the Blackwell GPU. We score every ten updates and stop a run at its first 100% evaluation or 10,000 updates.",
      ],
      table: {
        caption: "Two changes to mask 12290, each tested on nine matched pairs. Both cutoffs use the same learning curves.",
        headings: ["Mask", "Change to 12290", "Perfect by 1,000", "Perfect by 10,000", "Mean peak by 10,000"],
        rows: [
          ["12290", "Earlier comparison baseline", "3/9", "6/9", "86.80%"],
          ["13827", "V input RMSNorm", "2/9", "5/9", "75.25%"],
          ["8218", "Separate Q/K divisors", "0/9", "3/9", "52.32%"],
        ],
      },
      closingParagraphs: [
        "The extra updates yield three more perfect runs for each mask. With separate Q/K divisors, the three that reach 100% all get there later than their shared-divisor partners. In the other six pairs, the shared divisor reaches a higher peak.",
        "For the V input, try depth 128. On seed 11, normalizing V before its projection reaches 100%, and the raw input peaks at 64.52%. On seed 23, the raw input gets 4,655 of 4,656 answers and the normalized input peaks at 24.72%. Mean peak across these nine pairs favors the raw input. The expanded sweep tests both V input settings with each residual gain and score normalization order.",
      ],
      sources: [
        { label: "Paired 10,000-update protocols and per-depth results", href: protocol },
      ],
    },
    {
      title: "Why does initialization use the full input width?",
      paragraphs: [
        "Imagine a projection combines four input coordinates, each equal to 1. One output is the sum of four independent, centered weights. Give each weight variance ¼. What variance does their sum have?",
        "The variances add, so the output has variance 1. Giving every weight variance ½ would double the output variance to 2 in this example. This calculation uses a fixed input and averages over the weight draws.",
        "Now imagine four heads in a model of width 32. Each head has eight output channels, but each Q, K or V output still sums over 32 input channels. With all those inputs equal to 1, weight variance 1/32 gives output variance 1, and weight variance 1/8 gives output variance 4. Down sees the FFN width H, so its corresponding choice is 1/H. The embedding table is a lookup and uses the chosen row scale 1/d.",
      ],
    },
    {
      title: "Which layouts do these averages describe?",
      paragraphs: [
        "The original grid uses width 32, one head, three seeds and a 1,000-update budget at peak learning rate 0.01. For bit 2, its full-grid average includes every tested layout. The last row of its table holds the three residual norms off and the score norm before SSMax. The longer runs hold the rest of mask 12290 fixed for each comparison.",
        "All division runs apply Capri-Initialization to attention as well as the table and FFN. A matrix entry has variance 1 divided by its input width, the number of channels that feed one output. He initialization uses 2 divided by that width. The tied table uses 1/d based on its row width d. Up and the Q, K, V and output projections also use 1/d. Down uses 1/H for FFN width H. Here d and H are both 32, so all of these Gaussian entries have variance 1/32.",
        "The queue divided the grid between CPU and GPU, whose rounding differs. In the initial comparisons limited to CPU/CPU pairs, mean peak accuracy fell by 9.89 percentage points for the sum norm, 9.87 for the skip norm and 9.28 for the post-gain norm. The examples explain what the switches change in the forward pass. The sweep measures the effect on held-out answers, while the learning dynamics behind those effects remain open.",
      ],
      sources: [
        { label: "Lean: Capri-Initialization and the division coordinate variances", href: initializationLaw },
        { label: "Rust program for recomputing the paired comparisons", href: summary },
      ],
    },
  ],
};
