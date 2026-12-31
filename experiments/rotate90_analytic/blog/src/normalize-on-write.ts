import type { Article } from "./articles.ts";
import residualSum from "../../../capri_milli_v5/README.md?url&no-inline";
import depthRead from "../../../capri_milli_mixed/src/recipe/depth.rs?url&no-inline";
import loopPlan from "../../../capri_milli_v7/src/model.rs?url&no-inline";
import tokenAttention from "../../../capri_milli_v7/src/kernels/attention.kernite?url&no-inline";
import projectionKernel from "../../../capri_milli_v7/src/kernels/directions.kernite?url&no-inline";
import gateKernel from "../../../capri_milli_v7/src/kernels/gate.kernite?url&no-inline";
import rowKernel from "../../../capri_milli_v7/src/kernels/rows.kernite?url&no-inline";
import results from "../../../capri_milli_v7/README.md?url&no-inline";
import writes from "../../../../src/Transformer/CapriMilli/V7/Writers.lean?url&no-inline";
import layer from "../../../../src/Transformer/CapriMilli/V7/Layer.lean?url&no-inline";
import scalingProof from "../../../../src/Transformer/CapriMilli/V7/Scaling.lean?url&no-inline";
import geometryProof from "../../../../src/Transformer/CapriMilli/V7/Geometry.lean?url&no-inline";

export const normalizeOnWrite: Article = {
  id: "normalize-on-write-scale-on-read",
  title: "Normalize on write, scale on read (WIP)",
  lead: "Two tokens get equal attention. One still contributes three times as much. Where should we put the normalization, and what happens if we ask the same question about a matrix?",
  topic: "methods",
  createdAt: "2026-12-29T15:44:12Z",
  updatedAt: "2026-12-29T20:18:29Z",
  minutes: 14,
  sections: [
    {
      title: "TL;DR",
      paragraphs: [
        "Normalize what you write.",
        "Let the reader decide how to read.",
        "Preserve the information you get from the read.",
        "A write is a vector a reader can weight separately from the other sources in a sum. It can be a value produced by a token or a column stored in a projection. Normalize each source before mixing. Keep the length of the mixture available to the next reader.",
        "Capri-Milli v7 uses Norm-E. It keeps the B3 gate, normalizes token values per head and gives each projection column a unit direction. At five passes it made two errors in 122,880 predictions on N-Hop Lookup. On modular division, both B3 and Norm-E cleared 90% on two of three seeds by update 160,000. They struggled on different seeds.",
      ],
    },
    {
      title: "Where did the other third go?",
      paragraphs: [
        "Follow one token. It starts with the vector (1, 1). An attention block writes (1, −1), and the residual connection adds half of that. The next block should see (1, 1) + ½(1, −1) = (1.5, 0.5).",
        "Suppose we keep the two vectors separately so the next block can choose how much of each to use. For now we want the same two-to-one ratio. What probabilities should we give them?",
        "Two thirds and one third. Try the arithmetic. The first coordinate is ⅔ + ⅓ = 1. The second is ⅔ − ⅓ = ⅓. Both coordinates are only two thirds as large as we wanted.",
        "The old coefficients added up to 1 + ½ = 1.5. The probabilities have to add up to 1. Multiply the average by 1.5 and both coordinates come back at once. Keep that little factor in mind. We’ll meet it again when the model starts repeating layers.",
      ],
    },
    {
      title: "What counts as one write?",
      paragraphs: [
        "Where did those two vectors come from? Imagine the embedding table gave us (3, 3) and the attention block produced (12, −12). We divide each vector by its own root mean square, or RMS. Square the coordinates, average the squares and take the square root. The two divisors are 3 and 12. That gives us (1, 1) and (1, −1).¹",
        "It matters when we divide. Add first and the result is (3, 3) + ½(12, −12) = (9, −3). Dividing by any positive number leaves its second coordinate negative. Normalizing the two writes separately gave us a positive second coordinate. The choice has already changed which way the next layer will look.",
        "In Capri-Milli v5 each layer writes twice. The attention branch finishes with an output projection called Out. The feed-forward branch finishes with a projection called Down. Each result goes through RMSNorm before it joins the residual sum. A model with L layers gives each of these 2L writes the coefficient γ = 1/√(2L). Our example used two layers, so γ was ½.",
        "Why the square root? Imagine the 2L writes all have RMS one and are mutually perpendicular. Their squared RMS values add. After weighting, the sum of the writes has squared RMS 2L × γ² = 1. This calculation leaves out the embedding, which enters separately with coefficient one. We’ll see what happens when the writes point in similar directions.",
      ],
      footnotes: [
        "¹ For the arithmetic here we set the small stabilizer ε to zero. The implementation divides by √(mean of squares + ε), so a zero write stays zero and a very small write can have RMS well below one.",
      ],
      sources: [{ label: "Capri-Milli v5 · the two residual updates", href: residualSum }],
    },
    {
      title: "How can attention start as addition?",
      paragraphs: [
        "In v6 the reader can see the embedding and every earlier write at this token. Give each stored row a positive weight, 1 for the embedding and γ for a branch. The next attention block and the next feed-forward block get separate learned queries. Each query can favor different rows.",
        "Start by giving the first row a score of log 1 and the second a score of log ½. Softmax exponentiates the scores and divides by their sum. Exponentiating undoes the logarithm, so we get exactly the ⅔ and ⅓ from our example.",
        "To let the reader change its mind, add a dot product to each score. It measures how well the row lines up with the query. Divide by the square root of the number of coordinates, called the width. Here is the entire read.",
      ],
      pseudocode: `read(rows, weights, query):
    scores = log(weights) + (rows · query) / √width
    shares = softmax(scores)
    return sum(weights) × weightedMean(shares, rows)`,
      closingParagraphs: [
        "All depth queries start at zero. If the weights sum to M, each row with weight w gets the share w/M. Multiplying by M restores its coefficient w. Start v5 and v6 with the same embedding and branch parameters. The first read gives the same input in both, so the first branch writes the same vector. Repeat that argument after each write and it reaches the classifier. This is an identity in real arithmetic. Floating-point evaluation can round the two paths differently.",
        "Once the queries learn, a row can take a bigger share at the expense of another. The sum of the coefficients stays fixed. With four layers and eight completed writes the last reader distributes 1 + 8/√8 ≈ 3.83 across nine rows.",
      ],
      sources: [
        { label: "Capri-Milli v6 · how the reader computes the scale", href: depthRead },
        { label: "Lean · the depth and memory readers in v7", href: writes },
      ],
    },
    {
      title: "How does QK-Norm follow the same rule?",
      paragraphs: [
        "So far one token has been reading its own history across layers. Now let it look across tokens. Suppose two visible tokens get the same scores we used above, 0 and log ½. Their shares are ⅔ and ⅓. What happens if we double the scores?",
        "The second score becomes 2 log ½ = log ¼. Exponentiating gives 1 and ¼, so the shares become ⅘ and ⅕. Doubling the average after softmax would have kept the two-to-one ratio. Doubling the scores before softmax turned it into four to one.",
        "Follow a single key. A head projects a token into a key vector and immediately applies RMSNorm. That key can take part in many comparisons. Where do the queries come from? The depth reader above shares one learned query across tokens. Here the head produces a fresh query at each token and immediately applies RMSNorm to it, too. The key belongs to the write. The query belongs to the reader, who sets the scale of the comparison separately.",
        "For the read, the head rotates each normalized vector according to its token’s position, then compares the query with every visible key. In v7 each head has 32 coordinates. SSMax sets the scale for each query position n, counting from zero. Take the head’s learned gain, multiply by ln(n + e) and divide by √32. Here e is Euler’s number, so the logarithm starts at one.",
      ],
      pseudocode: `query = rotate(RMSNorm(projectedQuery), position)
key = rotate(RMSNorm(projectedKey), keyPosition)
scale = gain × ln(position + e) / √32
score = dot(scale × query, key)`,
      closingParagraphs: [
        "The code scales the query once because every comparison at this position uses the same multiplier. In real arithmetic, dot(scale × query, key) equals scale × dot(query, key). The same normalized key can therefore serve readers with different scales.",
      ],
      sources: [{ label: "Capri-Milli v7 · per-head QK-Norm, rotary positions and score scaling", href: tokenAttention }],
    },
    {
      title: "Can Out repair an uneven vote?",
      paragraphs: [
        "Give two tokens equal scores. Each gets half the attention. In a toy head with two coordinates, let their values be (3, 0) and (0, 1). Which way does the result point?",
        "The average is (1.5, 0.5). The first token contributes three times the length of the second. For a moment let Out be the identity. The RMSNorm after Out divides both coordinates by the same number. Their ratio stays three to one.",
        "Try moving the division inside the sum. Ignoring ε as before, the two RMS values are 3/√2 and 1/√2. The normalized writes are (√2, 0) and (0, √2). Now the average is (√2/2, √2/2). Its coordinates are equal. The first normalization changed the direction that Out gets to see.",
        "Which version do we want? In the original B3 model, each head normalizes its keys and keeps its projected values at their original lengths. That gives the token a second way to influence the result. In v7 (Norm-E) we extend the rule to the values and give each one its own RMSNorm. In both versions only the key of the key–value pair gets the position rotation.",
        "We join the head averages and send the result straight to Out. The output of Out becomes a new write in the depth history, so it gets its own RMSNorm. This normalization serves a different reader from the one choosing between tokens.",
      ],
      sources: [
        { label: "The value path · role 4 in the head kernel", href: tokenAttention },
        { label: "Lean · normalization and attention in a v7 layer", href: layer },
      ],
    },
    {
      title: "What if the two arrows live in a matrix?",
      paragraphs: [
        "Put (3, 0) and (0, 1) side by side as the columns of a matrix. Feed it (½, ½). The first input coordinate multiplies the first column, the second multiplies the second column, and we add. There’s our (1.5, 0.5) again.",
        "An input coordinate can be negative, and the coordinates needn’t add up to one. Still, each coordinate says how much of one stored vector to read. In Norm-E we divide each nonzero column by its Euclidean length. Our columns become (1, 0) and (0, 1). The same input now gives (½, ½). A zero column stays zero.",
        "How long should a column be if we squeeze 256 inputs into 64 outputs? Imagine the inputs have mean zero, variance one and no correlations with each other. Hold the directions fixed. In the squared length of the sum, the cross terms average to zero. Each input contributes its mean square, one, times its column’s squared length, also one.",
        "That gives an expected squared length of 256 spread over 64 coordinates, or four per coordinate on average. Multiplying the sum by ½ divides its squared length by four. With n inputs and m outputs the expected squared length starts at n. We want m, one per output on average. Multiply by √(m/n), the square root of the output width divided by the input width, and the squared length picks up the factor m/n. Real inputs can be correlated. This calculation sets a reference scale.",
      ],
      pseudocode: `project(input, columns):
    directions = unitLengthByColumn(columns)
    scale = √(outputWidth / inputWidth)
    return scale × sum(input[index] × directions[index] for each index)`,
      closingParagraphs: [
        "Norm-E applies this rule to six square projections in each of four layers, for query, key, value, Out, Up and Down. All 24 have scale one. Eight controllers each narrow 256 coordinates to 64, then expand 64 back to 256. Their scales are ½ and 2. Each expansion also has a learned gain. That makes 24 + 8 × 2 = 40 projections. B3 learns the lengths of the columns along with their directions.",
        "The tied embedding table supplies one vector per token. Those vectors are rows, so we keep the row RMSNorm. For the classifier, each token’s row is the direction we compare with the final depth read. The learned depth queries decide which writes to read. Their lengths can change the softmax shares.",
      ],
      sources: [
        { label: "Norm-E · column directions and controller gains", href: projectionKernel },
        { label: "Projection shapes and scales", href: loopPlan },
        { label: "Lean · projection energy and the scale of each read", href: scalingProof },
      ],
    },
    {
      title: "Why does a loop read twice the mean?",
      paragraphs: [
        "Capri-Milli v7 runs layer one once, repeats layers two and three, then runs layer four once. What should the two middle layers be able to see on their next pass?",
        "At each token, keep four rows from the pass that just finished. They are Out and Down from layer two, followed by Out and Down from layer three. All four have already been normalized. On the first pass there is no previous memory, so the model skips this read.",
        "Apply the same square-root rule to these four writes. Each gets weight 1/√4 = ½. The four weights sum to 2. Their equal log weights cancel inside softmax, but that outside factor survives. At a zero query the message is twice the ordinary mean. Later it is twice the learned weighted mean.",
        "There is a choice hidden here. Giving each row weight 1 would produce exactly the same probabilities and twice as large a message. Softmax alone cannot tell us whether to use 2 or 4. We chose 2 so four perpendicular writes of RMS one would again give a message of RMS one at initialization.",
        "Should five passes change γ? Count the writes we compute. The first layer gives us two, the five passes give us twenty, and the last layer gives us two. That makes 2 + 5 × 4 + 2 = 24.",
        "Now count the writes the final reader can choose between. Each pass starts from the embedding and the two writes of layer one. Only the last pass contributes its four middle-layer writes to layer four. Add the final two writes and we have 2 + 4 + 2 = 8, plus the embedding. That’s why γ stays at 1/√8. Earlier passes can change what those rows say through the gates. They leave the number of rows unchanged.",
      ],
      sources: [{ label: "Capri-Milli v7 · the two paths through the stored rows", href: loopPlan }],
    },
    {
      title: "Does multiplying by two fix the length?",
      paragraphs: [
        "Try four writes that come in pairs, u, u, v, v. Each has RMS one. Keep the query at zero. The mean is (u + v)/2, so the memory read is u + v. If the two arrows point the same way, the read has RMS two. If they point in opposite directions, it vanishes.",
        "Somewhere between those extremes the read has RMS one. Before moving the slider, try to guess the angle. We’ve drawn lengths in units of RMS. The small orange dot is the mean, halfway between the two arrow tips. The green point is twice as far from the origin.",
      ],
      readGeometry: true,
      closingParagraphs: [
        "Select 120°. The green point lands on the dotted arc of RMS one. The green line splits the parallelogram into two equilateral triangles. You can also get the answer by squaring the length of u + v. The two squared lengths contribute 1 each. The two cross terms contribute 2 cos θ, where θ is the angle between the arrows. At 120° the cosine is −½, leaving 1 + 1 − 1 = 1.",
        "This is the limit of what the architecture fixes. It sets the multiplier. The directions of the writes and the shares chosen by the query determine the length of the result.",
      ],
      sources: [{ label: "Lean · the length of a mixture and the effect of the stabilizer", href: geometryProof }],
    },
    {
      title: "Should the gate get to see that length?",
      paragraphs: [
        "Imagine the two pairs almost cancel. The memory message is small. A gate now decides how much of it to admit. Should the network making that decision know how small the message was?",
        "In the original controller study we trained two versions. Both let the gate admit the same message, twice the weighted mean. In B the controller receives separately normalized copies of the current input and the unscaled mean. In B3 it receives the current input and the same doubled mean that the gate can admit. Norm-E keeps this B3 choice.",
        "Each middle layer makes this decision separately for its query, key, value and feed-forward input. The gate works one coordinate at a time. The first term keeps part of the current input or amplifies it. The second can add or subtract part of the message.",
      ],
      pseudocode: `message = read(previousWrites, [½, ½, ½, ½], memoryQuery)
hidden = narrow(concatenate(current, message))
forget, admit = split(gain × expand(hidden))
result = (1 − tanh(forget)) × current + tanh(admit) × message`,
      closingParagraphs: [
        "The original B3 controller started with a zero expansion matrix. A zero column has no direction to learn from under the Norm-E convention. So v7 starts with random directions and sets the eight expansion gains to zero, one per controller.",
        "Since tanh(0) = 0, the result initially equals the current input. Once a gain moves away from zero, its directions can learn too. We keep the mixed result at the length the gate gave it.",
      ],
      sources: [{ label: "The gate and its two controller inputs", href: gateKernel }],
    },
    {
      title: "What did the two extra normalizations buy?",
      paragraphs: [
        "We asked the model to follow a chain of lookups, such as 12 → 7 → the letter C. Each test contained 4,096 questions at each length from one to ten hops. We trained B and B3 for 30,000 updates on each of twelve paired seeds, drawing one to five passes per update. Then we held the weights fixed and changed how many passes the model could take.",
      ],
      table: {
        caption: "Accuracy on the same 40,960 questions, averaged over seeds 100–111. Seven and ten passes extend beyond the training range.",
        headings: ["Passes", "B · normalized inputs", "B3 · direct inputs"],
        rows: [
          ["5", "96.12%", "95.77%"],
          ["7", "96.61%", "98.07%"],
          ["10", "94.89%", "98.14%"],
        ],
      },
      closingParagraphs: [
        "At five passes B led by 0.35 percentage points. The ranking reversed between the first six seeds and the next six. At seven and ten passes B3 had the higher mean. These are repeated training runs on one test set. Both versions use the factor of two, so this comparison cannot tell us whether two is the best multiplier.",
      ],
      sources: [{ label: "N-Hop Lookup · paired results, pass counts and reproduction commands", href: results }],
    },
    {
      title: "Does the best number of passes change with normalization?",
      paragraphs: [
        "We ran a second experiment. Keep the B3 controller inputs. First add RMSNorm to the value heads. Then add the 40 column-normalized projections and eight gate gains. That gives us Norm-E.",
        "Each model trained for 30,000 updates on seeds 100, 101 and 102. This time we checked that training and inference produced identical logits on sampled questions before each update and summed gradients in a fixed order. We call this training mode KL0. These changes can affect the training trajectory, so we ran B3 again under the same conditions.",
      ],
      table: {
        caption: "N-Hop Lookup accuracy across three KL0 runs per model. Each run answered the same 40,960 questions at each depth.",
        headings: ["Passes", "B3", "B3 + value RMSNorm", "v7 · Norm-E"],
        rows: [
          ["5", "81.8522%", "86.6781%", "99.9984%"],
          ["7", "91.7163%", "87.4772%", "99.6932%"],
          ["10", "99.7616%", "96.7179%", "98.1576%"],
        ],
      },
      closingParagraphs: [
        "Seven passes was our original comparison. Value normalization alone lost to B3 on two seeds out of three. Norm-E led on average, with 122,503 correct answers out of 122,880. We changed column scaling and gate initialization together, so we can’t assign that improvement to either one alone.",
        "Now look at five passes, the most the model ever saw in training. Seed 100 missed one nine-hop question and one ten-hop question. Seeds 101 and 102 got every answer right. A sixth pass raised the total error count from 2 to 15. A seventh raised it to 377.",
        "We checked all ten depths on the frozen Norm-E weights. Five won on each seed, so we chose five passes as the v7 default after seeing this test. At ten passes B3 had the higher mean. Older B3 checkpoints still load with seven passes, the setting chosen in the earlier controller study.",
      ],
      sources: [{ label: "Three paired KL0 runs and the full one-to-ten-pass sweep", href: results }],
    },
    {
      title: "Will the same rule travel to arithmetic?",
      paragraphs: [
        "Take 12 divided by 3, then add 5. The answer is 9. Now use 28 divided by 7 and add the same 5. Both questions ask us to combine the quotient 4 with the shift 5. What if we hide every way of asking for that combination during training?",
        "We work modulo 97. For each nonzero denominator, multiplying it by 4 gives exactly one numerator with quotient 4, wrapping around at 97. Hiding the pair (4, 5) would therefore remove 96 triples. We hide 500 such pairs per seed, giving 500 × 96 = 48,000 test triples.",
        "Each seed chooses a different split. Within a seed, both models see the same batches and draw the same number of passes at each update. Pause on the last two rows of this table. Which model would you have picked if you had seen only one of them?",
      ],
      table: {
        caption: "Correct answers out of 48,000 hidden triples per seed, after 160,000 updates and five passes at evaluation.",
        headings: ["Seed", "B3", "v7 (Norm-E)"],
        rows: [
          ["100", "48,000", "47,971"],
          ["101", "47,666", "561"],
          ["102", "22,108", "47,174"],
        ],
      },
      closingParagraphs: [
        "On seed 101, Norm-E got 561 out of 48,000, or 1.17%. A uniform guess gives 1/97 ≈ 1.03% in expectation. Even on the training examples it reached only 15.19%. On seed 102 it was B3 that struggled, with 46.06% on hidden triples and 77.51% on training examples.",
        "Would more passes have helped? Taking B3 from five to seven passes on seed 102 raised its count from 22,108 to 22,278. Norm-E stayed at 561 on seed 101. Running the same weights twice more did little for either model.",
        "Across the three splits B3 answered 117,774 of 144,000 correctly (81.79%) and Norm-E answered 95,706 (66.46%). Three runs give us little precision about how often either model will learn the task. The linked experiment lets you change which seeds count toward the mean.",
        "What if we give the slow B3 run more training? We continued seed 102 alone, keeping its optimizer state. Still using five passes, it got 28,759 answers right at update 200,000 and 33,351 at update 240,000. That’s a rise from 46.06% to 69.48%. We chose this run after seeing the table, so the extra training tells us about this one trajectory.",
      ],
      relatedArticle: "capri-milli-v7",
      sources: [{ label: "Modular division · hidden pairs, optimizer and pass counts", href: results }],
    },
    {
      title: "What changes in the last degree?",
      paragraphs: [
        "Go back to the arrows. Set the angle to 170°, then 179°. The green line shrinks by a factor of about ten. How much of that change reaches the controller?",
        "In B3 the controller sees the green line itself. Its RMS falls from 0.174 to 0.017. In B it sees a normalized copy of the orange mean. For a mean of RMS r, the copy has RMS r/√(r² + 0.00001). Plug in the two unrounded lengths, r = √(2 + 2 cos θ)/2. The controller sees 0.999 and 0.940.",
        "At exactly 180° both controllers see zero in the memory half of their input. Stop one degree short, though, and one controller sees a vector almost as long as a single write. The other sees how close the four writes came to cancelling.",
      ],
      sources: [{ label: "RMSNorm · the stabilizer used by the controller in B", href: rowKernel }],
    },
  ],
};
