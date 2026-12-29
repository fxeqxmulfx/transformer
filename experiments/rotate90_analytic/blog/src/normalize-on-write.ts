import type { Article } from "./articles.ts";
import residualSum from "../../../capri_milli_v5/README.md?url&no-inline";
import depthRead from "../../../capri_milli_mixed/src/recipe/depth.rs?url&no-inline";
import loopPlan from "../../../capri_milli_v7/src/model.rs?url&no-inline";
import tokenAttention from "../../../capri_milli_v7/src/kernels/attention.kernite?url&no-inline";
import gateKernel from "../../../capri_milli_v7/src/kernels/gate.kernite?url&no-inline";
import rowKernel from "../../../capri_milli_v7/src/kernels/rows.kernite?url&no-inline";
import results from "../../../capri_milli_v7/README.md?url&no-inline";

export const normalizeOnWrite: Article = {
  id: "normalize-on-write-scale-on-read",
  title: "Normalize on write, scale on read",
  lead: "A residual connection adds. Attention averages. Can we replace the first with the second and keep every layer’s input exactly the same on day one?",
  topic: "methods",
  createdAt: "2026-12-29T15:44:12Z",
  updatedAt: "2026-12-29T16:27:46Z",
  minutes: 9,
  sections: [
    {
      title: "TL;DR",
      paragraphs: [
        "Normalize what you write.",
        "Let the reader decide how to read.",
        "Preserve the information you get from the read.",
        "A write is a source that the model creates during a forward pass and that a reader can weight separately from the others. In token attention, each token writes a key–value pair. Capri-Milli v7 normalizes the key and leaves the value’s length intact.",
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
      sources: [{ label: "Capri-Milli v6 · how the reader computes the scale", href: depthRead }],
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
        "The value vector V takes a different path. The head averages the projected values using those shares, with no RMSNorm on V. The block joins the heads and applies Out. At that point we have a new residual write, and we know where its RMSNorm goes.",
      ],
      sources: [{ label: "Capri-Milli v7 · per-head QK-Norm, rotary positions and score scaling", href: tokenAttention }],
    },
    {
      title: "Why does a loop read twice the mean?",
      paragraphs: [
        "Capri-Milli v7 runs layer one once, repeats layers two and three, then runs layer four once. What should the two middle layers be able to see on their next pass?",
        "At each token, keep four rows from the pass that just finished. They are Out and Down from layer two, followed by Out and Down from layer three. All four have already been normalized. On the first pass there is no previous memory, so the model skips this read.",
        "Apply the same square-root rule to these four writes. Each gets weight 1/√4 = ½. The four weights sum to 2. Their equal log weights cancel inside softmax, but that outside factor survives. At a zero query the message is twice the ordinary mean. Later it is twice the learned weighted mean.",
        "There is a choice hidden here. Giving each row weight 1 would produce exactly the same probabilities and twice as large a message. Softmax alone cannot tell us whether to use 2 or 4. We chose 2 so four perpendicular writes of RMS one would again give a message of RMS one at initialization.",
        "The ordinary depth read still uses γ = 1/√8. Every new pass starts from the embedding and the two writes of layer one. Only the last pass contributes its four middle-layer writes to layer four. Running ten passes leaves the final reader with the same nine rows to choose from as running one pass, though their contents can change.",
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
    },
    {
      title: "Should the gate get to see that length?",
      paragraphs: [
        "Imagine the two pairs almost cancel. The memory message is small. A gate now decides how much of it to admit. Should the network making that decision know how small the message was?",
        "We trained two versions. Both let the gate admit the same message, twice the weighted mean. In B the controller receives separately normalized copies of the current input and the unscaled mean. In B3, the version we kept for v7, it receives the current input and the same doubled mean that the gate can admit.",
        "Each middle layer makes this decision separately for its query, key, value and feed-forward input. The gate works one coordinate at a time. The first term keeps part of the current input or amplifies it. The second can add or subtract part of the message.",
      ],
      pseudocode: `message = read(previousWrites, [½, ½, ½, ½], memoryQuery)
hidden = narrow(concatenate(current, message))
result = (1 − tanh(forget(hidden))) × current
       + tanh(admit(hidden)) × message`,
      closingParagraphs: [
        "Both gate projections start at zero. Since tanh(0) = 0, the result initially equals the current input, even when the memory read is large. There is no RMSNorm on the mixed result.",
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
