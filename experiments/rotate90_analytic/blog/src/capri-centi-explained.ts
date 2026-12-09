import type { Article } from "./articles.ts";
import dataset from "../../../capri_centi_image_recognize/README.md?url&no-inline";
import loader from "../../../capri_centi_image_recognize/sd19.hpp?url&no-inline";
import twoPassModel from "../../../capri_centi_image_recognize/two_pass_model.cpp?url&no-inline";
import twoPassMain from "../../../capri_centi_image_recognize/two_pass_main.cpp?url&no-inline";
import twoPassAttention from "../../../capri_centi_image_recognize/two_pass_attention.cu?url&no-inline";
import twoPassRows from "../../../capri_centi_image_recognize/two_pass_rows.cu?url&no-inline";
import twoPassDraw from "../../../capri_centi_image_recognize/two_pass_draw.cpp?url&no-inline";
import leanTiles from "../../../../src/Transformer/CapriCenti/TwoPass/Tiles.lean?url&no-inline";
import leanLayout from "../../../../src/Transformer/CapriCenti/TwoPass/Layout.lean?url&no-inline";
import leanModel from "../../../../src/Transformer/CapriCenti/TwoPass/Model.lean?url&no-inline";
import leanTraining from "../../../../src/Transformer/CapriCenti/TwoPass/Training.lean?url&no-inline";
import milliBlock from "../../../../src/Transformer/CapriMilli/V1.lean?url&no-inline";
import initLaw from "../../../../src/Transformer/CapriInitialization/V1.lean?url&no-inline";
import centiSchedule from "../../../../src/Transformer/CapriCenti/Training.lean?url&no-inline";
import modelPseudocode from "./capri-centi-explained-pseudocode.txt?raw";

const readme = { label: "Capri-Centi README: the two-pass model and its run", href: dataset };

export const capriCentiExplained: Article = {
  id: "capri-centi-explained",
  title: "Capri-Centi: read a digit, then draw one (WIP)",
  lead: "One set of weights is trained to answer two questions about handwritten digits. What digit is this? And, the other way round, draw me a 7. Both fit in one stream of tokens, but they need the picture and the name in opposite orders, and the picture has to be cut up before either can happen.",
  topic: "methods",
  createdAt: "2026-12-07T17:08:44Z",
  updatedAt: "2026-12-09T07:35:55Z",
  minutes: 40,
  sections: [
    {
      title: "TL;DR",
      paragraphs: [
        "Capri-Centi reads a 128 × 128 handwritten digit and names it, and the same 148,376 weights are trained to draw a digit someone asks for. Reading needs the picture before the name and drawing needs the name before the picture, so the examples of each batch alternate between the two orders. The picture enters as 256 overlapping 9 × 9 tiles, and every tile is read twice: once alone, which turns it into one row of the stream, and once more pixel by pixel, after the stream rows before it, which is where its pixels are predicted. A 3.9-hour run on a laptop GPU named 98.8% of the held-out validation digits and 95.5% of NIST's HSF 4. Its drawings fare worse: the model itself named only 28 of 100 drawings as the digit they were asked to be. The two orders also disagree. Naming the digit first saved 1.25 nats per picture where one consistent model would save 2.26, and under the true distribution the saving can never exceed ln 10 ≈ 2.30. Step-through figures take the machinery apart: the tiles and their snake, the two passes, where every row sits, how drawing fills the canvas, SSMax, RMSNorm, the starting weights, AdamW and the number formats.",
      ],
      sources: [readme],
    },
    {
      title: "One picture, two questions",
      paragraphs: [
        "Picture a handwritten 7 on a 128 × 128 grid: 16,384 pixels, each one a grey level from 0, ink, to 255, paper. Two questions can be asked about it. What digit is this? And the other way round: draw me a 7.",
        "The model reads a row of tokens from left to right and predicts each token from the ones before it. Before reading on, try to answer: where in that row must the name sit for each question?",
        "For the first question, recognition, the name comes after the picture: the picture is the input and the name is the output. For the second, drawing, the name comes first: it is the input and the picture is the output. One row has to carry both, and the name sits at opposite ends.",
      ],
    },
    {
      title: "Two orders of one stream",
      paragraphs: [
        "This row of tokens is called a stream. In recognition order it is IMAGE, the picture, END_IMAGE, TEXT, the digit and END_TEXT. When the model names the digit, the whole picture is already in the stream before it. In drawing order it is TEXT, the digit, END_TEXT, then IMAGE, the picture and END_IMAGE: the name is there before the first pixel.",
        "The picture is not 16,384 tokens here. It is 256 rows, one per tile, and how a tile becomes one row is what the next sections are about. For now, step through both orders and watch where the digit sits relative to the picture.",
      ],
      centiFigure: "digit-order",
      closingParagraphs: [
        "You might object that a recognition-order model can already draw, and it can: started from IMAGE, it samples a picture, closes it and then names the digit it drew. But nobody chose that digit. To draw a chosen digit, the digit has to come first.",
        "The digit is scored by a ten-way cross-entropy: the score of the true digit against the other nine. A model that guesses uniformly pays ln 10, about 2.30 nats.",
      ],
      sources: [
        { label: "Both orders of the main stream in Lean", href: leanLayout },
        { label: "Layout in two_pass_model.cpp", href: twoPassModel },
      ],
    },
    {
      title: "Cutting the picture into tiles",
      paragraphs: [
        "Why not feed the 16,384 pixels to the stream one by one? Then the row that names the digit would attend over 16,384 earlier rows, and so would nearly every pixel near the end. So the picture is cut into small tiles, and each tile will become a single row. The question is how to cut it.",
        "The tiles are 9 × 9, and a new one starts every 8 pixels, so neighbouring tiles share an edge. Why share? When the model draws, a tile then begins with a row or column of pixels its neighbour has already drawn, and the hope is that strokes continue across the seam. It is a hope: no run here compares tiles that share edges with tiles that do not.",
        "Before stepping through, try the arithmetic for a real digit. Tiles of 9, every 8 pixels, across 128 pixels: how many fit, and what has to happen at the edge? The figure does it first on a toy 7 of 24 × 24 pixels, small enough to see every pixel.",
      ],
      centiFigure: "tile-cut",
      closingParagraphs: [
        "Sixteen tiles span 16 · 8 + 1 = 129 pixels, one more than the picture has. So the picture is padded by one, copying its last row and column, and 128 pads to 129 the same way the toy's 24 pads to 25. Training asks for every pixel of every tile, 20,736 predictions per picture, though the padded picture has only 16,641 places. The other 4,095 predictions repeat places on shared edges, inside a later tile.",
        "The Lean formalization proves the counting. Call a prediction fresh when it is the first to reach its place. Then every place of the padded picture is fresh at exactly one tile and pixel, the first tile in snake order that holds it, so n × n tiles make exactly (8n + 1)² fresh predictions. Drawing leans on this: it samples each place exactly once.",
      ],
      sources: [
        { label: "Tiles, snakes and fresh pixels in Lean", href: leanTiles },
        { label: "Geometry in two_pass_model.cpp", href: twoPassModel },
      ],
    },
    {
      title: "Two passes",
      paragraphs: [
        "Each tile must become one row of the stream, and its pixels must still be predicted one by one. Which row should stand for a tile? A natural answer is the output of its last pixel, read after everything before it in the stream. But then the row of tile 9 depends on the rows of tiles 0 to 8, which depend on theirs, and the stream can only be built one tile after another.",
        "Capri-Centi splits the work into two passes. Pass 1 reads each tile alone, with nothing else in view, and the output of its last pixel, divided by its RMS, becomes the tile's row. That row depends on the tile's 81 bytes and nothing else, so all 256 rows can be computed at once. Pass 2 runs the stream over those rows, and beside it, for every tile, a fork: the stream rows before the tile, then the tile's own pixels, each predicting the next.",
        "So every tile is read twice: alone, to make its row, and in context, to predict its pixels. Before stepping through, a question to keep in mind: the fork of tile 4 sees the rows of tiles 0 to 3. Why must it not see the row of tile 4?",
      ],
      centiFigure: "two-passes",
      closingParagraphs: [
        "Because that row was made from the very pixels the fork is asked to predict. A fork that could read it would have its answers handed to it, and the training loss would reward copying instead of drawing.",
        "Pass 1 has a pleasant side effect. A tile's row depends only on its bytes, and most of a digit is blank paper, which gives the same 81 bytes in every picture. A batch of 256 digits holds 65,536 tiles, but at the updates the training log records it held between 4,581 and 5,063 distinct ones, 4,859 on average. The trainer runs pass 1 once per distinct tile, about 7% of the work it would otherwise do.",
        "The forks save work in a different way. Attention is causal, so the stream rows before tile j come out the same whether a fork recomputes them or not. The trainer computes the stream once and lends each fork the keys and values of the rows it may see. The Lean model writes each fork out in full, as one causal list of rows, which is the same arithmetic.",
      ],
      sources: [
        { label: "Pass 1, the main stream and the forks in Lean", href: leanModel },
        { label: "encode, stream and accumulate_update in two_pass_model.cpp", href: twoPassModel },
        { label: "The fork attention kernels in two_pass_attention.cu", href: twoPassAttention },
      ],
    },
    {
      title: "Where does each row sit?",
      paragraphs: [
        "Attention compares a query with keys by dot products, and a dot product has no sense of place. Unless something marks where each row sits, a stroke two pixels away and one two hundred pixels away look alike. Capri-Centi gives every row a position, a pair of numbers, and the next section shows how attention reads it.",
        "For a pixel the natural position is its row and column in the picture. For a token it is its place in the stream. Both have to live in one plane. Before stepping through: where would you put the row that stands for a whole tile?",
      ],
      centiFigure: "row-places",
      closingParagraphs: [
        "A token in stream row t sits at (t, t). Pixel (y, x) sits at (N + 1 + y, N + 1 + x), where N counts the rows before IMAGE: 0 in recognition order and 3 in drawing order. A tile's row sits at its last pixel. The notes that specify the model write a pixel's two coordinates the other way round, column first; the code puts the row first, and this article follows the code.",
        "Pass 1 uses yet another placement: a tile read alone puts its pixels at in-tile coordinates, 0 to 8 on each axis. That moves all 81 pixels by the same amount, and the Lean model proves that every offset between them stays the one they have in the picture. Whether rotary attention really depends only on offsets is the subject of the next section.",
      ],
      sources: [
        { label: "Positions of tokens, pixels and tile rows in Lean", href: leanLayout },
        { label: "Layout in two_pass_model.cpp", href: twoPassModel },
      ],
    },
    {
      title: "How a head reads an offset",
      paragraphs: [
        "Take one head, 16 numbers wide. Read its query as eight pairs, called bands, each a point in a plane. Before the dot product, every pair is turned by an angle: position times the band's speed. The key's pairs are turned by the key's position. Turning two vectors by the same angle leaves their dot product alone, so the score depends only on how far apart query and key are. This is rotary position embedding, RoPE.",
        "A position has two coordinates, so the bands split the work. Even bands turn with the first coordinate, odd bands with the second, and each even band shares its speed with the odd band beside it. The four speeds are 10,000^(−k/4) radians per step for k = 0, 1, 2 and 3: 1, 0.1, 0.01 and 0.001.",
        "Before reading on: one pixel to the right turns the fastest column band by a whole radian. What can that band tell about a key 64 pixels away?",
      ],
      centiFigure: "lerope-dials",
      closingParagraphs: [
        "Very little. Its angle repeats every 2π ≈ 6.3 pixels, and 64 pixels turn it about ten times. The slowest band has moved only 0.064 radians. Fast bands resolve the neighbourhood, slow bands the distance.",
        "The paper that introduced LeRoPE, Learnable RoPE Frequencies, multiplies each band's speed by e^δ and trains δ from zero, so training starts as plain RoPE. Capri-Centi does the same with eight offsets, one per band, shared by every head and block. AdamW leaves them out of weight decay and clips their gradient to length 1 on its own. Splitting the bands between two coordinates is Capri-Centi's addition, not the paper's.",
      ],
      sources: [
        { label: "Karypis et al., LeRoPE: Learnable RoPE Frequencies Improve Language Modeling", href: "https://arxiv.org/abs/2607.10134" },
        { label: "Su et al., RoFormer: rotary position embedding", href: "https://arxiv.org/abs/2104.09864" },
        { label: "LeRoPE rotation of one head in Lean", href: milliBlock },
      ],
    },
    {
      title: "How sharp is attention?",
      paragraphs: [
        "The main stream is 261 rows long, and the fork of the last tile in drawing order sees the 259 stream rows before that tile plus up to 81 pixels: 340 keys. Softmax spreads one unit of attention over whatever a query sees. Here is the trouble that causes.",
        "Suppose one key matters, say the tile row just above, and its score beats every other score by a fixed gap. With N keys visible, softmax gives it e^gap / (e^gap + N − 1). Read it out: the key's own share on top, and below it that share plus one for each of the other N − 1 keys. The top stays put while the bottom grows with N, so the one key that matters fades as the stream gets longer.",
        "Scalable-Softmax, SSMax for short, multiplies every score by s · ln N before the softmax. Now e^gap becomes N^(s · gap), and the key's weight is N^(s · gap) / (N^(s · gap) + N − 1). Top and bottom both grow as powers of N. The learned number s, one per head and block, starts at 1.",
        "Before reading on: with s = 1, which gap is the dividing line between a key that keeps its attention and one that fades?",
      ],
      centiFigure: "ssmax-fade",
      closingParagraphs: [
        "Gap 1. Then the top is N and the bottom is about 2N, so the weight settles near one half. Above 1, the top outgrows the bottom and the weight climbs toward 1: at gap 1.5 and 340 keys SSMax keeps 95% where softmax keeps 1.3%. Below 1 it fades, only more slowly than under softmax. Training moves s, and with it the line, which sits at a gap of about 1/s.",
        "Capri-Centi writes the multiplier as s · ln(n + e), where n + 1 keys are visible. On the first row it is s · ln e = s exactly, where ln(n + 1) would be zero. Further on it tracks ln of the key count: with 340 keys the two differ by about 0.005.",
        "One step comes before SSMax. The row of raw scores is divided by its own RMS, bit 8192 of mask 12290 in the next section. So the gap is measured in units of the row's own spread, not in the raw size of the dot products.",
      ],
      sources: [
        { label: "Nakanishi, Scalable-Softmax Is Superior for Attention", href: "https://arxiv.org/abs/2501.19399" },
        { label: "Attention with score RMSNorm and SSMax in Lean", href: milliBlock },
        { label: "The attention kernels in two_pass_attention.cu", href: twoPassAttention },
      ],
    },
    {
      title: "Where the norms sit: masks 675 and 12290",
      paragraphs: [
        "Capri-Centi divides a row by its root mean square, RMS, at some sites and not at others. The sites were not chosen for this model. Two earlier searches on division modulo 97 settled them, and Field Notes names the results: mask 675, Capri-Norm, for the embedding table and the feed-forward branch, and mask 12290 for attention.",
        "A mask is a sum of switches, one bit per site: 675 = 512 + 128 + 32 + 2 + 1, and 12290 = 8192 + 4096 + 2. The two masks number their sites separately, so bit 2 of 675, the second embedding of the division task, has nothing to do with bit 2 of 12290, the attention write.",
        "RMSNorm itself is one line: divide the row by the square root of the mean of its squares plus ε, here 10⁻⁵. Whatever size the row came in, it leaves with RMS 1. Step through one block and watch where that happens, and where it deliberately does not.",
        "Before reading on: at the third site, query and key share one divisor instead of getting one each. What does sharing keep that two separate divisors would lose?",
      ],
      centiFigure: "norm-sites",
      closingParagraphs: [
        "The ratio of their lengths. With a divisor each, query and key would both leave at RMS 1, and only the angle between them would count. With one shared divisor, a key that is short next to its query stays short. Scaling the whole token row changes neither, since both lengths move together.",
        "Three places stay raw on purpose. The projections read the residual row as it is, Up reads the sum after attention as it is, and the final row scores the tokens raw. That last one matters: the table rows it is scored against are normalized, so the final row's length alone decides how sharp a softmax over bytes, digits or controls can get.",
        "Every normalized write is then multiplied by γ = 1/√(2E), where E counts block evaluations. Four blocks visited once give E = 4 and γ = 1/√8 ≈ 0.354, so each block adds two writes of a fixed size to a sum that entered at RMS 1.",
      ],
      sources: [
        { label: "Part 1: Capri-Norm, mask 675", href: "../../notes/normalization-order-and-residual-scaling-matter/" },
        { label: "Part 2: attention mask 12290", href: "../../notes/capri-milli-attention-normalization-order/" },
        { label: "The mask-12290 block in Lean", href: milliBlock },
        { label: "The projection and RMS kernels in two_pass_rows.cu", href: twoPassRows },
      ],
    },
    {
      title: "Drawing, one tile at a time",
      paragraphs: [
        "Training predicts every pixel of every tile, and so 4,095 predictions land on places another tile also holds. Drawing cannot draw a place twice: the picture has one pixel there. So what should the sampler do when a tile reaches a place an earlier tile already drew?",
        "Before stepping through, try to answer, and check one more thing as you go: which row samples the very first pixel of the picture?",
      ],
      centiFigure: "draw-steps",
      closingParagraphs: [
        "A place already drawn is copied from the canvas, and the fork reads the copy as context for the pixels after it. Only the first pixel of the picture comes from the main stream, from the IMAGE row; every later tile starts on a corner some earlier tile drew. Each finished tile goes through pass 1, exactly as in training, and its row joins the stream before the next tile begins.",
        "That makes drawing strictly sequential where training was not: the fork of tile 9 needs the row of tile 8, which needs tile 8's pixels. A hundred drawings take 32 seconds on the laptop GPU. A drawing can also be checked against training. Read back in its own order by the trainer's code, each of a hundred drawings cost within 0.053 nats of what the sampler paid for it, out of 21 to 450 nats per picture.",
      ],
      sources: [
        { label: "The sampler in two_pass_draw.cpp", href: twoPassDraw },
        { label: "Fresh pixels, which drawing samples once each, in Lean", href: leanTiles },
      ],
    },
    {
      title: "One objective for both orders",
      paragraphs: [
        "The obvious alternative is two models, one for each order. The README asks a different question: can one set of weights do both? The hope is that what the weights learn about the shape of a 7 while reading serves them while drawing, and the other way round. It stays a hope until a run checks it.",
        "With --both-orders, the even examples of a batch use the recognition order and the odd ones the drawing order. In both, every next token is a target. In recognition order that means the 20,736 pixel predictions, three control tokens and the digit. The drawing order has the same 20,736 pixels and three controls, and a digit too: the one right after TEXT.",
        "Before reading on: what can the drawing order's digit prediction teach the model?",
        "Only how often each digit occurs. Right after TEXT nothing about the example is in the stream yet, so the best possible loss there is the entropy of the digit frequencies, 2.301 nats in the training pool. At the end of training the model paid 2.31. The three control tokens are easier still, since the layout fixes them: together they cost less than a thousandth of a nat per picture.",
        "The digit's losses form one objective and everything else the other, each summed over the batch and divided by its size. Their gradients are normalized separately before AdamW sees them, two sections below.",
      ],
      sources: [
        { label: "The losses of both orders in Lean", href: leanModel },
        { label: "The objectives and the update in Lean", href: leanTraining },
      ],
    },
    {
      title: "What naming first can save",
      paragraphs: [
        "Naming the digit first changes the picture's loss too. A model that knows it is drawing a 7 should pay fewer nats for the pixels than one that must allow for every digit. The README calls the difference label_gain: the nats per picture that naming the digit first saves on the pixels and on END_IMAGE. Evaluation reads 4,096 pictures of each held-out set in both orders to measure it.",
        "How large can that saving be? Before reading on, try to bound it. A hint: the cost of a picture together with its digit does not depend on which of the two is written first.",
        "Under the true distribution, the pair costs the picture plus the digit given the picture, or the digit plus the picture given the digit, and the two sums are equal. Move the terms around, and the saving on the picture from knowing the digit equals the saving on the digit from seeing the picture. In symbols, label_gain = H(digit) − H(digit | picture). H is entropy, the average surprise in nats, and the vertical bar means given. This quantity has a name: the mutual information of picture and digit.",
        "The first term is at most ln 10 ≈ 2.30, reached when the ten digits are equally frequent. The second is what a perfect reader would still pay on the digit, and it cannot be negative. That's all the bound is saying: naming the digit first saves at most what the digit costs to guess blind.",
        "That identity belongs to the true distribution, not to a trained model. The model's two orders are separate predictors and nothing forces them to agree, so a measured label_gain can even fall below zero or rise above ln 10. If the two orders were one consistent model with the digits at their true frequencies, label_gain would equal the entropy of the digit minus the digit loss. The distance between those two numbers is a sign of how far the orders disagree.",
      ],
    },
    {
      title: "Whose handwriting is held out?",
      paragraphs: [
        "So far the digits have simply been there. Before any training they have to be split, and the obvious way of doing it hides a trap. NIST's training pool, the partitions HSF 0, 1, 2, 3, 6 and 7, holds 344,307 digits by 3,079 writers, between 11 and 213 digits each. Draw 20% of the images at random for validation, and nearly every writer lands on both sides. Validation would then partly measure how well the model knows people it has already seen.",
        "So the loader holds out whole writers. Before reading on: the writers have very different numbers of digits. How would you choose whole writers whose digits add up to exactly 20% of the pool?",
        "This is the subset-sum problem, and the loader solves it the textbook way. It puts the writers in a fixed random order and walks down the list, keeping track of every total it can reach with the writers seen so far. When the target becomes reachable, it stops and traces back the writers that reached it. Watch it on ten made-up writers.",
      ],
      centiFigure: "writer-split",
      closingParagraphs: [
        "The random order comes from a Mersenne Twister seeded with 17 inside the loader, so the split does not depend on the training seed. Changing that seed reshuffles the training digits and leaves both memberships alone. The target is the nearest whole number to 20% of the pool, 68,861 digits, and it is met exactly. Training keeps the other 275,446.",
        "HSF 4 is a different matter. It is NIST's own test partition, 58,646 digits written by a different population. The run reports its accuracy, but it never supplies a gradient.",
      ],
      sources: [{ label: "The SD19 loader and its writer split", href: loader }, readme],
    },
    {
      title: "Where does training start?",
      paragraphs: [
        "Before the first update, each of the model's 148,376 numbers needs a value. Zero is the natural guess, and it fails. If every unit of a layer starts with the same weights, every unit computes the same thing and receives the same gradient, so nothing ever tells them apart. The numbers have to start random. The real question is how large.",
        "Take one row of 64 numbers with RMS 1 and multiply it by a 64 × 64 matrix whose entries are drawn independently with mean 0 and variance σ². Each output is a sum of 64 products. Its variance is σ² times the sum of the row's squares, and that sum is 64. So the output keeps RMS 1, on average, exactly when σ² = 1/64.",
        "The number of inputs each output adds up is called the fan-in, and the rule is variance 1 over the fan-in. Capri-Centi draws its attention matrices and Up this way, with standard deviation 1/8. Its table of 270 rows, one per byte, digit and control token, gets the same law, though a lookup has no fan-in: the rows are simply drawn at the width they will be normalized at anyway.",
        "Before reading on: Down reads the 128 outputs of SiLU, not 64 numbers. Which variance should it get?",
      ],
      centiFigure: "init-draws",
      closingParagraphs: [
        "1/128, standard deviation about 0.088, the narrowest histogram in the figure. The gains and offsets are not drawn at all. Each SSMax gain starts at 1, so the multiplier begins as plain ln(n + e), and each LeRoPE offset at 0, so every band begins at its base speed. AdamW's two moments start at zero for all 148,376 numbers.",
        "You might reasonably ask why the scale matters at all after the last section. For most of these matrices the forward pass barely sees it. Scale W_V, W_O or Down by any positive factor and the normalized write comes out the same. The table is normalized at every lookup and at the readout. Scaling W_Q and W_K together cancels in their shared divisor. Only Up, whose output passes through SiLU before any norm, feels its own scale. All of this holds up to the ε inside RMSNorm.",
        "What the scale still sets is the pace of learning. AdamW moves an entry by at most about the learning rate per update, whatever the gradient's size. An entry that starts near 0.125 therefore changes by a larger fraction of itself than one near 1 would. For a matrix whose scale the function ignores, that fraction is what moves the function. So the initial size is a learning-rate setting in disguise, and weight decay keeps adjusting it.",
      ],
      sources: [
        { label: "The initialization law in Lean", href: initLaw },
        { label: "The draws in two_pass_model.cpp, Model::Model", href: twoPassModel },
      ],
    },
    {
      title: "Two sweeps, two norms",
      paragraphs: [
        "With --modality-norm, each batch takes one forward pass and then two backward sweeps. One sweep starts from the digit objective, the other from the picture's. Each gradient is divided by its own length, the L2 norm over all weights, before the two are added and passed to AdamW.",
        "Why normalize? Count the terms. A picture adds 20,736 pixel losses and three control losses; the digit adds one. A loss with twenty thousand terms need not have a gradient twenty thousand times larger, but that is the worry: summed plainly, the picture could decide where the shared weights go. With the division, the gradient AdamW receives is the sum of two unit vectors, and the digit and the picture get an equal say in it.",
        "Before reading on, guess: in this run, how much larger was the picture's gradient than the digit's?",
        "The training log records both lengths before the division, at 166 updates. The picture's was the larger every time, by a factor between 48 and 11,443, with a median of 389; at the last update it was 63. Summed plainly, the digit would have had almost no say in the direction of an update. This run does not measure what training without the division would have done, though.",
      ],
      sources: [
        { label: "accumulate_update in two_pass_model.cpp", href: twoPassModel },
        { label: "The modality-normalized gradient in Lean", href: leanTraining },
      ],
    },
    {
      title: "What AdamW does with a gradient",
      paragraphs: [
        "Plain gradient descent moves each weight by the learning rate times its gradient. A weight whose gradients run a thousand times larger then moves a thousand times further, and no single learning rate suits both. AdamW gives every weight its own sense of scale.",
        "It keeps two running averages per weight. The first, m, averages the gradients: each update keeps 0.9 of the old m and adds 0.1 of the new gradient. That 0.9 is β₁, and it remembers roughly the last 1/(1 − 0.9) = 10 updates. The second, v, averages the squared gradients with β₂ = 0.98, a memory of about 50 updates.",
        "Both start at zero, so early on both are too small. Dividing m by 1 − β₁^k and v by 1 − β₂^k, where k counts updates, corrects that. The corrected values are written m̂ and v̂. The step is then the learning rate times m̂ / (√v̂ + ε): the recent mean of the gradient over its recent typical size. ε = 10⁻⁸ only keeps the division safe.",
        "Before reading on: if every gradient were a thousand times larger, how much larger would each step be?",
      ],
      centiFigure: "adamw-steps",
      closingParagraphs: [
        "Not larger at all. m̂ and √v̂ both grow a thousand times, and their ratio stays as long as √v̂ is far above ε. So the division in the previous section does not set the size of the steps. What it sets is the mix: how the digit and the picture share each update, and, since the two lengths change from batch to batch, how much each batch counts against the others.",
        "The figure shows the second thing AdamW does. While the sign holds, the step stays close to the learning rate. Once the gradient turns to noise, positive and negative values cancel in m̂ but not in v̂, and the step shrinks to a small fraction of it.",
        "The W stands for weight decay, applied apart from the gradient. Before each step, the trainer multiplies every weight by 1 − rate × λ, with λ = 0.1, for the table, the projection matrices and the SSMax gains. A weight that no gradient touched would end the run at 63% of its starting size, as the second small plot shows. The eight LeRoPE offsets are exempt, and their gradient is first scaled to length at most 1.",
        "The rate itself follows the schedule in the first small plot. It climbs over the first 16 updates, 1% of 1,650, holds at the peak of 0.003 until update 1,485, and falls along half a cosine to zero over the last 165. The very last update runs at rate zero, so it changes only the moments.",
      ],
      sources: [
        { label: "Kingma and Ba, Adam", href: "https://arxiv.org/abs/1412.6980" },
        { label: "Loshchilov and Hutter, Decoupled Weight Decay Regularization", href: "https://arxiv.org/abs/1711.05101" },
        { label: "Adam::step and rate in two_pass_main.cpp", href: twoPassMain },
        { label: "The schedule in Lean", href: centiSchedule },
        { label: "The two-pass update in Lean", href: leanTraining },
      ],
    },
    {
      title: "How many digits does a number need?",
      paragraphs: [
        "Every number so far has been a 32-bit float, FP32. Capri-Centi's matrix products do not use all of it: the operands of every projection, feed-forward and readout product are rounded to TF32 in both passes, and the products are added in FP32. Why throw digits away, and why only there?",
        "A float stores a sign, an exponent and a mantissa, and means ±1.mantissa × 2^exponent: scientific notation in base two. The exponent sets the range. The mantissa sets the precision, and each mantissa bit halves the gap between neighboring numbers.",
        "FP32 spends 8 bits on the exponent and 23 on the mantissa. TF32, NVIDIA's TensorFloat-32, keeps the 8 and only the first 10 of the 23. BF16, Google Brain's bfloat16, keeps the 8 and 7, which makes it exactly the upper half of an FP32 word. Capri-Centi does not use BF16; it is in the figure because many mixed-precision runs do. The figure follows one number, 0.1, through all three, then one matrix product, then one update.",
        "Before reading on: if a TF32 product is good to about one part in 2,900, why not keep the weights themselves in TF32?",
      ],
      centiFigure: "precision-bits",
      closingParagraphs: [
        "Because the updates are small. A change smaller than half the gap to the next number rounds away. Near 0.1 that gap is 0.000061 in TF32 and 0.00049 in BF16. At update 1,640, deep in the cooldown, the rate is 0.000027, so even a full-rate step vanishes in both, while FP32's gap there is 0.0000000075. Mixed-precision training keeps an FP32 master copy of the weights for this reason, and Capri-Centi keeps its weights and AdamW's moments in FP32.",
        "Then why round at all? Tensor cores, the matrix units of NVIDIA GPUs since Ampere, take TF32 or BF16 operands and add their products in FP32. Strict FP32 operands go to the ordinary CUDA cores instead. Here the rounding stays inside LibTorch's matrix products. Attention, RMSNorm and the rotation run in the experiment's own CUDA kernels in FP32, and each kernel was checked against the same arithmetic in FP64, to within 5 × 10⁻⁶.",
        "Where does the time go, then? With these kernels an update took about 8.4 seconds of GPU time on the laptop: 40% in attention, a quarter in the projection and RMS kernels and a fifth in the TF32 matrix products. The rounding touches only the smallest of the three.",
      ],
      sources: [
        { label: "Micikevicius et al., Mixed Precision Training", href: "https://arxiv.org/abs/1710.03740" },
        { label: "Kalamkar et al., A Study of BFLOAT16 for Deep Learning Training", href: "https://arxiv.org/abs/1905.12322" },
        { label: "The TF32 setting in two_pass_main.cpp", href: twoPassMain },
        { label: "The FP32 row kernels in two_pass_rows.cu", href: twoPassRows },
        readme,
      ],
    },
    {
      title: "The whole model in one listing",
      paragraphs: [
        "Each piece has had a section of its own: the tiles, the two passes, the positions, the block, the norms, the starting values, the optimizer and the sampler. Here they are in one listing, in the order the code runs them, so one piece can be checked against another.",
        "Before reading it, try one question: in recognition order, which rows does pixel 30 of tile 100 see?",
        "To read it: rows are vectors of 64 numbers, row numbers start at 0, and · between a row and a matrix is a matrix product. The header names the code and the Lean each part follows.",
      ],
      pseudocode: modelPseudocode,
      closingParagraphs: [
        "Pixel 30 of tile 100 sees 101 stream rows, IMAGE and the rows of tiles 0 to 99, then pixels 0 to 30 of its own tile: 132 keys. Of everything the earlier tiles held, only their rows remain, one row of 64 numbers each.",
        "The listing leaves out how the trainer makes this fast: pass 1 once per distinct tile, the stream's keys and values lent to every fork, micro-batches of four pictures, and the fused kernels. These change the speed and the last digits of some sums, not the arithmetic written here.",
        "The listing is written by hand. The Lean files state the same model formally, and the proofs check what they state: every padded pixel is fresh exactly once, a picture costs 20,736 ln 256 + 3 ln 4 nats at zero weights and the digit ln 10, and every loss is differentiable in every weight through both passes. Nothing checks the Lean against the C++, so the code stays the referee for what was trained.",
      ],
      sources: [
        { label: "The two-pass model in two_pass_model.cpp", href: twoPassModel },
        { label: "The training loop and AdamW in two_pass_main.cpp", href: twoPassMain },
        { label: "The sampler in two_pass_draw.cpp", href: twoPassDraw },
        { label: "Tiles in Lean", href: leanTiles },
        { label: "Layout in Lean", href: leanLayout },
        { label: "The two passes and their losses in Lean", href: leanModel },
        { label: "The update in Lean", href: leanTraining },
      ],
    },
    {
      title: "What the code reports",
      paragraphs: [
        "Three commands report on the model: training, evaluation, and draw with --given-digits. These are the fields that the sections above lean on.",
      ],
      table: {
        caption: "Logged fields of centi-two-pass",
        headings: ["Log field", "Written by", "What it measures"],
        rows: [
          ["digit_grad_norm, image_grad_norm", "Training", "Length of each objective's gradient before the division."],
          ["distinct_tiles", "Training", "Distinct tiles of the batch, which pass 1 reads, out of 65,536."],
          ["prior_digit_ce", "Training and evaluation", "Digit loss in the drawing order, where only TEXT precedes the digit."],
          ["byte_loss, given_byte_loss", "Evaluation", "Nats per picture for the 20,736 pixel predictions, picture first and name first."],
          ["label_gain", "Evaluation", "Nats per picture that naming the digit first saves on the pixels and END_IMAGE."],
          ["recognized_as_asked", "draw --given-digits", "Drawings of an asked digit that the same model, reading them picture first, names as asked."],
        ],
      },
      sources: [{ label: "The log lines in two_pass_main.cpp", href: twoPassMain }, readme],
    },
    {
      title: "What has been measured",
      paragraphs: [
        "The run two-pass-w64-both trained this model, 148,376 weights, with --both-orders and --modality-norm on an RTX 3050 Laptop GPU. A budget of four hours at 30.2 pictures per second fit 1,650 updates of 256 pictures: 422,390 pictures, 1.53 passes over the 275,446 training digits. Training took 3.9 hours, and evaluating both held-out sets took another 4.7 minutes.",
        "There is one run and no baseline in this article, so the numbers below say how this model did, not how much any one design choice helped. Before looking, place a bet: of 100 drawings, ten of each asked digit, how many will the model itself read back as the digit it was asked to draw?",
      ],
      table: {
        caption: "two-pass-w64-both; losses in nats",
        headings: ["Measure", "Validation", "HSF 4"],
        rows: [
          ["Digits named correctly", "98.76%", "95.55%"],
          ["Digit loss", "0.042", "0.145"],
          ["Pixels per picture, picture first", "214.6", "211.0"],
          ["Pixels per picture, name first", "213.4", "210.2"],
          ["label_gain", "1.25", "0.84"],
          ["Drawings named as asked", "28 of 100", "—"],
        ],
      },
      closingParagraphs: [
        "It names digits well. With 68,861 and 58,646 digits, the standard error of each accuracy is at most 0.11 points. That does not cover the luck of the training seed, and there is only one seed. HSF 4, written by a different population, comes out 3.2 points lower.",
        "A picture costs about 214 nats, or 0.0104 per pixel prediction: about 310 bits for all 20,736 predictions. Most pixels are paper, and the model predicts them almost for free. The last training batch cost about as much per prediction as validation, 0.0107 against 0.0104 nats, so after 1.53 passes there is no sign of memorizing.",
        "Now the consistency check from earlier. Try it: the ten digits are close to equally frequent, with an entropy of 2.301 nats in the training pool and in HSF 4 alike. What label_gain would a consistent model show?",
        "It predicts 2.301 − 0.042 = 2.26 nats on validation and 2.301 − 0.145 = 2.16 on HSF 4. The measured gains are 1.25 and 0.84, a nat or more below both. The two orders disagree by 1.01 and 1.32 nats per picture, in the same direction on both sets. The gap says only that the orders disagree. It cannot say which of them is off.",
        "Then the drawings. draw --given-digits drew 100 pictures at seed 17, ten of each digit, and the same weights read each one picture first. They named 28 as asked, where chance would give 10. The digits 1, 2 and 7 come out best, in 7, 6 and 7 of their ten tries, while 0, 4 and 5 never do, and the reader calls 16 of the hundred a 1 and 16 a 2. Most drawings are one or two connected strokes of a pen's width, centered where a digit would be, but most are still no numeral at all, and two are almost empty, with 5 and 53 dark pixels.",
      ],
      sources: [readme],
    },
    {
      title: "What is still open",
      paragraphs: [
        "Of the two questions, the run answers one. Does a model trained on both orders draw a 7 that it then recognizes as a 7? Mostly not yet: 28 of 100. Does training on drawing cost recognition anything? That needs a pair this run does not supply: a recognition-only run of the same model on the same budget.",
        "The count has a catch, and it cuts one way. The drawings are graded by the weights that drew them, so a high count would only show that the two orders agree with each other, not that a person would read the drawing as a 7. A low count is harder to explain away. The same reader names 98.8% of real validation digits, and it does not see the asked digit in most of the model's own drawings.",
        "Where would better drawings come from? The hope is size and time: at 148,376 weights and 1.53 passes, the model has learned the texture of handwriting but, for most digits, not its shape. A wider model or a longer run would test that hope. Why the two orders disagree by a nat per picture is open too, and so is whether the shared tile edges earn their 4,095 extra predictions: a run whose tiles do not overlap would tell.",
      ],
      sources: [readme],
    },
  ],
};
