import type { Article } from "./articles.ts";
import stream from "../../../../src/Transformer/CapriCenti/Stream.lean?url&no-inline";
import digitRecognition from "../../../../src/Transformer/CapriCenti/DigitRecognition.lean?url&no-inline";
import dataset from "../../../capri_centi_image_recognize/README.md?url&no-inline";
import loader from "../../../capri_centi_image_recognize/sd19.hpp?url&no-inline";
import trainer from "../../../capri_centi_image_recognize/main.cpp?url&no-inline";
import milliBlock from "../../../../src/Transformer/CapriMilli/V1.lean?url&no-inline";
import initLaw from "../../../../src/Transformer/CapriInitialization/V1.lean?url&no-inline";
import modelSource from "../../../capri_centi_image_recognize/model.cpp?url&no-inline";
import centiTraining from "../../../../src/Transformer/CapriCenti/Training.lean?url&no-inline";
import projection from "../../../capri_centi_image_recognize/projection.cpp?url&no-inline";
import gemm from "../../../capri_centi_image_recognize/gemm.cu?url&no-inline";
import prefixTiles from "../../../capri_centi_image_recognize/prefix_tiles.cpp?url&no-inline";
import modelPseudocode from "./capri-centi-explained-pseudocode.txt?raw";
import twoPassModel from "../../../capri_centi_image_recognize/two_pass_model.cpp?url&no-inline";
import twoPassAttention from "../../../capri_centi_image_recognize/two_pass_attention.cu?url&no-inline";

const readme = { label: "Capri-Centi README: drawing the digit it is asked for", href: dataset };

export const capriCentiExplained: Article = {
  id: "capri-centi-explained",
  title: "Capri-Centi: read a digit, then draw one",
  lead: "One set of weights is trained to answer two questions about handwritten digits. What digit is this? And, the other way round, draw me a 7. Both fit in one stream of tokens, but they need the picture and the name in opposite orders.",
  topic: "methods",
  createdAt: "2026-12-07T17:08:44Z",
  updatedAt: "2026-12-09T07:01:44Z",
  minutes: 35,
  sections: [
    {
      title: "TL;DR",
      paragraphs: [
        "Capri-Centi reads a 128 × 128 handwritten digit, and the same weights are trained to draw a digit that someone asks for by name. The two jobs need opposite stream orders: reading needs the picture before the name, drawing needs the name before the picture. With --both-orders, the examples of each batch alternate between the two orders, so one model is trained for both. Under the true distribution, naming the digit first saves at most ln 10 ≈ 2.30 nats on the picture. A twelve-hour run of 148,952 weights on a laptop GPU named 97.6% of the held-out validation digits and 93.1% of NIST's HSF 4, against 80.1% and 70.5% for a one-epoch run that only read; most of that gain seems to come from normalizing the digit and picture gradients separately, not from drawing. Naming the digit first saved 2.62 nats per picture. Yet of 100 drawings of an asked digit, the model itself named only 29 as asked: it uses the name, but most of its drawings are still broken strokes. A second design, which reads each of 256 overlapping 9 × 9 tiles twice, once alone and once after the tiles before it, named 98.8% and 95.5% after 3.9 hours of training, yet drew the asked digit just as rarely: 28 of 100. Along the way, step-through figures take the machinery apart: the validation split holds out whole writers, SSMax lets a key that stands out by more than 1/s keep its attention as the stream grows, RMSNorm fixes the size of every write, AdamW's steps ignore the overall scale of the gradient, and the weights stay FP32 because the cooldown's small updates would round away in BF16 or TF32.",
      ],
      sources: [readme],
    },
    {
      title: "One picture, two questions",
      paragraphs: [
        "Picture a handwritten 7 on a 128 × 128 grid: 16,384 pixels, each one a grey level. Two questions can be asked about it. What digit is this? And the other way round: draw me a 7.",
        "The model reads a row of tokens from left to right and predicts each token from the ones before it. Before reading on, try to answer: where in that row must the name sit for each question?",
        "For the first question, recognition, the name comes after the picture: the picture is the input and the name is the output. For the second, drawing, the name comes first: it is the input and the picture is the output. One row has to carry both, and the name sits at opposite ends.",
      ],
    },
    {
      title: "Recognition: the picture, then the name",
      paragraphs: [
        "This row of tokens is called a stream. In recognition order it is IMAGE, the picture, END_IMAGE, TEXT and then the digit. The digit is the last token. When the model names it, the whole picture is already in the stream before it.",
        "The picture takes 361 windows by default. We skip their geometry here. What matters for this article is that the picture comes in as a block of tokens, and the name is read only after the block closes.",
        "The digit is scored by a ten-way cross-entropy: the score of the true digit against the other nine. A model that guesses uniformly pays ln 10, about 2.30 nats.",
      ],
      sources: [{ label: "Digit logits and loss in Lean", href: digitRecognition }],
    },
    {
      title: "Drawing: the name, then the picture",
      paragraphs: [
        "Now reverse the question. The stream starts with TEXT, the digit, END_TEXT, and then comes IMAGE, the picture and END_IMAGE. When the model draws, the name is already there, and the picture is what it has to produce.",
        "You might object that a recognition-order model can already draw, and it can. Started from an empty stream with IMAGE, it samples every pixel in the order it reads them, closes the picture and then names the digit it drew. But nobody chose that digit: the stream holds no name until the picture is finished.",
        "That is the README's rule: to draw a chosen digit, the digit has to come first.",
        "Try the switch below. Start with recognition, step to the end, then switch to drawing and step again. Watch where the digit sits relative to the picture in each row.",
      ],
      centiFigure: "digit-order",
      closingParagraphs: [
        "In the recognition row, the picture is complete before the name is read. In the drawing row, the name is complete before the first pixel is written. Those are the two constraints a single model has to satisfy.",
      ],
      sources: [{ label: "Typed stream in Lean", href: stream }],
    },
    {
      title: "Why not two models?",
      paragraphs: [
        "The obvious fix is two models, one for each order. The README asks a different question: can one set of weights do both? The hope is that what the weights learn about the shape of a 7 while reading serves them while drawing, and the other way round. It stays a hope until a run checks it.",
        "With --both-orders, the orders alternate example by example. The even examples of a batch keep the recognition order and add three losses: the byte losses of the picture, the END_IMAGE loss and the ten-way digit loss. The END_IMAGE loss scores the choice, after the last window, of closing the picture rather than emitting one of the other four control tokens. The odd examples open with TEXT, the digit and END_TEXT. They add the same two picture losses, but no digit loss.",
        "Before reading on: why would an odd example have no digit loss?",
        "In that order the digit comes right after TEXT, before anything about the example is in the stream. The best any model could do there is to guess from how often each digit occurs. That loss stays the same whatever the model learns about pictures, so it would teach nothing about them. In this order the digit is a given, not a prediction.",
        "Every image counts once, at the same weight, whichever order it comes in. That is a choice about the objective, and it is where the two jobs could pull against each other: only half of each batch asks for the digit.",
      ],
    },
    {
      title: "What naming first can save",
      paragraphs: [
        "Naming the digit first changes the picture's loss too. A model that knows it is drawing a 7 should pay fewer nats for the pixels than one that must allow for every digit. The README calls the difference label_gain: the nats per image that naming the digit first saves on the bytes and the END_IMAGE loss. Evaluation reads every image in both orders to measure it.",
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
        "HSF 4 is a different matter. It is NIST's own test partition, 58,646 digits written by a different population. The runs report its accuracy, but it never supplies a gradient.",
      ],
      sources: [{ label: "The SD19 loader and its writer split", href: loader }, readme],
    },
    {
      title: "Packing a batch",
      paragraphs: [
        "One update trains on 256 digits at once. Getting them from the training list onto the GPU takes a few steps, and each step has a reason.",
        "Order comes first. The training list is shuffled with the seed before the first epoch, and with the seed plus the epoch number before each later one. An epoch walks the list in slices of 256, so its 275,446 digits take 1,076 updates, the last one with 246.",
        "Then geometry. Each digit is cut into 361 overlapping windows, and each window becomes a row of 64 slots: the bytes of its pixels, and Pad where the window is narrower than eight pixels.",
        "Most of a digit is blank paper, and a blank window is the same 64 bytes in every digit. Before reading on: the model reads each window at a different point of a different stream, and what it makes of the window depends on everything before it. Why may the batch still store one blank window for all of them?",
        "Because the batch holds only bytes. Positions and context are added on the GPU, later. So the batch keeps each distinct row once, plus an index from every window to its row, and the GPU expands the rows back before the model reads them. The saving is in memory and in the copy, not in compute.",
      ],
      centiFigure: "batch-pack",
      closingParagraphs: [
        "The last frames are about time. A CPU thread builds batch k + 1 while the GPU trains on batch k, so preparing data overlaps with training instead of adding to it. The batch is built in page-locked memory, which lets the copy to the GPU run asynchronously.",
      ],
      sources: [{ label: "Batch planning, host batches and the upload", href: trainer }, readme],
    },
    {
      title: "Where is a pixel?",
      paragraphs: [
        "Inside the model, attention compares a query with keys by dot products, and a dot product has no sense of place. Unless something marks where each token sits, a stroke two pixels away and one two hundred pixels away look alike. Capri-Centi marks it by rotation.",
        "Take one head, 16 numbers wide. Read its query as eight pairs, called bands, each a point in a plane. Before the dot product, every pair is turned by an angle: position times the band's speed. The key's pairs are turned by the key's position. Turning two vectors by the same angle leaves their dot product alone, so the score depends only on how far apart query and key are. This is rotary position embedding, RoPE.",
        "A pixel has two coordinates, so the bands split the work. Even bands turn with the row, odd bands with the column, and each row band shares its speed with the column band beside it. The four speeds are 10,000^(−k/4) radians per pixel for k = 0, 1, 2 and 3: 1, 0.1, 0.01 and 0.001.",
        "Before reading on: one pixel to the right turns the fastest column band by a whole radian. What can that band tell about a key 64 pixels away?",
      ],
      centiFigure: "lerope-dials",
      closingParagraphs: [
        "Very little. Its angle repeats every 2π ≈ 6.3 pixels, and 64 pixels turn it about ten times. The slowest band has moved only 0.064 radians. Fast bands resolve the neighbourhood, slow bands the distance.",
        "Which positions go in? A marker or text token at stream row i sits at (i, i). A window's summary sits at its grid row and column plus the length of the stream when IMAGE opened. Inside a window, the pixel at (y, x) sits at (N + y, N + x), where N counts the stream rows before the window.",
        "The paper that introduced LeRoPE, Learnable RoPE Frequencies, multiplies each band's speed by e^α and trains α from zero, so training starts as plain RoPE. Capri-Centi does the same with eight offsets, one per band, shared by every head and block. AdamW leaves them out of weight decay and clips their gradient to length 1 on its own. Splitting the bands between rows and columns is Capri-Centi's addition, not the paper's.",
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
        "A recognition stream is 364 rows long. Its last row, TEXT, sees all of them, and a pixel inside a window sees every stream row before its window plus the pixels before it in the window. Softmax spreads one unit of attention over whatever a query sees. Here is the trouble that causes.",
        "Suppose one key matters, say the window just above, and its score beats every other score by a fixed gap. With N keys visible, softmax gives it e^gap / (e^gap + N − 1). Read it out: the key's own share on top, and below it that share plus one for each of the other N − 1 keys. The top stays put while the bottom grows with N, so the one key that matters fades as the stream gets longer.",
        "Scalable-Softmax, SSMax for short, multiplies every score by s · ln N before the softmax. Now e^gap becomes N^(s · gap), and the key's weight is N^(s · gap) / (N^(s · gap) + N − 1). Top and bottom both grow as powers of N. The learned number s, one per head and block, starts at 1.",
        "Before reading on: with s = 1, which gap is the dividing line between a key that keeps its attention and one that fades?",
      ],
      centiFigure: "ssmax-fade",
      closingParagraphs: [
        "Gap 1. Then the top is N and the bottom is about 2N, so the weight settles near one half. Above 1, the top outgrows the bottom and the weight climbs toward 1: at gap 1.5 and 364 keys SSMax keeps 95% where softmax keeps 1.2%. Below 1 it fades, only more slowly than under softmax. Training moves s, and with it the line, which sits at a gap of about 1/s.",
        "Capri-Centi writes the multiplier as s · ln(n + e), where n is the query's zero-based row, so n + 1 keys are visible. On the first row it is s · ln e = s exactly, where ln(n + 1) would be zero. Further on it tracks ln of the key count: at row 363 the two differ by less than 0.005.",
        "One step comes before SSMax. The row of raw scores is divided by its own RMS, bit 8192 of mask 12290 in the next section. So the gap is measured in units of the row's own spread, not in the raw size of the dot products.",
      ],
      sources: [
        { label: "Nakanishi, Scalable-Softmax Is Superior for Attention", href: "https://arxiv.org/abs/2501.19399" },
        { label: "Attention with score RMSNorm and SSMax in Lean", href: milliBlock },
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
        "Three places stay raw on purpose. The projections read the residual row as it is, Up reads the sum after attention as it is, and the final row scores the digits raw. That last one matters: the digit rows are normalized, so the final row's length alone decides how sharp the ten-way softmax can get.",
        "Every normalized write is then multiplied by γ = 1/√(2E), where E counts block evaluations. Four blocks visited once give E = 4 and γ = 1/√8 ≈ 0.354, so each block adds two writes of a fixed size to a sum that entered at RMS 1.",
      ],
      sources: [
        { label: "Part 1: Capri-Norm, mask 675", href: "../../notes/normalization-order-and-residual-scaling-matter/" },
        { label: "Part 2: attention mask 12290", href: "../../notes/capri-milli-attention-normalization-order/" },
        { label: "The mask-12290 block in Lean", href: milliBlock },
      ],
    },
    {
      title: "Where does training start?",
      paragraphs: [
        "Before the first update, each of the model's 148,952 numbers needs a value. Zero is the natural guess, and it fails. If every unit of a layer starts with the same weights, every unit computes the same thing and receives the same gradient, so nothing ever tells them apart. The numbers have to start random. The real question is how large.",
        "Take one row of 64 numbers with RMS 1 and multiply it by a 64 × 64 matrix whose entries are drawn independently with mean 0 and variance σ². Each output is a sum of 64 products. Its variance is σ² times the sum of the row's squares, and that sum is 64. So the output keeps RMS 1, on average, exactly when σ² = 1/64.",
        "The number of inputs each output adds up is called the fan-in, and the rule is variance 1 over the fan-in. Capri-Centi draws its attention matrices and Up this way, with standard deviation 1/8. Its table gets the same law, though a lookup has no fan-in: the rows are simply drawn at the width they will be normalized at anyway.",
        "Before reading on: Down reads the 128 outputs of SiLU, not 64 numbers. Which variance should it get?",
      ],
      centiFigure: "init-draws",
      closingParagraphs: [
        "1/128, standard deviation about 0.088, the narrowest histogram in the figure. The gains and offsets are not drawn at all. Each SSMax gain starts at 1, so the multiplier begins as plain ln(n + e), and each LeRoPE offset at 0, so every band begins at its base speed. AdamW's two moments start at zero for all 148,952 numbers.",
        "You might reasonably ask why the scale matters at all after the last section. For most of these matrices the forward pass barely sees it. Scale W_V, W_O or Down by any positive factor and the normalized write comes out the same. The table is normalized at every lookup and at the readout. Scaling W_Q and W_K together cancels in their shared divisor. Only Up, whose output passes through SiLU before any norm, feels its own scale. All of this holds up to the ε inside RMSNorm.",
        "What the scale still sets is the pace of learning. AdamW moves an entry by at most about the learning rate per update, whatever the gradient's size. An entry that starts near 0.125 therefore changes by a larger fraction of itself than one near 1 would. For a matrix whose scale the function ignores, that fraction is what moves the function. So the initial size is a learning-rate setting in disguise, and weight decay keeps adjusting it.",
      ],
      sources: [
        { label: "The initialization law in Lean", href: initLaw },
        { label: "The draws in model.cpp, EditModel::EditModel", href: modelSource },
      ],
    },
    {
      title: "Two sweeps, two norms",
      paragraphs: [
        "Mechanically, with --modality-norm, each batch takes one forward pass and then two backward sweeps. One sweep starts from the digit loss, and the other from the picture losses. Each gradient is divided by its own L2 norm over all parameters before the two are added and passed to AdamW.",
        "Why normalize? Count the terms. A picture adds 16,384 byte losses and one END_IMAGE loss; the digit adds one. In prefix-w64-e1, a one-epoch run that read digits in recognition order only, the last update cost 208.7 nats per example: 208.0 on the picture's bytes and 0.68 on the digit. A loss three hundred times larger need not have a gradient three hundred times larger, but that is the worry: summed plainly, the picture could decide where the shared weights go. With the division, the gradient AdamW receives is the sum of two unit vectors, and the digit and the picture get an equal say in it.",
        "The digit gradient comes from the even examples. The image gradient comes from all of them. The training log reports both norms before scaling, as digit_grad_norm and image_grad_norm, so the size of the imbalance is read off rather than guessed.",
        "In the twelve-hour run reported below, the log answers the worry. The picture's gradient was the larger at 24 of the 25 log points: 98 times the digit's at update 100, 11 times at the median and 4 times at the last update. Not three hundred times, but enough for the picture to lead. A shorter run with the division and the recognition order alone was stopped at update 500 to free the GPU. Its logged digit loss there was 0.785 nats, against 1.77 for prefix-w64-e1 at the same update. Each figure comes from a single batch, so take the gap as a sign, not a measurement.",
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
        "Not larger at all. m̂ and √v̂ both grow a thousand times, and their ratio stays as long as √v̂ is far above ε. So the division in the previous section does not set the size of the steps. What it sets is the mix: how the digit and the picture share each update, and, since the two norms change from batch to batch, how much each batch counts against the others.",
        "The figure shows the second thing AdamW does. While the sign holds, the step stays close to the learning rate. Once the gradient turns to noise, positive and negative values cancel in m̂ but not in v̂, and the step shrinks to a small fraction of it.",
        "The W stands for weight decay, applied apart from the gradient. Before each step, the trainer multiplies every weight by 1 − rate × λ, with λ = 0.1, for the table, the projection matrices and the SSMax gains. A weight that no gradient touched would end prefix-w64-e1 at 74% of its starting size, as the second small plot shows. The eight LeRoPE offsets are exempt, and their gradient is first scaled to norm at most 1.",
        "The rate itself follows the schedule in the first small plot. It climbs over the first 10 updates, 1% of 1,076, holds at the peak of 0.003 until update 969, and falls along half a cosine to zero over the last 107. The very last update runs at rate zero, so it changes only the moments. The cooldown is not a formality: in the size search, HSF 4 accuracy rose by 1.4 to 3.8 points between the last evaluation before it and the end.",
      ],
      sources: [
        { label: "Kingma and Ba, Adam", href: "https://arxiv.org/abs/1412.6980" },
        { label: "Loshchilov and Hutter, Decoupled Weight Decay Regularization", href: "https://arxiv.org/abs/1711.05101" },
        { label: "Adam::step and AdamWProfile::rate in main.cpp", href: trainer },
        { label: "The Centi schedule and update in Lean", href: centiTraining },
      ],
    },
    {
      title: "How many digits does a number need?",
      paragraphs: [
        "Every number so far has been a 32-bit float, FP32. Capri-Centi's matrix products do not use all of it. By default the operands of every projection and readout product are rounded to BF16 on the forward pass and to TF32 on the backward pass. Why throw digits away, and why only there?",
        "A float stores a sign, an exponent and a mantissa, and means ±1.mantissa × 2^exponent: scientific notation in base two. The exponent sets the range. The mantissa sets the precision, and each mantissa bit halves the gap between neighboring numbers.",
        "FP32 spends 8 bits on the exponent and 23 on the mantissa. TF32, NVIDIA's TensorFloat-32, keeps the 8 and only the first 10 of the 23. BF16, Google Brain's bfloat16, keeps the 8 and 7, which makes it exactly the upper half of an FP32 word. The figure follows one number, 0.1, through all three, then one matrix product, then one update.",
        "Before reading on: if a BF16 product is good to about one part in five hundred, why not keep the weights themselves in BF16?",
      ],
      centiFigure: "precision-bits",
      closingParagraphs: [
        "Because the updates are small. A change smaller than half the gap to the next number rounds away. Near 0.1 that gap is 0.00049 in BF16 and 0.000061 in TF32. At update 1,070 of prefix-w64-e1, deep in the cooldown, the rate is 0.000023, so even a full-rate step vanishes in both, while FP32's gap there is 0.0000000075. And the cooldown is where the size search gained 1.4 to 3.8 points of HSF 4 accuracy. Mixed-precision training keeps an FP32 master copy of the weights for this reason, and Capri-Centi keeps its weights, AdamW's moments, every sum, softmax and normalization in FP32.",
        "Then why round at all? Tensor cores, the matrix units of NVIDIA GPUs since Ampere, take TF32 or BF16 operands and add their products in FP32. Strict FP32 operands go to the ordinary CUDA cores instead. In the earlier width-32 division pipeline on the RTX 5070 Ti, moving three phases of its fused kernels onto TF32 tensor cores cut 7, 5 and 2 ms from a step of 70 to 90 ms. The price is visible but small: two evaluation paths that agree to six digits in FP32 differ by about 2 × 10⁻⁴ relative with BF16 projections, only because their products have different shapes.",
        "Why BF16 forward and TF32 backward, rather than one of them both ways? The repository does not say, and the README reports no accuracy comparison of the four modes. The formats suggest a reading. A BF16 operand is half the bytes of an FP32 one, and a TF32 operand keeps three more mantissa bits for the gradients that end up in AdamW's moments. Take that as a reading of the design, not a finding. What neither shortcut gives up is range: all three formats share FP32's 8 exponent bits, so none of them overflows where FP32 would not.",
      ],
      sources: [
        { label: "Micikevicius et al., Mixed Precision Training", href: "https://arxiv.org/abs/1710.03740" },
        { label: "Kalamkar et al., A Study of BFLOAT16 for Deep Learning Training", href: "https://arxiv.org/abs/1905.12322" },
        { label: "The four precision modes in projection.cpp", href: projection },
        { label: "The three GEMM modes in gemm.cu", href: gemm },
        readme,
      ],
    },
    {
      title: "The whole model in one listing",
      paragraphs: [
        "Each piece has had a section of its own: the windows, the stream, the block, the norms, the starting values and the optimizer. Here they are in one listing, in the order the code runs them, so one piece can be checked against another.",
        "Before reading it, try one question: in recognition order, which rows can a pixel of the 200th window see?",
        "To read it: rows are vectors of 64 numbers, row numbers start at 0, and Linear is a learned matrix product whose operands are rounded as the previous section described. Each part names in its header the functions it follows, so any line can be checked against the code.",
      ],
      pseudocode: modelPseudocode,
      closingParagraphs: [
        "The 200th window enters after 200 stream rows: IMAGE and the summaries of the 199 windows before it. A pixel inside it sees those 200 rows and its own window's rows up to itself, and those begin with the border pixels that earlier windows already wrote. Of everything else the earlier windows held, only their summaries remain, one row of 64 numbers each.",
        "The listing leaves out how the trainer makes this fast. It computes each stream row once and keeps its keys and values, sends each distinct window of a batch to the GPU once, and recomputes windows during a reverse sweep instead of storing them. These change the speed and, with BF16 operands, the last digits of some sums, about 2 × 10⁻⁴ relative between two evaluation paths, but not the arithmetic written here.",
        "The listing is written by hand from the code; nothing checks it mechanically. The Lean files state the stream, the digit readout and the schedule formally, and the code is the referee for every line.",
      ],
      sources: [
        { label: "The stream and its window sweep in prefix_tiles.cpp", href: prefixTiles },
        { label: "Windows, block and LeRoPE in model.cpp", href: modelSource },
        { label: "The training loop and AdamW in main.cpp", href: trainer },
        { label: "The whole-writer split in sd19.hpp", href: loader },
        { label: "Typed stream in Lean", href: stream },
        { label: "Digit readout and loss in Lean", href: digitRecognition },
        { label: "The Centi schedule and update in Lean", href: centiTraining },
      ],
    },
    {
      title: "What the code reports",
      paragraphs: [
        "Three commands report on a two-order model: training, evaluation, and digit-sample with --given-digits. These are the fields that belong to the two orders.",
      ],
      table: {
        caption: "Logged values for the two orders",
        headings: ["Log field", "Written by", "What it measures"],
        rows: [
          ["given_byte_loss", "Training and evaluation", "Byte loss of the picture in the examples that open with the name."],
          ["given_end_image_ce", "Training and evaluation", "END_IMAGE loss in the same examples."],
          ["label_gain", "Evaluation", "Nats per image that naming the digit first saves on the bytes and END_IMAGE."],
          ["recognized_as_asked", "digit-sample --given-digits", "Drawings of an asked digit that the same model, reading them picture first, names as asked."],
        ],
      },
      sources: [readme],
    },
    {
      title: "What has been measured",
      paragraphs: [
        "The run prefix-w64-both trained the width-64 stream of prefix-w64-e1, 148,952 weights, with --both-orders and --modality-norm, on a budget of twelve hours on an RTX 3050 Laptop GPU. A twelve-update benchmark measured 15.4 images per second, which fit 2,429 updates of 256 images: 2.26 passes over the 275,446 training digits. Training took 11.2 hours, and reading both held-out sets in both orders took another 47 minutes.",
        "The baseline is prefix-w64-e1: the same stream, trained for one epoch in recognition order only, without the division. Before looking at the table, place a bet. Only half of each two-order batch asks for the digit. Should the two-order run name digits better or worse than a run that spent every example on reading?",
      ],
      table: {
        caption: "prefix-w64-both against the one-epoch recognition run; losses in nats per image",
        headings: ["Measure", "prefix-w64-both", "prefix-w64-e1"],
        rows: [
          ["Digits named correctly, validation", "97.57%", "80.08%"],
          ["Digits named correctly, HSF 4", "93.13%", "70.49%"],
          ["Digit loss, validation", "0.080", "0.614"],
          ["Digit loss, HSF 4", "0.232", "0.931"],
          ["Picture's bytes, picture first, validation", "192.3", "207.1"],
          ["Picture's bytes, name first, validation", "189.7", "—"],
          ["label_gain, validation", "2.62", "—"],
          ["label_gain, HSF 4", "1.76", "—"],
        ],
      },
      closingParagraphs: [
        "Better, by a wide margin, and that is less of a verdict than it looks. Two things changed at once: the run divided the two gradients, and it trained longer. Recognition saw 310,902 examples, 1.13 passes over the training digits rather than 1.0. The division alone had brought the digit loss to 0.785 by update 500, where prefix-w64-e1 stood at 1.77 and this run at 0.846. So the division seems to carry most of the gain, and the drawing half of each batch did not visibly hold recognition back. Whether it costs anything at an equal budget is still open. The 98.49% on HSF 4 elsewhere in the README belongs to an earlier isolated encoder, a different model, so it does not compare with either column.",
        "The picture improved too, from 207.1 to 192.3 nats on validation, or 0.0117 nats per pixel. That is about 277 bits for all 16,384 pixels: the model predicts most of them almost for free. The last training batch cost about as much as validation, 191 nats against 192, so after 2.26 passes there is no sign of memorizing.",
        "Naming the digit first saved 2.62 nats per picture on validation and 1.76 on HSF 4, about 1% of what a picture costs. Earlier we saw that if the two orders were one consistent model, label_gain would be the entropy of the digit minus the digit loss. Before reading on, try the arithmetic. The ten digits are close to equally frequent, with an entropy of 2.301 nats in the training pool and in HSF 4 alike.",
        "That predicts 2.301 − 0.080 = 2.22 nats on validation and 2.301 − 0.232 = 2.07 on HSF 4. The measured gains miss by 0.40 above and 0.31 below. The two orders are not one model: they disagree by about a third of a nat per picture, and not always in the same direction. On validation the gain even exceeds ln 10. That cannot happen in one consistent model with the digits at their true frequencies, and here it means that the picture-first order pays at least 0.32 nats per picture more than the mixture of its own name-first predictions, weighted by how often each digit occurs.",
        "Then the drawings. digit-sample --given-digits drew 100 pictures at seed 17, ten of each digit, and the same weights read each one picture first. They named 29 as asked, where chance would give 10. The digits 2, 4 and 7 came out best, five of ten each, and 0 and 5 worst, one of ten; the reader called 18 of the 100 an 8. Each drawing, read back in its own order, cost within 0.34 nats of what the sampler paid for it, so the sampler and the trainer agree on what was drawn. The pictures themselves look like the one-epoch ones: centered, with the size and stroke width of handwriting, but mostly broken strokes. A few in the columns for 1, 2 and 7 read as the numeral. A hundred drawings took 47 seconds.",
      ],
      sources: [readme],
    },
    {
      title: "What if every tile is read twice?",
      paragraphs: [
        "Every number so far belongs to one way of turning the picture into tokens: one sweep over 361 windows, in which the fork that reads a window also writes its summary, already knowing everything before it. So which results belong to the two orders, and which to that particular reading? A second design, written as pseudocode in separate notes, keeps the block, LeRoPE, SSMax, the schedule and AdamW, and reads the picture differently.",
        "It starts by padding the 128 × 128 digit to 129 × 129, repeating the last row and column. Why 129? Because 129 = 16 × 8 + 1: sixteen tiles of 9 × 9 pixels fit across when neighbours share their edge pixels. That makes 256 tiles of 81 pixels, each read in a snake.",
        "The first pass reads each tile alone, with no context at all, and keeps the normalized output of its last pixel as the tile's row. The second pass runs the stream over IMAGE, the 256 tile rows and the text. Beside it, each tile gets a fork that reads its 81 pixels again, this time after the stream rows before the tile. Every pixel of every fork is a target: 20,736 predictions per image, where the prefix stream scores its 16,384 fresh pixels and never the border pixels it has already written.",
        "So each tile is read twice. Its row in the stream depends only on its own pixels, and its pixels are predicted in context. In the prefix stream, one reading does both jobs.",
        "The design runs as centi-two-pass in the same experiment: C++ with CUDA kernels for its attention, its projection and its norms, each checked against the same arithmetic in FP64. With the settings of prefix-w64-both and 148,376 weights, it trained at 30.2 images per second on the same laptop GPU, against 15.4 for the prefix stream. The two programs differ in too many ways for that ratio to say anything about the designs; for one, centi-two-pass rounds matrix-product operands to TF32 where the prefix stream's forward pass uses BF16. Four hours fit 1,650 updates: 1.53 passes over the training digits, two thirds of the images prefix-w64-both saw.",
        "Before looking at the table, place two more bets. With a third of the time and two thirds of the images, will the two-pass model name digits better or worse? And will it draw the asked digit more often?",
      ],
      table: {
        caption: "Two readings of the picture, both trained in two orders with the division; losses in nats per image",
        headings: ["Measure", "prefix-w64-both", "two-pass-w64-both"],
        rows: [
          ["Training time", "11.2 h", "3.9 h"],
          ["Training images", "621,804", "422,390"],
          ["Digits named correctly, validation", "97.57%", "98.76%"],
          ["Digits named correctly, HSF 4", "93.13%", "95.55%"],
          ["Digit loss, validation", "0.080", "0.042"],
          ["Digit loss, HSF 4", "0.232", "0.145"],
          ["label_gain, validation", "2.62", "1.25"],
          ["label_gain, HSF 4", "1.76", "0.84"],
          ["Drawings named as asked", "29 of 100", "28 of 100"],
        ],
      },
      closingParagraphs: [
        "It names digits better. Errors fall by half on validation, from 2.43% to 1.24%, and by a third on HSF 4, from 6.87% to 4.45%. With 68,861 and 58,646 digits, the standard error of each accuracy is at most 0.11 points, so the gap is no accident of which digits were held out. It could still be partly the luck of the training seed: each design has one run. And the designs differ in the tiles, the targets, the tile order and the precision all at once, so the table compares them whole. It gives no single difference the credit.",
        "Now the consistency check from before. Try it: with a digit entropy of 2.301 nats, what label_gain would a consistent two-pass model show?",
        "It predicts 2.301 − 0.042 = 2.26 nats on validation and 2.301 − 0.145 = 2.16 on HSF 4. The measured gains are 1.25 and 0.84, a nat or more below both. The prefix stream missed by about a third of a nat, once in each direction. The two orders of the two-pass model disagree by 1.01 and 1.32 nats, two and a half to four times as much, and on both sets in the same direction. The gap says only that the orders disagree. It cannot say which of them is off.",
        "And the drawings: 28 of 100 named as asked, against 29. With a standard error of about 4.5 drawings on each count, that is a tie. Different digits come out, though: 1, 2 and 7 succeed in 7, 6 and 7 of their ten tries, while 0, 4 and 5 never do, and the reader calls 16 of the hundred a 1 and 16 a 2. The strokes are more often connected, with fewer stray specks than in the prefix stream's drawings, and two are almost empty, with 5 and 53 dark pixels, where the prefix stream drew none with fewer than 60. Most are still no numeral at all. Read back in their own order, they cost within 0.053 nats of what the sampler paid, against 0.34 in the prefix stream, whose BF16 forward pass rounds more. A hundred drawings took 32 seconds.",
      ],
      sources: [
        readme,
        { label: "The two-pass model in two_pass_model.cpp", href: twoPassModel },
        { label: "Its attention kernels in two_pass_attention.cu", href: twoPassAttention },
      ],
    },
    {
      title: "What is still open",
      paragraphs: [
        "Of the two questions, the run answers one. Does a model that has seen both orders draw a 7 that it then recognizes as a 7? Mostly not yet. It uses the name when it draws, by 2.6 nats a picture, but it draws the asked digit in only 29 of 100 tries. Does training on drawing examples cost recognition accuracy? That still needs a pair this run does not supply: a recognition-only run with the division and the same twelve-hour budget.",
        "The catch about the count still holds, and now it cuts the other way. The drawings are graded by the weights that drew them, so a high count would only show that the two orders agree with each other, not that a person would read the drawing as a 7. A low count is harder to explain away. The same reader names 97.6% of real validation digits, and it does not see the asked digit in most of the model's own drawings.",
        "Where would better drawings come from? The hope is size. At 148,952 weights and 2.26 passes, the model has learned the texture of handwriting and uses the name, but not the shape of each digit. The two-pass run points the same way: a different reading of the picture named digits better and drew them no better, so the reading does not look like what holds drawing back. A wider model would test that hope, at a price on this GPU: fewer updates fit into the same twelve hours.",
      ],
      sources: [readme],
    },
  ],
};
