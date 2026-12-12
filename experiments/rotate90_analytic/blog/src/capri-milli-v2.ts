import type { Article } from "./articles.ts";
import { cudaSections } from "./capri-milli-v2-cuda.ts";
import source from "../../../capri_milli_v2/capri_milli_v2.py?raw";
import program from "../../../capri_milli_v2/capri_milli_v2.py?url&no-inline";
import readme from "../../../capri_milli_v2/README.md?url&no-inline";

/** The lines that begin the pieces of the program after the first, in the order of the file. */
const starts = [
  "EVERY, BATCH",
  "def rotate(",
  "class Logits(",
  "def attention(",
  "class Block(",
  "class CapriMilliV2(",
  "    def forward(",
  "    def step(",
  "def load(",
  "def wsd(",
  "class MasterAdamW(",
  "def compiled(",
  "def update(",
  "def norms(",
  "@torch.no_grad()",
  "# N-Hop Lookup",
  "@torch.no_grad()",
  "def main(",
];

/** The program cut before each of `starts`, so that the pieces show every line once, in order. */
function cut(text: string) {
  const lines = text.split("\n");
  const first = [0];
  for (const start of starts) {
    const from = first[first.length - 1];
    const at = lines.findIndex((line, i) => i > from && line.startsWith(start));
    if (at < 0) throw new Error(`capri_milli_v2.py has no line starting with ${JSON.stringify(start)} after line ${from + 1}`);
    first.push(at);
  }
  return first.map((from, i) => {
    const text = lines.slice(from, first[i + 1]).join("\n").trimEnd();
    return { label: `capri_milli_v2.py, lines ${from + 1}–${from + text.split("\n").length}`, text };
  });
}

const [
  header,
  settings,
  rotation,
  logits,
  attention,
  block,
  model,
  forward,
  step,
  data,
  schedule,
  masters,
  compiled,
  update,
  loop,
  sampling,
  lookup,
  lookupScore,
  main,
] = cut(source);

const code = { label: "capri_milli_v2.py, the whole program", href: program };
const notes = { label: "Capri-Milli v2 README: the runs and the checks", href: readme };

export const capriMilliV2: Article = {
  id: "capri-milli-v2",
  title: "Capri-Milli v2 (WIP)",
  lead: "Read the whole Capri-Milli v2 program, 450 lines of PyTorch that train it on Tiny Shakespeare, in under 20 seconds on a laptop GPU, or on chains of lookups, one piece at a time, and then the same program as one CUDA file of 1,070 lines that takes any width and depth.",
  topic: "methods",
  createdAt: "2026-12-12T15:14:31Z",
  updatedAt: "2026-12-12T21:10:00Z",
  minutes: 55,
  sections: [
    {
      title: "TL;DR",
      paragraphs: [
        "Work in progress (WIP).",
        "Capri-Milli v2 is one Python file of 450 lines, and this article shows every line of it, in the order of the file. On one RTX 3050 Laptop GPU it trains the model, 401,560 parameters, on the characters of Tiny Shakespeare. 10,000 updates take 17.5 to 17.6 seconds, with the compiled kernels already cached, and over five seeds end at a median of 1.505 nats per character on validation and 1.688 on test.",
        "Most of the speed comes from one choice: everything that NVIDIA Transformer Engine's guide allows in BF16 is BF16. That made training twice as fast as in FP32, and validation moved no more than identical reruns move it. Part of the gain came from one line: the lookup uses F.embedding, whose compiled backward sums in FP32 instead of sorting, 9% per update. Three smaller steps followed. The classifier multiplies BF16 operands but returns FP32 logits, 6%. From the fourth update on, each update is one replay of a CUDA graph, 1.5%. And attention is written out, so that its scores and their gradients are BF16 tensors, as in Transformer Engine's own unfused attention, 4.5%.",
        "The article then shows the same program again as one CUDA file of 1,070 lines, with cuBLAS for every matrix product and every other kernel written by hand, the backward pass included. In FP32 it agrees with a float64 model to the rounding of FP32 sums. In BF16 its scores over five seeds overlap the Python program's, and an update takes 1.31 ms instead of 1.41 ms: writing everything out by hand bought 7%. Its width, heads, feed-forward width, context and depth are options on the command line.",
        "Both programs can also train on N-Hop Lookup: tables of names printed in the context, and questions that follow a chain of n lookups through them. A model of three blocks learns to answer one lookup and, within 30,000 updates, never two.",
      ],
      sources: [code, notes],
    },
    {
      title: "What is Capri-Milli v2?",
      paragraphs: [
        "The Capri models describe where a transformer normalizes as the bits of two masks, one for the stack of blocks and one for attention. Capri-Milli v2 is the setting the docstring below names, stack mask 643 and attention mask 26. It differs from Capri-Milli v1 at three sites. Projected queries and keys each get their own RMSNorm instead of sharing one divisor. The scores are not normalized before SSMax. And there is no RMSNorm between SiLU and Down.",
        "The docstring's first paragraph is the whole model in six lines, and the rest of this article unpacks it. The paragraph after it is about precision; we will meet each of its FP32 exceptions at the line where it happens.",
      ],
      listing: header,
      relatedArticle: "capri-milli-attention-ablations",
    },
    {
      title: "How big is one update?",
      paragraphs: [
        "Start with the budget. An update reads BATCH = 32 windows of 64 characters and predicts the next character at every position: 2,048 predictions. Before reading on, estimate: how many times does a run of 10,000 updates go over the million characters of the training text?",
        "The model itself is small: width 128, four heads of 32 channels, a feed-forward layer 512 wide, and two blocks.",
      ],
      listing: settings,
      closingParagraphs: [
        "About 20 times: 10,000 updates make 20.5 million predictions, and the training text has a million characters. The windows start at random, so that is an average, not a schedule.",
        "Config also holds the model's three constants. The two epsilons belong to two kinds of RMSNorm: row_eps = 10⁻⁵ for rows of the width 128, the table's and the writes into the residual stream, and qk_eps = 2⁻²³ for the 32-channel heads of the queries and keys. rotary_base = 10000 sets LeRoPE's frequencies, which come next.",
        "Training holds what a run may change without changing the model: the number of updates, AdamW's peak rate and weight decay, and whether each report adds the sizes of the matrices. All four are options on the command line, which the end of the file reads.",
      ],
    },
    {
      title: "How does a position turn a vector?",
      paragraphs: [
        "Attention has to know how far apart two characters are. LeRoPE tells it by turning vectors. The 32 channels of a head form 16 pairs, channel j with channel j + 16, and each pair is a point in a plane that turns by an angle proportional to its position.",
        "Read rotate as the formula for turning a point (a, b) by an angle: a cos − b sin, then b cos + a sin. The first half of the channels plays a, the second half b, and the 16 angles come in through cos and sin.",
        "Pair b turns by θ_b = 10000^(−b/16) · exp(α_b) radians per position. With the learned offset α_b at its starting value 0, pair 0 turns by a full radian per position and pair 15 by only 1.8 · 10⁻⁴. Over a window of 64 characters, the first spins round about ten times and the last barely moves. The offset α_b lets training speed pair b up or slow it down, the same in every layer and head.",
      ],
      listing: rotation,
      closingParagraphs: [
        "Why does turning help? Turn a query at position m and a key at position n, and their dot product depends on m − n alone: turning both by the same extra angle changes nothing. Sampling will lean on that property.",
      ],
      sources: [{ label: "Karypis et al., LeRoPE: Learnable RoPE Frequencies Improve Language Modeling", href: "https://arxiv.org/abs/2607.10134" }],
    },
    {
      title: "Why are the logits FP32?",
      paragraphs: [
        "Here is a fact about the untrained model. The residual stream at a position starts as the RMS-normalized row of its own character, whose squared length is the width, 128, and the blocks add writes in other, random directions. So the logit of the character itself starts near 128. On one batch at seed 0 it averaged 129.3, and the other 64 logits averaged −0.08.",
        "Now store 129.3 in BF16. BF16 keeps 8 significant bits, so between 128 and 256 its numbers are 1 apart, and 129.3 becomes 129. Softmax compares logits by their differences, and a difference could be off by up to 1: a factor of e in the ratio of two probabilities.",
        "That is why Transformer Engine's guide keeps the loss and exponentiation in high precision throughout. The product itself can still take BF16 operands. Inside the tensor cores, a product of BF16 numbers is summed in FP32, and torch.mm with out_dtype = float32 returns those sums before they are rounded. PyTorch has no derivative for that call, so Logits supplies the backward by hand. It rounds the incoming gradient to BF16 and runs both products in BF16, as every other product of the model does.",
      ],
      listing: logits,
      closingParagraphs: [
        "Against an FP32 product, the BF16 operands cut an update from 1.536 to 1.438 ms. The branch a @ b is for operands that are already FP32 or wider. It keeps the code runnable in float64, where it agreed with an independently written reference to 1.1 · 10⁻¹⁴.",
      ],
      sources: [{ label: "Transformer Engine, Introduction to low-precision training", href: "https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/introduction/introduction.html" }],
    },
    {
      title: "Why are the scores BF16?",
      paragraphs: [
        "The logits stayed FP32 because the loss exponentiates them. Attention exponentiates too: softmax turns each row of scores into weights. Should the scores stay FP32 as well?",
        "Put numbers to it. A score is a query dotted with a key. Both are RMS-normalized over 32 channels, and the query also carries 1/√32 and the factor of SSMax, which the next section explains, so at the last row a score lies within ±32 · 0.74 · s ≈ ±24 s. Between 16 and 32, BF16 numbers are 0.125 apart, so rounding moves a score that large by up to 0.0625: a factor of about 1.06 in the ratio of two weights, against the factor of e the logits risked. Smaller scores round more finely still.",
        "Transformer Engine's guide draws the line in the same place. Softmax, it says, \"can work with low precision inputs and outputs, but may use high precision internally\". The subtraction of the row's maximum and the exponentials run in FP32, inside one kernel.",
        "PyTorch's scaled_dot_product_attention keeps more than the guide asks. Its flash kernels never store the scores at all: they keep them, and in the backward pass the gradient of the weights, in FP32 registers. Writing attention out, as attention below does, stores both as BF16 tensors between a product and the softmax. Transformer Engine's own unfused attention works the same way.",
      ],
      listing: attention,
      closingParagraphs: [
        "The mask hides the keys after each query by setting their scores to −∞, whose exponential is 0. With a cache, step passes causal = False, because a cache holds only positions that came before.",
        "Before reading on: which is faster here, one fused kernel that never writes the scores to memory, or separate kernels that do?",
        "The separate kernels, by 4.5%: 12.6 to 12.7 s against 13.2 to 13.3 s for updates 1,000 to 10,000, at five seeds each. A score matrix is only 64 × 64. In a profile, the flash kernels took 0.39 ms per update. The six products of the written-out attention take 0.16 ms, and with the softmax compiled into the kernels around them, the update's kernels take 4% less time in all. Against float64, the error of the logits rose from 6.3 · 10⁻³ to 6.7 · 10⁻³, and the median error of the gradients stayed at 1.8 · 10⁻².",
        "And in training? Validation came out lower at all five seeds, by 0.0002 to 0.006; the same change in the CUDA version of this program raised it at four seeds of five, so validation shows no direction. Test rose at four seeds of five in both programs, by up to 0.02. That is a hint to check, not a result: two runs of the same seed have differed by 0.035 on test.",
      ],
      sources: [notes],
    },
    {
      title: "What does a block do?",
      paragraphs: [
        "A block makes two writes into the residual stream, one from attention and one from the feed-forward layer. Both have the same shape: compute something, project it back to width 128, RMS-normalize it, scale it by γ, add it.",
        "Why normalize a write before adding it? Then every write has RMS 1 before γ, however large the weights grow. γ = 1/√(2L), with L blocks, sets how much each write counts. With two blocks there are four writes and γ = 1/2. If the four writes pointed in unrelated directions, a simplification, together they would have RMS 1, as the embedding does.",
        "Attention starts with one product, qkv, which makes the query, key and value of every head at once. The query and key of each head are RMS-normalized on their own, with ε = 2⁻²³, then turned by LeRoPE. Then comes SSMax.",
        "SSMax answers a problem of long rows. Query row n, counted from zero, chooses among n + 1 keys, and the more keys there are, the thinner softmax spreads unless the scores grow. So row n multiplies its scores by s · ln(n + e), where s is a learned gain of each head and e ≈ 2.718. Row 0 gets s, row 1 gets 1.31 s, and row 63, which chooses among 64 keys, gets 4.19 s.",
        "The code folds this factor and the usual 1/√32 into the query, which is why attention multiplies queries by keys with no scale of its own. The rotation and the scaling run in FP32, because cos, sin and the gain are FP32. Then .to(x.dtype) rounds the query back to BF16 for attention's products.",
        "The feed-forward write is Down(SiLU(Up x)), normalized and scaled the same way. Each matrix starts from N(0, 1/inputs): variance 1/128 for all of them but Down, and 1/512 for Down. That is Capri-Initialization v1, written out at each parameter.",
      ],
      listing: block,
      closingParagraphs: [
        "The branch with a cache is for writing one character at a time; we come back to it with step.",
      ],
      sources: [{ label: "Nakanishi, Scalable-Softmax Is Superior for Attention", href: "https://arxiv.org/abs/2501.19399" }],
    },
    {
      title: "How do the blocks become a model?",
      paragraphs: [
        "The model owns three things: the table with one row for each of the 65 characters, the 16 LeRoPE offsets, and the blocks.",
        "Count the parameters before reading on. Each block has qkv (3 · 128 · 128 entries), out (128 · 128), Up and Down (512 · 128 each) and 4 gains. The table has 65 · 128 entries.",
      ],
      listing: model,
      closingParagraphs: [
        "That is 196,612 for each block and 393,224 for two, plus 8,320 for the table and 16 offsets: 401,560 in all. Only the 16 offsets and the 8 gains are FP32; everything else is stored in BF16.",
        "The three buffers are constants, not parameters: the positions 0 to 63, the base frequency of each pair, and the SSMax factor ln(n + e)/√32 of each row.",
      ],
    },
    {
      title: "What happens in a forward pass?",
      paragraphs: [
        "One table serves both ends of the model. Each call RMS-normalizes its rows, F.embedding looks the characters up in it, and at the end Logits scores the final stream against the same rows. In between, the angles are built once, position × base frequency × exp(offset), and every visit gets the same cos and sin.",
        "The comment on the lookup line records a measurement. table[tokens] computes the same lookup, but in BF16 its backward ran a sort-based indexing kernel, 133 µs per update, and summed the gradient rows in BF16. Compiled F.embedding sums them in FP32, in one Triton kernel of 19 µs. The switch cut an update from 1.689 to 1.534 ms.",
        "It also made the table's gradient more accurate. In a test that summed 2,048 gradient rows into 4 rows of the table, table[tokens] erred by 2.8 · 10⁻², as much as a running BF16 sum. Compiled F.embedding erred by 1.6 · 10⁻³: a single BF16 rounding of the exact sum.",
      ],
      listing: forward,
    },
    {
      title: "How does it write one character at a time?",
      paragraphs: [
        "To write, the model predicts a character, appends it, and predicts again. Rerunning the whole window for each new character would repeat almost all the work. step computes only the new position and keeps the keys and values of the earlier ones in a cache.",
        "Before reading on: each cached key was turned by LeRoPE at its own position. Does the new query need anything special to match them?",
      ],
      listing: step,
      closingParagraphs: [
        "No. step turns the new query and key by the absolute position t, and since a score depends only on the difference of the positions, the old keys match as they are. The cache is a ring of 64 slots: position t writes slot t mod 64, and SSMax takes the query's row within its window, at most 63.",
        "For the first 64 characters this is the model itself: in float64, step agreed with forward to 5 · 10⁻¹⁵. Past 64, it is the model with a sliding window, not the model rerun on the last 64 characters, because a later block's key still carries what its position saw before the window. At this size the cache does not even save time: drawing 500 characters took 0.57–0.59 s with it and 0.57–0.58 s by rerunning the window, since both issue about the same number of small kernels per character.",
      ],
    },
    {
      title: "Where does the text come from?",
      paragraphs: [
        "How many different characters does Shakespeare need? In Tiny Shakespeare, the 1,115,393-character file of Karpathy's char-rnn, the answer is 65: newline and space, ten marks such as ! and ?, the digit 3, and 52 letters.",
        "load sorts the distinct bytes and replaces each byte of the text by its place among them, so the model sees numbers from 0 to 64 and nothing else. The whole text goes to the GPU once and stays there.",
        "The split is by position. The first 90% trains (1,003,853 characters), the next 5% validates (55,770), and the last 5% tests (55,770). In these runs the test score sits 0.16 to 0.22 nats above the validation score.",
      ],
      listing: data,
    },
    {
      title: "How fast should it learn?",
      paragraphs: [
        "The learning rate follows a schedule called WSD: warm up, stay, decay. Updates 1 to 100 climb linearly from 1% of the peak rate 3 · 10⁻³ to all of it. Updates 101 to 9,000 stay at the peak. The last 1,000 fall along half a cosine, to 0 at update 10,000.",
        "Is the last tenth worth its updates? Look at validation in the run of this program at seed 0: 1.5718 at update 7,000, 1.5653 at 9,000 and 1.4989 at 10,000.",
      ],
      listing: schedule,
      closingParagraphs: [
        "The 1,000 updates of the cooldown lowered validation by 0.066, the 2,000 before them by 0.007. The usual explanation is that at the peak rate the noise of each step keeps the weights bouncing around a valley, and a falling rate lets them settle into it. This run shows the effect, not the reason.",
      ],
    },
    {
      title: "Where do the FP32 weights live?",
      paragraphs: [
        "Take a weight of 0.1, stored in BF16. Between 0.0625 and 0.125, BF16 numbers are 2⁻¹¹ ≈ 0.00049 apart, so any change smaller than 2⁻¹² ≈ 0.00024 rounds back to 0.1.",
        "As a rough rule, AdamW moves a weight by about the learning rate or less. At the peak, 0.003, that is large enough. But from update 9,816 on, deep in the cooldown, the rate itself is below 0.00024. Weight decay is smaller still: 10⁻⁴ × 0.003 × 0.1 = 3 · 10⁻⁸ per update at the peak. A weight kept only in BF16 would ignore such steps.",
        "So MasterAdamW keeps an FP32 master of every BF16 parameter beside the AdamW moments. Each step moves the BF16 gradients into the masters as FP32, lets fused AdamW update the masters, and rounds them back into the parameters. The 16 offsets and the 8 gains are FP32 already; they are updated in place and without weight decay. Transformer Engine's guide calls this keeping the master weights in the optimizer.",
      ],
      listing: masters,
      closingParagraphs: [
        "Two details serve the CUDA graph further down. The learning rate is a tensor on the GPU, so a captured step reads its current value rather than a number frozen at capture, and capturable = True keeps AdamW's step counts on the GPU too. And LambdaLR asks for the rate of update s + 1, because it calls its function with 0 first.",
      ],
    },
    {
      title: "What is compiled?",
      paragraphs: [
        "Two functions go through torch.compile, which fuses the elementwise work around the matrix products into a few Triton kernels.",
        "loss draws nothing itself. It receives the starts of 32 windows, gathers 65 characters for each straight from the training text on the GPU, and returns the mean cross-entropy of the 64 predictions of every window. It is compiled for capture into the graph of the whole update.",
        "score reads a whole split in consecutive windows: 871 windows of 64 for validation, 55,744 predictions. It runs in a CUDA graph of its own, mode = \"reduce-overhead\".",
      ],
      listing: compiled,
      closingParagraphs: [
        "mark_static_address tells the compiler that the text never moves. Without it, every replay copied the 8 MB of training text into the graph's own memory. In a profile of the FP32 version, that copy took 90 µs per update, and 2 µs once the text was marked.",
      ],
    },
    {
      title: "Why capture a whole update?",
      paragraphs: [
        "update is one AdamW step: forward and backward through loss, a cap that shrinks the offsets' gradient to norm 1 when it is longer, the optimizer's step, and clearing the gradients.",
        "Each kernel launched from Python costs some CPU time. A CUDA graph records a sequence of kernels once and replays it with one call. Before this version, the forward and the backward already ran in compiled graphs, but each update still launched 22 kernels of its own: the window starts, the cap, 9 gradient conversions, 7 for AdamW and the copy back, a fill, and the loss total.",
        "graphed records all of it, the drawing of the batch included. draw runs inside the capture, so the torch.randint that picks the window starts draws fresh numbers on every replay, and total accumulates the loss on the GPU, so nothing comes back to the CPU between reports.",
        "Before reading on, guess the gain. Those 22 kernels took 127 µs of GPU time per update, against 1,417 µs inside the graphs.",
      ],
      listing: update,
      closingParagraphs: [
        "1.5%: 1.430 ms against 1.409 ms per update, alternated in one process. The update was already bound by the GPU, and the CPU had queued the 22 kernels ahead of it, so the graph removed only the gaps between them.",
        "Three checks guard the capture. The learning-rate tensor matched the schedule at every one of the 10,000 updates, to 2 · 10⁻¹⁰. At learning rate 0, five replays gave five different losses while the weights stayed fixed, so every replay draws new windows. And on fixed window starts, 23 updates through the graph equaled 23 eager updates bit for bit, in the loss and in every parameter.",
      ],
    },
    {
      title: "How do the pieces run together?",
      paragraphs: [
        "run runs the first three updates eagerly on a side stream. They compile the loss and allocate the optimizer's state, which must not happen during a capture. graphed then records update 4 without running it, and updates 4 to 10,000 are its 9,997 replays, with the schedule stepped after each one. Every 250 updates run prints the mean training loss and whatever report returns, the validation score for the text.",
        "norms is there for a question about the optimizer. Almost every matrix of the model is followed by a norm that erases its scale: the table's rows, Q and K per head, and the two writes. Such a matrix gets a gradient orthogonal to itself, so a plain gradient step can only make it longer, and Adam's steps tend to do the same; a step of the same size then turns a longer matrix by a smaller angle, and weight decay is what pulls back. With --norms, every report adds the RMS of the table and of each kind of matrix, as a multiple of its initial 1/√(fan-in), so a run shows whether that growth happens.",
      ],
      listing: loop,
    },
    {
      title: "How does it sample?",
      paragraphs: [
        "sample starts after a newline and draws 500 characters, each from the softmax of step's logits. The caches hold the keys and values of the last 64 positions of every block.",
        "train_text puts the text's pieces together: load, the model, the compiled loss and score, and run with a draw of 32 random window starts. At the end it scores the test split once and prints a sample.",
      ],
      listing: sampling,
    },
    {
      title: "Can it follow a chain of lookups?",
      paragraphs: [
        "Tiny Shakespeare rewards local statistics: most of what predicts a character sits in the few characters before it. A task that needs steps in series asks something else. N-Hop Lookup, from the stress tests this project collects, is one: follow a chain of lookups through tables printed in the context.",
        "Here is the idea on a small scale. The names are tokens 0 to 59. A window first prints ten tables, each a bar token and then five rows, key before value. Table 1 maps five names onto five others, say 17 → 42 among its rows; table 2 maps those five onto five more, say 42 → 5. Then come the questions: a token that means \"2 hops\", then the name 17. The answer is where two lookups lead, 17 → 42 → 5, and the model has to give 5 at the position of 17.",
        "Ten tables take 110 tokens. At a context of 256 the other 146 hold 73 questions, each of 1 to 10 hops. Only the names that start a question have a target; every other position gets −1, which cross_entropy skips. The answer to an n-hop question is always one of the five names of table n's values, so guessing among those five scores 20%. A model that has learned which names can answer, but not how to look them up, stops there.",
      ],
      listing: lookup,
      closingParagraphs: [
        "lookups draws a whole batch of windows with no loop over them. argsort of uniform numbers puts the 60 names of each window in a random order, and the first 55 become 11 pools of five. Name i of pool t maps to name i of pool t + 1: a random bijection, because the order inside each pool is random. A second argsort shuffles the rows of each table as printed, so a row's place says nothing about where its value leads, and the answer of n hops from name i of pool 0 is simply name i of pool n.",
        "Everything here is a tensor operation on the GPU, so the draw runs inside the CUDA graph, as the text's window starts do. Given a generator with a fixed seed, the same function draws the validation and test windows, the same for every run.",
      ],
    },
    {
      title: "How does it learn a chain?",
      paragraphs: [
        "lookup_score reads windows 128 at a time and counts, for each hop count, the questions whose largest logit is the answer. A question's hop count is the token just before its name.",
        "train_lookup is train_text for this task, with one addition. Asked evenly from 1 to 10 hops from the first update, models of three blocks learned the pools of five and never the lookup, not even the one-hop lookup, which the same model learned in 1,000 updates when asked nothing else (runs of the CUDA program further down). So the most hops asked rise from 1 to 10 over the first half of training, one more every 1,500 of 30,000 updates. done counts the updates on the GPU, where the captured draw reads it. --min-hops starts the questions at more than one hop; validation then asks from there, while the test always asks every count.",
        "Before reading on, guess what the ramp teaches a model of 3 blocks in 30,000 updates.",
      ],
      listing: lookupScore,
      closingParagraphs: [
        "It teaches one hop and stops there. Run with --lookup --context 256 --layers 3 --updates 30000, this program answered all 59,765 one-hop test questions and 19.8% to 20.1% of every longer count, the 20% of guessing within the answer's pool. One hop came early: by update 1,000, while only one-hop questions were asked, it got 9.8% of the validation questions right, about the whole tenth that asks one hop. Every longer count ended at the pool's 20%.",
        "The second link is a lookup keyed by the answer of the first, and in 30,000 updates the model never learned to chain the two. The CUDA program, with its own draws, ended the same way in two runs. Here, learning a lookup was not the hard part; feeding one lookup's answer into the next was.",
      ],
    },
    {
      title: "Where do the options come in?",
      paragraphs: [
        "main reads the command line: the shape, the four settings of Training, the seed, the text, and --lookup with --hops, --min-hops and --ramp. It seeds PyTorch's generators and hands over to train_text or train_lookup. Without options it trains the default model on Tiny Shakespeare.",
      ],
      listing: main,
    },
    {
      title: "What did it reach?",
      paragraphs: [
        "Here is the end of the output of this program at seed 0, the run unfused-10k-wsd-seed0: its test score, then the start of its sample.",
      ],
      listing: {
        label: "unfused-10k-wsd-seed0, the end of its output",
        text: [
          "test 1.6801",
          "",
          "Made me sleep you have heavy me to your lark his lar.",
          "",
          "MERCUTIO:",
          "And good pity country, farewell",
          "Whom means your seized with you.",
          "",
          "DORCes, quench hyself attent much she some their long",
          "The comes that distempore of encampral.",
        ].join("\n"),
      },
      closingParagraphs: [
        "It is not Shakespeare, but it has the shape of Shakespeare: names in capitals before a colon, lines of verse, words that are mostly words.",
        "How much did the precision cost? The table compares the versions of the file that led here, each on the same default model and seed.",
      ],
      table: {
        caption: "The default model (2 blocks) after 10,000 updates at seed 0, in nats per character. Time runs from update 1,000 to 10,000 and leaves out compilation.",
        headings: ["Run", "Precision", "Validation", "Test", "Seconds"],
        rows: [
          ["fp32-10k-wsd", "FP32", "1.5109", "1.6939", "27.1"],
          ["mixed-10k-wsd", "BF16 forward products, TF32 backward", "1.5012", "1.6985", "25.4"],
          ["mixed-10k-wsd-2", "the same, rerun", "1.5085", "1.6809", "25.5"],
          ["bf16-10k-wsd", "BF16, FP32 classifier product", "1.5088", "1.6806", "14.2"],
          ["bf16-10k-wsd-2", "the same, rerun", "1.5070", "1.6893", "14.1"],
          ["bf16-cls-10k-wsd", "BF16, FP32 logits", "1.5122", "1.6706", "13.3"],
          ["bf16-cls-10k-wsd-2", "the same, rerun", "1.5112", "1.6667", "13.3"],
          ["graph-10k-wsd", "BF16, FP32 logits, one graph per update", "1.5094", "1.6778", "13.1"],
          ["unfused-10k-wsd-seed0", "the same, with BF16 scores", "1.4989", "1.6801", "12.6"],
        ],
      },
    },
    ...cudaSections,
    {
      title: "What is left?",
      paragraphs: [
        "BF16 trained twice as fast as FP32, and validation moved by no more than identical reruns move it, up to 0.007 here. Test scores spread more, up to 0.035 between identical runs, so no cost of precision can be read from them at this size.",
        "And the speed? The GPU is busy for the whole update. In a profile at 2 blocks, taken before the last three changes, its kernels took 1.52 ms: 0.58 ms of matrix products, 0.48 ms of elementwise kernels, 0.34 ms of attention and 0.10 ms of AdamW. No single part dominates, and in FP32 larger batches used the GPU only a little better. Writing every kernel by hand, as the CUDA program does, bought only 7%. So the next question is not how to compute the same model faster, but what it can learn. N-Hop Lookup asks it to follow a chain of lookups, and so far it learns one link and not two.",
      ],
      sources: [notes],
    },
  ],
};
