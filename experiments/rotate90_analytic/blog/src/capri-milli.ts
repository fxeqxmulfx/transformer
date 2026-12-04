import type { Article } from "./articles.ts";
import protocol from "../../../capri/README.md?url&no-inline";
import leanModel from "../../../../src/Transformer/CapriMilli.lean?url&no-inline";

export const capriMilli: Article = {
  id: "capri-milli-attention-ablations",
  title: "Capri-Milli v1",
  lead: "Follow a token through the v1 block, from its attention scores to the SiLU feed-forward update.",
  topic: "experiments",
  createdAt: "2026-12-02T14:23:00Z",
  updatedAt: "2026-12-04T19:11:12Z",
  minutes: 8,
  sections: [
    {
      title: "TL;DR",
      paragraphs: [
        "Capri-Milli v1 uses the attention layout from mask 12290, with joint projected Q/K RMSNorm, score RMSNorm before SSMax, and RMSNorm after the output projection. The feed-forward path is Up → SiLU → RMSNorm → Down → RMSNorm. Input lookup and output logits share RMS-normalized embedding rows.",
        "The diagram shows the v1 block. The retrieval and replay results further down come from the earlier ReLU prototype, which used separate projected Q/K RMSNorm.",
      ],
      sources: [
        { label: "Why the feed-forward branch switches to SiLU", href: "#/notes/capri-milli-relu-to-silu" },
        { label: "Part 2 and the attention normalization layout", href: "#/notes/capri-milli-attention-normalization-order" },
      ],
    },
    {
      title: "Where does a token go?",
      paragraphs: [
        "Switch between one and three middle passes and count how many blocks the token goes through. The blue arrows carry the previous pass's raw output to the addition before the next middle block.",
      ],
      capriMilliGraph: true,
      closingParagraphs: [
        "Follow the two branches after the block input. Q and K share an RMS divisor at each token and head. LeRoPE rotates the normalized vectors before the dot products. We normalize the resulting row over the visible keys, then apply the learned head gain and SSMax's length factor before softmax.",
        "The value branch supplies the vectors to mix. The output projection's RMSNorm gives the mixture a controlled magnitude before the depth gain γ scales the update. The feed-forward network then reads the sum of that update and the skip. It applies SiLU after Up and RMSNorm after SiLU and Down.",
        "Capri-Initialization gives the tied table, Up and all four attention matrices Gaussian entries with variance 1/d, where d is the residual width. Down uses 1/H, where H is the feed-forward width. SSMax head gains start at 1 and LeRoPE log-frequency offsets start at 0.",
      ],
      sources: [
        { label: "Capri-Norm and mask 675", href: "#/notes/normalization-order-and-residual-scaling-matter" },
        { label: "Capri-Initialization and the √2 factor", href: "#/notes/capri-norm-embedding-scale" },
        { label: "Nakanishi, Scalable-Softmax Is Superior for Attention", href: "https://arxiv.org/abs/2501.19399" },
        { label: "Karypis et al., LeRoPE: Learnable RoPE Frequencies Improve Language Modeling", href: "https://arxiv.org/abs/2607.10134" },
      ],
    },
    {
      title: "What did each component do in the prototype?",
      paragraphs: [
        "Before the division experiments we ran five controlled tests with ReLU, separate RMSNorm on projected Q and K, and no extra score or attention-output RMSNorm. The prototype used standard deviation 0.02 for the four attention matrices. The comparisons below isolate parts of that setup. Every count is for held-out pairs, and a pair counts only when the model answers both symbol orders correctly.",
      ],
      sources: [
        { label: "Rotary, replay and normalization in the Lean prototype", href: leanModel },
        { label: "Experiment protocol and reproduction commands", href: protocol },
      ],
    },
    {
      title: "Which key looks more like the query?",
      paragraphs: [
        "Imagine the query points straight right. The right key is (1, 0). Now place a distractor at (4, 8). Before reading on, which one gets the larger dot product?",
        "The distractor. With query (1, 0), its dot product is 4 and the target's is 1. Shorten both keys to unit length and the distractor's horizontal component drops to about 0.45. The target still points straight right. Q/K RMSNorm does the same comparison of directions, up to a common scale and the small epsilon in the denominator.",
        "Henry et al. use L2 normalization on queries and keys with a learned logit scale. In the prototype, every projected query and key is divided by its own root mean square, with a small epsilon inside the square root. The division happens before the rotary step.",
        "We loaded this geometry into one prototype layer and let the target and distractor's values carry opposite answers. The positions changed with the seed, while slow rotary bands kept the angle changes small. Q/K RMSNorm answered 64/64 pairs per seed. Raw Q/K answered 0/64 in each. These weights were prescribed to make the two score rules disagree.",
        "In the trained proportional-position task, Q/K normalization and raw Q/K both reached 120/120 with full YaRN. In the fixed-lag tasks, the normalized model won up to 420 versus 295 on seed 11 at lag six, while raw Q/K was even or better at the same endpoint on the other two seeds. The fixed-weight test explains how normalization can protect a direction match. Training can reach solutions that rely on it to different degrees.",
      ],
      sources: [
        { label: "Henry et al., Query-Key Normalization for Transformers", href: "https://aclanthology.org/2020.findings-emnlp.379/" },
        { label: "Zhang and Sennrich, Root Mean Square Layer Normalization", href: "https://arxiv.org/abs/1910.07467" },
      ],
    },
    {
      title: "How many copies of a weaker key can you ignore?",
      paragraphs: [
        "Suppose one key has a pre-softmax score gap of about 1.2 over each wrong key, before length scaling. At eight visible keys, multiply the gap by the natural log of 8. The correct key now contributes about 12 times as much exponentiated mass as one distractor. That beats six wrong keys. What happens if the gap stays fixed and you add 120 more?",
        "The wrong keys win on mass. In Ken M. Nakanishi's Scalable-Softmax (SSMax), the natural log of the number of visible keys increases the score gap as more keys come into view. The prototype also learns a scale per head. We matched the constant-gain control to SSMax's gap at eight keys, like calibrating two scales at a shared reference point. Both arms use full YaRN, including its extra logit gain at length 128.",
        "Both arms got 64/64 at length 8 in each seed. At length 128, SSMax got 64/64 and the matched constant-gain arm got 0/64 in all three. In the trained lag-one test, the long-context advantage also appeared without YaRN, though the winning arm fell short of a perfect score on seed 23.",
      ],
      table: {
        caption: "Trained fixed-lag models at length 64, using familiar distractor lags. Each cell counts correct pairs out of 420.",
        headings: ["Attention", "Seed 11", "Seed 17", "Seed 23"],
        rows: [
          ["SSMax", "420", "420", "417"],
          ["Constant-gain softmax", "24", "320", "26"],
        ],
      },
      sources: [
        { label: "Nakanishi, Scalable-Softmax Is Superior for Attention", href: "https://arxiv.org/abs/2501.19399" },
      ],
    },
    {
      title: "Can position 63 ask the same question as position 15?",
      paragraphs: [
        "Take the question “what is the token one step before me?” During training, “me” is position 15. During the test, it is position 63. The answer stays one step away. Some distractors come from familiar distances. Others are more than 20 positions back, beyond every distance the model saw in training.",
        "Take a rotary band that turns 0.2 radians per token. A four-token gap then produces a relative turn of 0.8 radians. Halve the frequency and the same gap gives 0.4 radians. Fixed RoPE chooses the frequencies in advance. LeRoPE, introduced by Petros Karypis and colleagues, learns a multiplier for each frequency.",
        "We trained both schemes on the same minibatches, alongside a third control that adds a learned vector to each input position. Position 63 receives no training gradient in that table. We evaluate all three schemes without YaRN.",
        "On the far-distractor lag-one split, LeRoPE beat both controls at every seed. The in-window test was much closer, and LeRoPE reached perfect validation earlier in some runs and later in others.",
      ],
      table: {
        caption: "The label stays at lag one, while the distractor is at one of eight unseen lags at length 64. Each cell is out of 240 pairs.",
        headings: ["Position scheme", "Seed 11", "Seed 17", "Seed 23"],
        rows: [
          ["LeRoPE", "218", "240", "239"],
          ["Fixed RoPE", "209", "228", "213"],
          ["Learned absolute positions", "5", "3", "13"],
        ],
      },
      closingParagraphs: [
        "We asked the same question at lag six. With a far distractor, LeRoPE got 229, 235 and 239 out of 240. Fixed RoPE got 229, 193 and 162. The absolute rows got 3, 9 and 6. The three models can solve much of the task while the query sits at position 15. Move it to position 63 and the way they encode distance starts to matter.",
      ],
      sources: [
        { label: "Karypis et al., LeRoPE: Learnable RoPE Frequencies Improve Language Modeling", href: "https://arxiv.org/abs/2607.10134" },
        { label: "Su et al., RoFormer: Enhanced Transformer with Rotary Position Embedding", href: "https://arxiv.org/abs/2104.09864" },
      ],
    },
    {
      title: "What if the distances themselves stretch?",
      paragraphs: [
        "At length 8 put the target six steps from the query and the distractor two steps away. At length 128 the same relative slots are 96 and 32 steps away. A rotary band that turned through the right angle over six steps during training now turns sixteen times as far.",
        "YaRN interpolates the slow bands by the extension factor, leaves the rapidly turning bands alone, and adds a score multiplier before softmax. We evaluated each checkpoint three ways on identical held-out prompts. Compare no adaptation, NTK-by-parts interpolation alone and the full recipe.",
      ],
      table: {
        caption: "The full prototype trained at length 8 and evaluated at length 128. Each cell is out of 120 pairs.",
        headings: ["Inference recipe", "Seed 11", "Seed 17", "Seed 23"],
        rows: [
          ["No adaptation", "0", "1", "104"],
          ["NTK-by-parts", "120", "120", "120"],
          ["Full YaRN", "120", "120", "120"],
        ],
      },
      closingParagraphs: [
        "The full recipe recovered the task at every seed. All three SSMax checkpoints were already perfect with interpolation alone. Without SSMax, on the same test, interpolation alone gave 85, 92 and 100, and YaRN's temperature brought all three to 120. That interaction is why we kept all three inference recipes in the experiment.",
      ],
      sources: [
        { label: "Peng et al., YaRN: Efficient Context Window Extension of Large Language Models", href: "https://arxiv.org/abs/2309.00071" },
        { label: "Karypis et al., LeRoPE, Appendix D.2 (Extrapolation Details)", href: "https://arxiv.org/abs/2607.10134v1" },
      ],
    },
    {
      title: "How many attention steps does a signal need?",
      paragraphs: [
        "Draw two lanes of tokens feeding into one query. Each attention layer can move a signal along one edge. The query is four edges from either input. Before reading on, decide what it can learn about those inputs after three applications.",
        "It sees the same information for both orders of the inputs. It cannot answer both members of a pair. Three stored layers with three passes through the middle give five applications. Each repeat starts from the saved first-layer state and adds the previous pass's raw output at the same token, scaled by γ. That message adds no edge between tokens. Each extra attention application can carry the signal one edge further.",
        "Every seed got 16/16 held-out pairs with replay and 0/16 with one middle pass on the same checkpoint. This isolates the extra applications. A five-layer stack could also reach across the graph. The next question is how much useful depth we can get when those extra applications share weights.",
      ],
      sources: [
        { label: "Thinking Machines Lab, Introducing Inkling 2 Mini (Looping design)", href: "https://thinkingmachines.ai/news/inkling-2-mini/#looping-design" },
      ],
    },
  ],
};
