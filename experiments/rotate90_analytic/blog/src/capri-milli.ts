import type { Article } from "./articles.ts";
import protocol from "../../../capri/README.md?url&no-inline";
import leanModel from "../../../../src/Transformer/CapriMilli.lean?url&no-inline";

export const capriMilli: Article = {
  id: "capri-milli-attention-ablations",
  title: "When does Capri-Milli need each of its attention ingredients?",
  lead: "The same model can ace a test with a part removed and fail the moment the question changes. Five comparisons show where that happens.",
  topic: "experiments",
  createdAt: "2026-12-02T14:23:00Z",
  updatedAt: "2026-12-02T15:13:03Z",
  minutes: 8,
  sections: [
    {
      title: "TL;DR",
      paragraphs: [
        "On seeds 11, 17 and 23, full YaRN recovered all 120 held-out pairs after stretching the context from 8 to 128 tokens. With no adaptation the same checkpoints got 0, 1 and 104. The cycle reached 16 of 16 relay pairs in every seed and one middle pass reached 0.",
        "LeRoPE beat fixed RoPE and learned absolute positions on the far-distractor test at lag one in all three seeds. Q/K normalization and SSMax each went from 0 to 64 correct pairs in a fixed-weight stress test. The trained Q/K comparison was mixed, and the trained SSMax advantage depended on the test and on the YaRN temperature.",
      ],
      sources: [
        { label: "Capri-Milli in Lean", href: leanModel },
        { label: "Experiment protocol and reproduction commands", href: protocol },
      ],
    },
    {
      title: "Where does a token go?",
      paragraphs: [
        "Capri-Norm uses the normalization layout from mask 675. Input lookup and output logits both use RMS-normalized rows of the shared embedding table. Inside the feed-forward network, RMSNorm follows ReLU and Down.",
        "Capri-Initialization supplies the starting weights in every trained run. The table and Up draw Gaussian entries with variance 1/D, where D is the residual width. Down uses 1/H, where H is the feed-forward width. Here both widths are 32, so each of those three groups starts with variance 1/32.",
        "Follow the three stored blocks used in the tests. Switch between one and three middle passes and count how many block applications the token makes. The blue arrows carry the previous pass's raw output to the addition before the next middle block.",
        "Each block makes two updates in order. Attention writes into the incoming state first. The feed-forward network reads that sum and writes into it again. Follow the two skip lines in the lower diagram to see which state each write is added to.",
      ],
      capriMilliGraph: true,
      sources: [
        { label: "Capri-Norm and mask 675", href: "#/notes/normalization-order-and-residual-scaling-matter" },
        { label: "Capri-Initialization and the √2 factor", href: "#/notes/capri-norm-embedding-scale" },
      ],
    },
    {
      title: "Which key looks more like the query?",
      paragraphs: [
        "Imagine the query points straight right. The right key is (1, 0). Now place a distractor at (4, 8). Before reading on, which one gets the larger dot product?",
        "The distractor. With query (1, 0), its dot product is 4 and the target's is 1. Shorten both keys to unit length and the distractor's horizontal component drops to about 0.45. The target still points straight right. Q/K RMSNorm does the same comparison of directions, up to a common scale and the small epsilon in the denominator.",
        "Henry et al. use L2 normalization on queries and keys with a learned logit scale. Capri-Milli applies RMSNorm to each head's queries and keys before the rotary step.",
        "We loaded this geometry into one layer of Capri-Milli and let the target and distractor's values carry opposite answers. The positions changed with the seed, while slow rotary bands kept the angle changes small. Every pair included both answer orders. Q/K RMSNorm answered 64/64 pairs per seed. Raw Q/K answered 0/64 in each. These weights were prescribed to make the two score rules disagree.",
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
        "The wrong keys win on mass. SSMax multiplies the gap by the log of the visible key count, so the odds against one wrong key grow with context length. We matched the constant-gain control to SSMax's gap at eight keys, in the same way you would calibrate two scales at a shared reference point. We used full YaRN in both arms, including its extra logit gain at length 128.",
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
        "We trained three position schemes on the same minibatches. Fixed RoPE rotates query and key pairs by predetermined frequencies. LeRoPE starts with those frequencies and learns a multiplier for each band. The absolute control learns a separate vector for each input position and adds it to the token row. Position 63 receives no training gradient in that table. All three schemes run at their base frequencies or position rows, with no YaRN in this test.",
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
        caption: "Full Capri-Milli trained at length 8 and evaluated at length 128. Each cell is out of 120 pairs.",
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
        "It sees the same information for both orders of the inputs. It cannot answer both members of a pair. Three stored layers with three passes through the middle give five applications. Every new pass starts from the saved first-layer state and adds the previous pass's raw output at the same position. That message adds no edge to the graph, but the repeated attention applications can carry the signal across the four edges.",
        "Every seed got 16/16 held-out pairs with replay and 0/16 with one middle pass on the same checkpoint. This isolates the extra applications. A five-layer stack could also reach across the graph. The next question is how much useful depth we can get when those extra applications share weights.",
      ],
      sources: [
        { label: "Thinking Machines Lab, Introducing Inkling 2 Mini (Looping design)", href: "https://thinkingmachines.ai/news/inkling-2-mini/#looping-design" },
      ],
    },
  ],
};
