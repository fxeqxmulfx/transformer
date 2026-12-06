import type { Article } from "./articles.ts";
import vocabulary from "../../../../src/Transformer/CapriCenti/ImageEdit/Vocabulary.lean?url&no-inline";
import block from "../../../../src/Transformer/CapriMilli/V1.lean?url&no-inline";
import stack from "../../../../src/Transformer/Capri/Forward.lean?url&no-inline";
import calls from "../../../../src/Transformer/CapriCenti/Blocks.lean?url&no-inline";
import digitRecognition from "../../../../src/Transformer/CapriCenti/DigitRecognition.lean?url&no-inline";
import format from "../../../../src/Transformer/CapriCenti/ImageEdit/Format.lean?url&no-inline";
import initialization from "../../../../src/Transformer/CapriInitialization/V1.lean?url&no-inline";
import optimizer from "../../../../src/Transformer/Capri/Training.lean?url&no-inline";
import centiTraining from "../../../../src/Transformer/CapriCenti/Training.lean?url&no-inline";
import imageTraining from "../../../../src/Transformer/CapriCenti/ImageEdit/Training.lean?url&no-inline";
import replyLoss from "../../../../src/Transformer/CapriCenti/ImageEdit/Reply/Loss.lean?url&no-inline";
import replyGeneration from "../../../../src/Transformer/CapriCenti/ImageEdit/Reply/Generation.lean?url&no-inline";
import dataset from "../../../capri_centi_image_recognize/README.md?url&no-inline";

export const capriCenti: Article = {
  id: "capri-centi",
  title: "Capri-Centi WIP",
  lead: "How can a model plan an image a tile at a time and still learn from every RGB value it emits?",
  topic: "methods",
  createdAt: "2026-12-05T22:48:00Z",
  updatedAt: "2026-12-06T00:09:31Z",
  minutes: 14,
  sections: [
    {
      title: "TL;DR",
      paragraphs: [
        "Imagine editing a 16-by-8 image. Two 8-by-8 tiles cover it. When Capri-Centi finishes the left tile, it returns those pixels to the user and encodes the same pixels into one row for planning the right tile. During training, the known left tile plays the same role. This gives us a way to supervise every RGB channel while keeping the regional sequence short.",
        "One 512-wide checkpoint encodes tiles, plans their successors and draws their contents. It stores 16 blocks with a 2,048-wide SiLU feed-forward layer and reuses the middle 14 blocks for 32 passes. Lean specifies the model over real numbers. The original MaskEdit pilot normalized the planner output before decoding each tile. On an RTX 5070 Ti it measured a first training loss of 1.30 × 10¹⁵ nats per RGB channel with 32 passes. The same initial weights and example gave 489.233 with one pass. Both exceed the uniform reference of ln(256) ≈ 5.55.",
      ],
      sources: [{ label: "Image-edit experiment and pinned data profiles", href: dataset }],
    },
    {
      title: "What fits in one row?",
      paragraphs: [
        "A pixel with RGB values (17, 80, 241) occupies three local positions. An 8-by-8 RGB tile occupies 192. A whole tile produces one regional row of 512 numbers. A text character also occupies one regional row, obtained by looking up its single ID. The string 한글 takes two rows and 日本語 takes three. The unrestricted alphabet covers Unicode scalars. A training run can pack its alphabet while preserving exactly that correspondence.",
      ],
      table: {
        caption: "Architecture and run inputs for the image-edit profile",
        headings: ["Setting", "Value or rule"],
        rows: [
          ["Residual width and heads", "d = 512. Eight heads of 64 channels, with 32 split-half rotary bands per head."],
          ["Stored depth and reuse", "L = 16, P = 32 total middle passes. Blocks 0 and 15 run once. Each stack call applies 1 + 32 × 14 + 1 = 450 blocks."],
          ["Feed-forward and residuals", "Up 512 × 2,048, SiLU, Down 2,048 × 512. Both residual writes and the replay message use γ = 1/√(2L) ≈ 0.176777."],
          ["Position and attention", "Causal attention, Milli v1 mask 12290. LeRoPE base 10,000. Band j uses axis j mod rank. SSMax uses a learned scalar per stored layer and head."],
          ["Rank and geometry", "The core accepts positive ND extents. RGB editing uses (frame, y, x, channel) with source frame 0 and target frame 1. Tile shape (1, 8, 8, 3). Positive image height and width come from the example."],
          ["Context field and range extension", "Shape.context = 1,024 sizes legacy distance slots. Centi builds causal calls at their actual row counts. Fixed-image inference accepts separate training extents for regional and local axial YaRN, with ramp thresholds 1 and 32 rotations and gain coefficient 0.1."],
          ["Vocabulary", "IDs 0–255 for RGB values, 256–261 for tile markers, 262–268 for segment and answer markers, 269 onward for A active text scalars. Total V = 269 + A."],
          ["Dataset and run controls", "MaskEdit scene pilot, 96 train and 96 test pairs. The initialization comparison used seed 17, nearest-neighbor resize to 16 × 8, batch size 1 and a 100-update schedule. The original pilot used peak LR 0.001, β₂ = 0.95, 2% warmup, 20% cooldown and weight decay 0.0001. Its reported post-update losses belong to that run. The mixed decoder takes a separate control-step budget."],
        ],
      },
      closingParagraphs: [
        "Counting distinct Unicode scalars in the 96 training edit_instruction strings gives A = 52 and V = 321. Six of the 96 held-out instructions contain at least one unseen scalar from the set {0, 2, J, T, W}. The compact encoder reports that condition. An evaluation using this exact inventory should report coverage alongside quality. A predetermined English alphabet is another valid run configuration.",
      ],
      sources: [{ label: "Model shape, token ranges and alphabet construction", href: vocabulary }, { label: "Image geometry and conditioning sequence", href: format }],
    },
    {
      title: "What gets drawn at initialization?",
      paragraphs: [
        "Consider one entry of Down. It combines 2,048 inputs, so its initial standard deviation is 1/√2,048 ≈ 0.02210. An entry of Up combines 512 inputs and starts with twice that standard deviation. The table uses N(0, v) with v denoting variance. Draw each entry independently once in FP32, then reuse the same stored parameters in every pass and every call.",
      ],
      table: {
        caption: "Capri-Initialization v1 and training state",
        headings: ["Quantity", "Shape or scope", "Initialization"],
        rows: [
          ["Raw tied table E", "V × 512, including all markers and RGB rows", "N(0, 1/512), σ ≈ 0.04419. Normalize a row on lookup and on readout."],
          ["WQ, WK, WV, WO", "Four 512 × 512 matrices per stored block", "N(0, 1/512) for every entry."],
          ["Wup and Wdown", "512 × 2,048 and 2,048 × 512 per block", "Up N(0, 1/512). Down N(0, 1/2,048)."],
          ["SSMax s and LeRoPE δ", "s has 16 × 8 entries. δ has 32 entries shared across heads and layers.", "s = 1. δ = 0, so the initial frequency is the base frequency."],
          ["Relative projection, relative scale, distance slots", "Legacy coordinates of the common weight type", "All zero and inactive in the Centi LeRoPE update."],
          ["Normalization and readout", "Parameter-free RMSNorm and a tied classifier", "No affine normalization weights, linear biases or separate output table."],
          ["AdamW and transient state", "One first and one second moment per active scalar", "Both moments and the completed-update counter start at zero. Clear accumulated gradients per update. A new example starts with its own prefix."],
        ],
      },
      closingParagraphs: [
        "The pilot therefore has 50,496,160 active scalar parameters. Count 16 × (4d² + 2d × 2,048) matrix entries, 16 × 8 head gains, 32 frequency offsets and 321 × 512 tied entries. Replaying a block changes compute while its parameter count stays fixed.",
      ],
      sources: [{ label: "Initialization law for every coordinate", href: initialization }, { label: "Active coordinates and optimizer state", href: optimizer }],
    },
    {
      title: "What does one stored block do?",
      paragraphs: [
        "Follow query row n = 1. It sees two keys. The joint Q/K divisor belongs to one token and head, while the next divisor belongs to a row of two raw scores. Only then does the head multiply those scores by s × ln(1 + e), about 1.3133s. At row zero the multiplier is exactly s. The zero-based causal row n and the ND coordinate used for rotation can vary independently.",
        "In the pseudocode X is a sequence of row vectors. RMS(Z, ε) divides each row by √(mean(Z²) + ε). Linear denotes a learned projection. The final table specifies its numerical mode and the precision of the other operations.",
      ],
      pseudocode: `block(X, position, l):
    Q, K, V = heads(Linear(X,WQ[l])), heads(Linear(X,WK[l])), heads(Linear(X,WV[l]))
    for each row t and head h:
        r = sqrt((sum(Q[t,h]²) + sum(K[t,h]²)) / (2 * 64) + eps_qk)
        for band j in 0..31:
            theta = position[t][j mod rank] * 10000^(-2*j/64) * exp(delta[j])
            rotate pair (j, j+32) in Q[t,h]/r and K[t,h]/r by theta
            store rotated pairs in Qrot[t,h], Krot[t,h]
    for each row n and head h:
        raw = [dot(Qrot[n,h], Krot[u,h]) for u = 0..n]
        logits = s[l,h] * ln(n + e) * RMS(raw, eps_score)
        att[n,h] = softmax(logits) @ V[0..n,h]
    Y = X + gamma * RMS(Linear(join_heads(att), WO[l]), eps_row)
    U = RMS(SiLU(Linear(Y, Wup[l])), eps_row)
    return Y + gamma * RMS(Linear(U, Wdown[l]), eps_row)`,
      closingParagraphs: [
        "Centi uses the attention normalization sites of Milli v1, mask 12290 from Part 2. Bit 4096 gives Q and K their joint divisor, bit 8192 normalizes the visible score row before SSMax, and bit 2 normalizes the output projection before the residual gain. Milli v1 takes raw dot products into the score RMS with ε = 10⁻⁸. The earlier Part 2 sweep divided the dot products by the square root of the head width first. The ND input supplies a position per rotary band.",
      ],
      sources: [{ label: "Part 2, attention mask 12290", href: "../../notes/capri-milli-attention-normalization-order/" }, { label: "Shared Milli v1 block and row readout", href: block }],
    },
    {
      title: "Where do 32 passes go?",
      paragraphs: [
        "Suppose the first middle pass has finished. What does block 1 see on the next pass? It sees the saved prelude plus a scaled copy of the previous middle output. Block 2 gets its current input plus that same message, row for row. Saving the prelude and the message separately is enough to reconstruct the loop.",
      ],
      pseudocode: `stack(rows, positions):
    prelude = block(rows, positions, 0)
    previous = absent
    repeat P times:
        X = prelude
        for l in 1..14:
            if previous is present: X = X + gamma * previous
            X = block(X, positions, l)
        previous = X
    return block(previous, positions, 15)

Erow(id) = RMS(E[id], eps_row)
last(rows, points) = stack(rows, points)[last_index]
readout(h, candidates) = Linear(h, transpose(Erow(candidates)))`,
      closingParagraphs: [
        "All three calls below use this stack. A gradient from the 32nd pass can reach earlier passes through both the replay message and the saved prelude. Gradients for each shared matrix sum across those uses.",
        "How large can the replay message get? Follow only the direct additions. Each of 14 middle layers adds γ times the same raw row. Together they contribute 14γ ≈ 2.475 copies of the previous row per pass. Across 31 replays that path has coefficient (14γ)³¹ ≈ 1.59 × 10¹². The learned writes also contribute. The tile encoder normalizes its summary. At the next tile’s coordinate the planner passes its raw NEXT row to the local image decoder. The RGB classifier scores the decoder’s raw final row. In the original pilot with a normalized planner output, one optimizer update still left a loss of 1.17 × 10¹⁵ on the first eligible held-out pair. Longer-run image quality remains an open question.",
      ],
      sources: [{ label: "Prelude, middle folding and replay schedule", href: stack }],
    },
    {
      title: "How does the right tile see the left one?",
      paragraphs: [
        "In the 16-by-8 example the regional stream starts with a source marker, two source summaries, a source-end marker, the delimited instruction and a target-start marker. Each summary reads all 192 local slots and then one summary token. Its local coordinates restart at the tile origin. The tile itself has a coordinate in the regional grid. Text and delimiters use the line (−1, offset, 0, 0).",
        "Centi inherits the encoder’s summary normalization from Capri’s ND tile representation. For the left tile it adds the normalized SUMMARY state to Erow(PAST_PATCH). To draw the right tile it adds the raw regional NEXT state to Erow(DRAW_LATENT).",
        "TODO (NIST SD19): Compare digit validation accuracy with and without RMSNorm on the tile’s SUMMARY row, using the same writer split and training settings.",
      ],
      pseudocode: `encode(tile):
    rows = Erow(tile.ids in raster order) ++ [Erow(SUMMARY)]
    points = tile.local_points ++ [origin]
    return Erow(PAST_PATCH) + RMS(last(rows, points), eps_row)

regional_hidden(past, query_point):
    rows = past.embeddings ++ [Erow(NEXT_PATCH)]
    return last(rows, past.points ++ [query_point])

cell_scores(latent, prior):
    rows = [Erow(DRAW_LATENT) + latent, Erow(CELL_START)] ++ Erow(prior)
    points[i] = tile.local_point(max(i-1, 0))
    return readout(last(rows, points), RGB_ids)

image(past, geometry, teacher_target_or_absent):
    for target tile in block-raster order:
        z = regional_hidden(past, tile.regional_point)
        prior = []
        for local slot in raster order, channel varying fastest:
            if slot outside geometry: prior.append(PAD); continue
            logits = cell_scores(z, prior)
            if teacher target supplied:
                b = target byte at slot
                loss += logsumexp(logits) - logits[b]
            else: b = argmax(logits)
            prior.append(b)
        output.write_real_cells(tile, prior)
        past.append(tile.regional_point, encode(prior))
    past.push(END_IMAGE)
    return output, past, loss`,
      closingParagraphs: [
        "The tile extent along each axis is rounded up when partitioning the image. Pad slots stay visible to the local encoder and enter the prefix of later slots. They contribute zero supervised terms and disappear when the host joins and crops the user image. During teacher forcing every earlier true tile is encoded with the current weights. During generation the regional history receives the tile actually emitted.",
        "For a fixed-size image the training loss is the sum of the real channel losses divided by batch size × height × width × 3. Uniform RGB logits cost ln 256 per channel. The source image, instruction and forced image-end marker supply context.",
      ],
      sources: [{ label: "Local positions, block summaries and next-cell logits", href: calls }, { label: "Image-only objective and gradient", href: imageTraining }],
    },
    {
      title: "Who decides whether the answer is text?",
      paragraphs: [
        "If every target is an edited image, the caller can append the image-start marker. For a mixed answer the conditioning stops after the instruction-end marker. The final hidden row h at the next symbol position scores two normalized table rows, one for text and one for an image. The same decision receives a target during training.",
        "Which side of the dot product gets normalized? Part 1 chose mask 675 with bit 64 off and normalized tied embedding rows. The score for candidate i is h · Erow(i). Doubling h therefore doubles every score before softmax. This rule applies to format choices, text, segment boundaries and RGB values.",
      ],
      pseudocode: `past = [SRC, encoded source tiles, END_SRC, TXT, instruction characters, END_TXT]
state = FIRST
loop:
    if decoding and budget == 0: return incomplete
    if decoding: budget -= 1
    if state == IMAGE:
        output_image, past, image_loss = image(past, geometry, teacher_image_or_absent)
        emit(output_image); accumulate(image_loss); state = BETWEEN; continue
    allowed = {TEXT, IMAGE}                   if state == FIRST
              {TEXT, IMAGE, END_ANSWER}       if state == BETWEEN
              {active characters..., END_TXT} if state == TEXT
    h = regional_hidden(past, next_symbol_point)
    logits = readout(h, allowed)
    t = teacher token during training, otherwise argmax over allowed
    during training: accumulate(logsumexp(logits) - logits[t])
    if t == END_ANSWER: return completed reply
    past.push(t)
    if t == TEXT: state = TEXT
    if t == IMAGE: state = IMAGE
    if t == END_TXT: state = BETWEEN
    if t is a character: emit(t)`,
      closingParagraphs: [
        "Take a one-character answer followed by a one-pixel image. At uniform scores its total loss is ln 2 + 2 ln(A + 1) + 3 ln 256 + 2 ln 3. Read the terms from left to right: opening text, emitting and closing it, drawing three channels, then the two choices at segment boundaries. The formal mixed objective sums all decisions in one reply and averages these totals across examples. MaskEdit supplies image targets. Learning the other paths requires examples that take them.",
        "The RGB and control calls share weights. The fixed-image generator can use axial YaRN when extents grow, with interpolation by the band's own axis and a gain based on grid-volume stretch. The mixed-reply generator currently uses the training weight view for its segments.",
      ],
      sources: [{ label: "Part 1, steps 7–8 and mask 675", href: "../../notes/normalization-order-and-residual-scaling-matter/" }, { label: "Mixed-reply objective and uniform-score proof", href: replyLoss }, { label: "Greedy generation and its stopping rule", href: replyGeneration }],
    },
    {
      title: "Which ten rows can answer a handwritten digit?",
      paragraphs: [
        "One SD19 image has 128 × 128 grayscale pixels. Each of its 256 tiles contributes one summary. After the source-end and text-start markers, the regional NEXT row h predicts one character. The ten choices occupy rows 269 through 278 in digit order. For example, the score for ‘7’ is h · Erow(276). Ten equal scores give a cross-entropy of ln(10) for any label.",
        "The compact C++/CUDA profile uses width 128, two 64-channel heads, eight layers, a 512-wide FFN and one pass. The earlier digit pilot applied an extra RMSNorm to h. Its measured losses belong to that earlier classifier.",
      ],
      sources: [{ label: "SD19 input, tied logits and uniform loss in Lean", href: digitRecognition }, { label: "Native digit experiment", href: dataset }],
    },
    {
      title: "Which arithmetic does the GPU use?",
      paragraphs: [
        "Follow one row through Up. Keep its input X and master matrix W in FP32. Round temporary operands to BF16 for XW, accumulate in FP32 and pass the FP32 output to SiLU. The native backward products use TF32-capable FP32 matrix operations on the upstream gradient, the saved input and the master weights. TF32 is an execution mode for a product. The gradients and checkpoint remain FP32 arrays.",
      ],
      pseudocode: `Linear(X, W):
    save FP32 X and W for the backward pass
    return GEMM(BF16(X), BF16(W), accumulator=FP32, result=FP32)

Linear.backward(dY):
    dX = GEMM_TF32(dY, transpose(W), accumulator=FP32)
    dW = GEMM_TF32(transpose(X), dY, accumulator=FP32)
    return dX, dW

RMS.backward(x, dy, eps):
    r = sqrt(mean(x*x) + eps)
    return dy/r - x * mean(x*dy)/r^3             # strict FP32 throughout`,
      table: {
        caption: "Centi arithmetic on the RTX 5070 Ti",
        headings: ["Operation", "Forward or storage", "Backward or update"],
        rows: [
          ["Q/K/V/O, FFN Up/Down, candidate-row classifier", "BF16 operands, FP32 accumulation and output. Gather the allowed normalized table rows before projection.", "TF32 GEMMs for dX = dY Wᵀ and dW = Xᵀ dY, FP32 accumulation and output. Use strict FP32 GEMM when TF32 is unavailable."],
          ["Rotated QKᵀ and attention weights × V", "Strict FP32 products and reductions, including causal rows.", "Strict FP32 for both score and value gradients."],
          ["RMSNorm, joint Q/K divisor, LeRoPE and SSMax", "Strict FP32 squares, means, reciprocal roots, frequencies, sin/cos and natural log.", "Strict FP32 normalization derivatives, gain and shared frequency reductions."],
          ["Softmax, loss, SiLU, all residual and replay additions", "Strict FP32. Subtract the visible maximum for softmax or log-sum-exp.", "FP32 adjoints, including residual paths and the accumulation across passes."],
          ["Tied table and feedback", "FP32 raw parameter, FP32 normalized lookup and FP32 tile summaries. Character IDs, channel values, ranks and indices remain integers.", "FP32 sum of lookup and classifier gradients into the same row, including earlier encoded tiles."],
          ["Optimizer and saved state", "Initialize and store masters, moments and saved projection inputs in FP32.", "FP32 accumulated parameter gradients, frequency-group clipping, moments, bias correction, decay and parameter update."],
        ],
      },
      closingParagraphs: [
        "Select compute modes per operation. A process-wide fast-math switch could silently round the sensitive attention products. Small candidate sets such as the two opening markers may use a strict FP32 dot-product fallback. A TF32-forward comparison changes the projection operands alone and keeps the same epsilons. Lean's real-valued gradient and the uniform-loss identity are references for testing a GPU implementation.",
      ],
      sources: [{ label: "Milli v1 precision profile and prior experimental scope", href: "../../notes/capri-milli-attention-ablations/" }, { label: "NVIDIA cuBLAS compute types", href: "https://docs.nvidia.com/cuda/cublas/index.html#cublascomputetype-t" }],
    },
    {
      title: "Which denominator needs which epsilon?",
      paragraphs: [
        "At zero mean square, a row epsilon of 10⁻⁵ gives a denominator of about 0.003162. AdamW instead adds its epsilon after the square root. These are different calculations even when the surrounding projection runs on Tensor Cores.",
      ],
      table: {
        caption: "Numerical and optimizer hyperparameters",
        headings: ["Site", "Value", "Where it enters"],
        rows: [
          ["Embedding, tile summary, attention write, activated Up, Down", "εrow = 10⁻⁵", "√(row mean square + εrow). Each classifier reads its raw final hidden row."],
          ["Q/K within a head", "εqk = 2⁻²³ ≈ 1.19209 × 10⁻⁷", "One divisor from the 128 squared Q and K components."],
          ["Raw visible score row", "εscore = 10⁻⁸", "RMS denominator before s × ln(n + e)."],
          ["AdamW", "β₁ = 0.9, β₂ = 0.98, εadam = 10⁻⁸", "Bias-corrected denominator √v̂ + εadam."],
          ["Decoupled decay and clipping", "λ = 0.1 for the tied table, projection matrices and SSMax head gains. λδ = 0 for LeRoPE offsets.", "Clip the L2 norm of the 32 shared frequency gradients to 1 after accumulation."],
          ["WSD schedule", "Peak η is a run parameter (--lr). The best value remains open. B counts optimizer updates.", "Linear warmup for 1% of B (at least one update), hold at peak through B − floor(B/10), then cosine decay over the final 10%. Phase lengths round down."],
        ],
      },
      pseudocode: `optimizer_step(batch, k, peak):                       # k = completed updates + 1
    loss = fixed_image_mean(batch) or mixed_reply_mean(batch)
    g = backward(loss)                          # sum all shared uses, in FP32
    g.delta /= max(1, norm2(g.delta))
    warm = max(1, floor(B / 100)); start = B - floor(B / 10)
    eta = peak * min(1, k / warm)
    if k > start: eta = peak * (1 + cos(pi * (k-start)/(B-start))) / 2
    for each active parameter w:
        m = beta1*m + (1-beta1)*g[w]
        v = beta2*v + (1-beta2)*g[w]^2
        mhat = m/(1-beta1^k); vhat = v/(1-beta2^k)
        w = (1-eta*decay[w])*w - eta*mhat/(sqrt(vhat)+eps_adam)`,
      closingParagraphs: [
        "With a budget of 1,000 updates, step 1 uses one tenth of the peak and step 10 reaches it. Step 900 still uses the full peak. Step 950 uses half and step 1,000 reaches zero. The native trainer saves the peak with the optimizer state. Its CLI default of 0.001 comes from the pilot.",
        "A concrete first check is possible before fitting a single image. Set the checkpoint to zero and send one pixel through teacher forcing. Its three target channels each contribute ln 256. Then ask the mixed-reply model to choose a format. Its very first prediction contributes ln 2. Those two numbers test which rows of the shared table actually entered each softmax.",
      ],
      sources: [{ label: "Capri AdamW groups, clipping and update", href: optimizer }, { label: "Centi AdamW profile and one-based WSD schedule", href: centiTraining }],
    },
  ],
};
