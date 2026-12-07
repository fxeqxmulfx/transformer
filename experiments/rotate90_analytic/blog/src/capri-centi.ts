import type { Article } from "./articles.ts";
import stream from "../../../../src/Transformer/CapriCenti/Stream.lean?url&no-inline";
import planes from "../../../../src/Transformer/CapriCenti/Planes.lean?url&no-inline";
import kvCache from "../../../../src/Transformer/CapriCenti/KVCache.lean?url&no-inline";
import raster from "../../../../src/Transformer/CapriCenti/Raster.lean?url&no-inline";
import pseudocode from "./capri-centi-pseudocode.txt?raw";
import vocabulary from "../../../../src/Transformer/CapriCenti/ImageEdit/Vocabulary.lean?url&no-inline";
import block from "../../../../src/Transformer/CapriMilli/V1.lean?url&no-inline";
import stack from "../../../../src/Transformer/CapriCenti/Ring.lean?url&no-inline";
import calls from "../../../../src/Transformer/CapriCenti/Blocks.lean?url&no-inline";
import digitRecognition from "../../../../src/Transformer/CapriCenti/DigitRecognition.lean?url&no-inline";
import format from "../../../../src/Transformer/CapriCenti/ImageEdit/Format.lean?url&no-inline";
import initialization from "../../../../src/Transformer/CapriInitialization/V1.lean?url&no-inline";
import optimizer from "../../../../src/Transformer/Capri/Training.lean?url&no-inline";
import centiTraining from "../../../../src/Transformer/CapriCenti/Training.lean?url&no-inline";
import imageTraining from "../../../../src/Transformer/CapriCenti/ImageEdit/Training.lean?url&no-inline";
import replyLoss from "../../../../src/Transformer/CapriCenti/ImageEdit/Reply/Loss.lean?url&no-inline";
import replyGeneration from "../../../../src/Transformer/CapriCenti/ImageEdit/Reply/Generation.lean?url&no-inline";
import rgbStream from "../../../../src/Transformer/CapriCenti/ImageEdit/Stream.lean?url&no-inline";
import divisionStream from "../../../../src/Transformer/CapriCenti/Division97/Stream.lean?url&no-inline";
import divisionProtocol from "../../../../src/Transformer/CapriCenti/Division97/Protocol.lean?url&no-inline";
import divisionGeneration from "../../../../src/Transformer/CapriCenti/Division97/Generation.lean?url&no-inline";
import divisionTraining from "../../../../src/Transformer/CapriCenti/Division97/Training.lean?url&no-inline";
import dataset from "../../../capri_centi_image_recognize/README.md?url&no-inline";

export const capriCenti: Article = {
  id: "capri-centi",
  title: "Capri-Centi WIP · Reading a handwritten digit",
  lead: "A handwritten 7 sits in a grid of 16,384 pixels. When the question and the first tile are already in view, what should the next tile get to see?",
  topic: "methods",
  createdAt: "2026-12-05T22:48:00Z",
  updatedAt: "2026-12-07T00:01:13Z",
  minutes: 18,
  sections: [
    {
      title: "TL;DR",
      paragraphs: [
        "Picture the tile grid as a checkerboard. The image visits all even squares first, then the odd squares. Each tile reads its shared border from the canvas and visits the new pixels in their own local checkerboard order. For color images, a single pass predicts red, green and blue in order from one shared table of 256 values. For grayscale digits, a coarse pass predicts the high four bits of each pixel and a second pass fills in its low bits. The final local state contributes one normalized row to the global prefix at the tile’s grid coordinates plus the prefix length saved when IMAGE opened. The earlier isolated-tile classifier reached 99.67% on writer-held-out validation and 98.49% on NIST’s HSF 4 test partition with 148,952 parameters. The two-pass decoder has been checked for causal replay. Its effect on image quality has yet to be measured.",
      ],
      sources: [
        { label: "Follow one digit through the model", href: "#digit-recognition" },
        { label: "Watch two RGB tiles being drawn", href: "#image-answer" },
        { label: "Read two digits and draw their sum modulo m", href: "#mixed-input-output" },
      ],
    },
    {
      title: "How does a patch of ink reach the answer?",
      paragraphs: [
        "Suppose two neighboring grayscale pixels have intensities 167 and 50, written A7 and 32 in hexadecimal. Cover the last digit of each. What can you still see? The first pixel lies between 160 and 175, the second between 48 and 63. Their contrast is already visible. The decoder chooses A and 3 first, giving the whole tile sixteen possible levels per channel. Only then does it choose 7 and 2. Shifting the first digit left by four bits and inserting the second gives back each exact intensity.",
        "Which pixels can help refine the first one? Its low digit can use the high digit of the second pixel, even though that pixel comes later in the local schedule. It also sees the question and the fixed edge. Each choice has sixteen candidates. Once the last low digit enters, the next tile inherits one normalized row.",
        "Imagine that IMAGE occupies row 99. The prefix now has 100 rows. In a two-by-three grid the first three summaries get positions (100,100), (100,102) and (101,101). Those are the even squares. Where does the fourth tile go? The first odd square is the gap in the top row at (100,101). The two remaining summaries land at (101,100) and (101,102). All six tiles use the same offset of 100.",
        "Look inside the fourth tile. Its local pass starts after 103 global rows, so its first pixel uses (103,103) for both nibble passes. Its finished summary uses (100,101). After all six summaries, END_IMAGE occupies row 106. If another IMAGE opens at row 107, its first summary uses (108,108).",
        "How far does one pixel turn a head with eight channels? At initialization a step to the right turns the two x bands by 1 and 0.01 radians. A step down turns the two y bands by exactly those angles. Each band has its own learned multiplier, so the two axes can acquire different frequencies during training.",
        "At the default one-pixel overlap and maximum side eight, a 128 × 128 digit contributes 19 × 19 = 361 tile rows. IMAGE, the tiles, END_IMAGE and TEXT make 364 global positions before the digit. Two passes double the number of local predictions per new byte. The number of global positions stays at 364.",
      ],
      centiFigure: "architecture",
      pseudocode,
      sources: [{ label: "Causal Transformer block", href: block }, { label: "Typed stream in Lean", href: stream }, { label: "Two-pass byte reconstruction and replay", href: planes }, { label: "Digit logits and loss in Lean", href: digitRecognition }],
    },
    {
      title: "What does the next tile know about the seam?",
      paragraphs: [
        "Draw a diagonal across a 15 × 15 image with two windows in each direction. The checkerboard visits the upper left and lower right first. The upper right comes next, then the lower left. Look at that last 8 × 8 window. Its top row and right column already exist on the canvas. How many pixels can it still choose? The two edges share their corner, so 15 pixels are fixed and the other 49 form a 7 × 7 square.",
        "For RGB the 15 fixed pixels supply 45 channel values. All 45 byte values enter before sampling starts. During training those values come from the reference image. During generation they come from the canvas. The 49 new pixels require 147 byte predictions. Each is charged once, in the first window that owns it.",
        "Keep the two-by-two grid and enlarge the picture to 16 × 16. The two window widths become 8 and 9. The final lower-left window now has 8 × 7 new pixels. Image size, tile count and overlap together determine what is fixed at a seam. The shared edge is identical by construction. Whether the stroke continues naturally into the new region is an empirical question.",
      ],
      sources: [{ label: "Window geometry and fixed-border generation in Lean", href: raster }],
    },
    {
      title: "Which keys survive when the tile closes?",
      paragraphs: [
        "Suppose the global sequence has 100 rows. To draw another byte, a query still needs all the visible keys. But those first 100 rows cannot change in causal attention. At each block visit we can keep their rotated keys and their values and project only the rows we append. This is the key–value cache.",
        "Open a tile with 15 known RGB pixels after 100 global rows. The 45 fixed channel bytes, read in local checkerboard order, fill rows 100 through 144. Row 144 predicts the red byte of the first fresh pixel. After that byte enters at row 145, the model can use it to predict green.",
        "Which row should the next tile inherit? Normalize the final local hidden row and run that single summary through the global stack at causal row 100, adding the window’s grid row and column to the saved image origin for the rotary angles. The global cursor now reads 101. Local K/V slots are free for the next tile. If block 1 runs twice, the two visits cache different residuals, so each visit keeps its own keys and values.",
      ],
      sources: [{ label: "Incremental attention and the two cache cursors in Lean", href: kvCache }],
    },
    {
      title: "Follow a handwritten seven through the historical classifier",
      paragraphs: [
        "Would the bend in this pen stroke tell you the digit on its own? Follow one tile from a NIST test image, then watch what changes when the same four blocks see the full page. The values come from the width-64 model after 30 epochs.",
      ],
      centiFigure: "digit-trace",
      closingParagraphs: [
        "Where do the 260 rows come from? SRC marks the start of the image. Next come 256 summaries, one vector of 64 numbers for each 8 × 8 tile, from left to right and top to bottom. /SRC marks the end of the image. TEXT opens a text answer. For this task the caller asks for one digit. At NEXT, the last row, the model can see tiles from both the top bar and the descending stroke. It scores the ten possible characters and gives 7 the highest score.",
      ],
    },
    {
      title: "How does the right tile know what was drawn on the left?",
      paragraphs: [
        "Imagine a 16 × 8 picture made of two square tiles, blue on the left and white on the right. Ask for the blue tile to become red. The colors below illustrate the requested edit. They are a hypothetical example of the RGB decoder, separate from the recorded digit prediction above.",
      ],
      centiFigure: "image-reply",
      closingParagraphs: [
        "Read the input in order. IMAGE opens the two-tile source. Its closing marker follows the second tile, then TEXT opens the instruction. After the instruction another IMAGE opens the drawing. The drawing uses the same 16 × 8 raster as the source. Both image openings therefore schedule two tiles.",
        "In this example the two tiles are disjoint. To start the red tile, the image opener scores 256 red values. Suppose it chooses 255. That row helps predict green, and both chosen rows help predict blue. If the next two choices are zero, the first pixel is already (255, 0, 0) when the decoder reaches the next even square.",
        "Each 8 × 8 RGB tile has 192 channel values. After 192 byte choices, the left tile contributes one row. The right tile can read that row from its first choice. Its last local state supplies the global row that predicts the closing delimiter.",
      ],
      sources: [{ label: "RGB geometry and objective", href: rgbStream }, { label: "Teacher forcing and sampled tile replay", href: stream }],
    },
    {
      title: "What would the sum of two handwritten digits look like modulo ten?",
      paragraphs: [
        "Read the two handwritten digits below. What picture should come back if the instruction says “draw their sum modulo ten”? Press Play to follow two recorded model predictions into a browser-drawn answer. Then try modulus seven with the same handwriting.",
      ],
      centiFigure: "mixed-reply",
      closingParagraphs: [
        "Look at the three panels. The outer two are original 128 × 128 scans from NIST HSF 4. The middle one shows the plus sign from the experiment’s stroke generator with seed 17. We ran the 30-epoch, width-64 classifier separately on the left and right scans. Its recorded predictions were 7 and 8. The browser then adds the readings and draws the expected remainder with a bitmap font.",
        "With modulus ten, 7 + 8 gives 15, and removing one group of ten leaves 5. The reply writes the sum as text, opens IMAGE and fills a 384 × 128 picture of the numeral 5, matching the three input panels laid side by side. The illustrated disjoint 8 × 8 layout gives each picture 48 × 16 = 768 tiles. After /IMAGE it opens TEXT again for the caption, closes it with /TEXT and chooses END_ANSWER. Switch the modulus to seven: two groups of seven fit into 15, so the same two scans now give a picture of 1.",
        "What happened when we gave a freshly initialized Capri-Centi all three panels and asked it to draw the result itself? In the native pilot each panel was reduced to 12 × 12 pixels. We trained on four moduli for each of 600 triplets. After 600 updates, the model drew the same eight black pixels for these scans under both moduli. None of its first 32 held-out drawings matched the target exactly.",
        "The animation reads text → image → text. The historical native pilot put its one source image before the instruction and produced one image. The current typed stream can put text on either side of a picture, on input or output. Each tile reads the prefix accumulated up to that tile. A learned final caption could attend to the summaries of the picture just drawn as well as the original request.",
      ],
      sources: [{ label: "Native modular-sum experiment and run commands", href: dataset }, { label: "Modular-sum pilot input prefix", href: format }, { label: "Allowed output choices at each boundary", href: replyGeneration }],
    },
    {
      title: "What should a picture of 7 divided by 2 produce modulo 97?",
      paragraphs: [
        "Look for a number whose double leaves 7 after removing a multiple of 97. Doubling 52 gives 104, exactly 97 + 7. The target drawing shows 52. The text answer is also 52, one token in a vocabulary of 97 numbers.",
        "The same image operator reads the handwritten expression and draws the result. Every fresh channel gets one 256-way decision. A uniform prediction assigns probability 1/256 to the observed byte and costs ln 256 nats. Training sums these costs and every other supervised decision within an equation, then averages the totals over the equations in the batch. At the end of the last tile, its last local state supplies the summary from which the model predicts IMAGE_END.",
        "For a number in a text segment the global predecessor scores CONTENT and scores the value among 97 normalized number rows. A 96 × 32 RGB reply drawing has 9,216 channel bytes and thus 9,216 predictions. An image and a one-number text answer have five reply control losses in total. The historical runs below used a control decision at every raster position as well.",
      ],
      sources: [{ label: "Division experiment and checks", href: dataset }, { label: "Control and value rows in Lean", href: divisionProtocol }, { label: "Sampling the reply in Lean", href: divisionGeneration }, { label: "Historical summed objective", href: divisionTraining }, { label: "Current typed division stream", href: divisionStream }],
    },
    {
      title: "The task · Which digit did the writer mean?",
      paragraphs: [
        "Each NIST Special Database 19 example is a native 128 × 128 bitmap and one digit label from its class directory. The trainer keeps every pixel at its original position, with values 0 or 255. There is no resizing or data augmentation. The host opens a one-character text answer, so the ten possible outputs are known in advance.",
        "Try tracing the score for ‘7’. Digit zero starts at embedding row 269, so seven uses row 276. Take the dot product of the raw NEXT vector with that normalized table row. Repeat for the other nine digits. The largest score gives the prediction. During training, cross-entropy charges the negative natural log of the probability assigned to the labeled digit. Ten equal scores cost ln(10), about 2.303 nats per image.",
      ],
      sources: [{ label: "SD19 experiment, run commands and profile definitions", href: dataset }],
    },
    {
      title: "The split · Whose handwriting is held out?",
      paragraphs: [
        "A writer can contribute many digits. Holding out one of their sevens tells us little about recognizing a new person’s handwriting if their other sevens were in training. The loader reads writer IDs from NIST’s .mit manifests. In the six-partition training pool, it orders writers with fixed seed 17 and selects whole writers totaling the nearest whole-image count to 20% of the pool. Changing the training seed reshuffles examples while preserving those memberships.",
      ],
      table: {
        caption: "402,953 images, counted once from the individual NIST partitions",
        headings: ["Split", "Images", "Selection and use"],
        rows: [
          ["Training", "275,446", "Remaining writers in HSF 0, 1, 2, 3, 6 and 7. The trainer visits each image once per epoch."],
          ["Validation", "68,861", "Whole writers held out from the same six partitions. Used to compare learning rates and tile-summary settings."],
          ["HSF 4", "58,646", "Separate official test partition. Used to measure recognition on a different writer population."],
        ],
      },
      closingParagraphs: [
        "HSF 4 supplied no gradients. During the later size search its scores were recorded every five epochs and informed subsequent choices of width and training budget. The best HSF 4 score therefore describes that search.",
      ],
    },
    {
      title: "Learning curve · When does HSF 4 catch up?",
      paragraphs: [
        "Each point comes from the same width-64 checkpoint series. One epoch visits all 275,446 training images in 1,076 batches of up to 256. The learning rate rises to 0.003 over the first 322 updates, stays there through epoch 27, then follows a cosine down to zero at update 32,280. Points are five epochs apart.",
      ],
      centiFigure: "learning-curve",
      closingParagraphs: [
        "Look at epochs 15 and 20. Validation edges up from 99.06% to 99.08%, while HSF 4 falls from 96.94% to 95.97%. At epoch 25, the last evaluation before cooldown, HSF 4 is back to 97.09%. It finishes at 98.49%, a gain of 1.40 percentage points over that last interval. Mean HSF 4 cross-entropy falls from 0.0963 to 0.0480 nats per image over the same interval.",
      ],
    },
    {
      title: "Result · How far is 98.49% from the goal?",
      paragraphs: [
        "The best completed model read 57,758 of 58,646 HSF 4 digits correctly, leaving 888 errors. A score of at least 99% allows 586 errors on this set. That leaves 302 more digits to get right. On validation the same checkpoint read 68,632 of 68,861 correctly.",
        "All rows below use seed 17, 8 × 8 tiles, one visit to each block, raw tile summaries and batches of 256. At four bytes per FP32 parameter, the best model’s weights occupy about 582 KiB. Its digit path reads 132,248 parameters because pixel values, markers and digit candidates use only 18 of the 279 embedding rows.",
      ],
      table: {
        caption: "Finished size-search runs. Each row ends after its own cooldown.",
        headings: ["Width / heads / blocks / FFN", "Total parameters (read by digits)", "Epochs", "Peak rate", "Validation", "HSF 4"],
        rows: [
          ["8 / 1 / 3 / 16", "3,775 (1,687)", "100", "0.01", "97.35%", "92.22%"],
          ["16 / 2 / 3 / 32", "10,618 (6,442)", "100", "0.01", "99.45%", "97.77%"],
          ["32 / 2 / 4 / 64", "41,712 (33,360)", "3", "0.003", "99.10%", "96.56%"],
          ["32 / 2 / 4 / 64", "41,712 (33,360)", "15", "0.003", "99.47%", "97.93%"],
          ["32 / 2 / 4 / 64", "41,712 (33,360)", "30", "0.003", "99.59%", "98.15%"],
          ["64 / 4 / 4 / 128", "148,952 (132,248)", "10", "0.003", "99.56%", "98.14%"],
          ["64 / 4 / 4 / 128", "148,952 (132,248)", "30", "0.003", "99.67%", "98.49%"],
        ],
      },
      sources: [{ label: "Size search, run settings and stopping points", href: dataset }],
    },
    {
      title: "Did normalizing each tile summary help?",
      paragraphs: [
        "The first width-32 comparison at seed 17 favored raw summaries on validation. The follow-up paired raw and RMS-normalized summaries at seeds 1, 2, 3, 4 and 17, for three epochs at 0.003. Both settings averaged 96.05% on HSF 4. The paired change from removing RMSNorm was −0.01 percentage points with a standard error of 0.30 points. Its sign changed with the seed.",
      ],
      table: {
        caption: "HSF 4 accuracy for the two 41,712-parameter models · width 32, seed 17, 15 epochs",
        headings: ["Epoch", "RMS-normalized SUMMARY", "Raw SUMMARY"],
        rows: [
          ["5", "94.63%", "93.98%"],
          ["10", "94.86%", "95.19%"],
          ["15", "97.95%", "97.80%"],
        ],
      },
      closingParagraphs: [
        "At epoch 10 the raw run leads. Five epochs later the normalized run leads. Even the earlier 15-epoch raw run with the same settings finished at 97.93%, beside 97.80% in the recheck. The order of floating-point sums in attention changed between runs, so rounding can affect a comparison at this scale. The isolated checkpoint profile retained RMSNorm on the local SUMMARY row. Both settings score digits from the raw regional NEXT row.",
      ],
      sources: [{ label: "Paired normalization runs and reproduction commands", href: dataset }],
    },
    {
      title: "How did the original RGB pilot encode tiles?",
      paragraphs: [
        "Imagine editing a 16-by-8 image. Two 8-by-8 tiles cover it. When Capri-Centi finishes the left tile, it returns those pixels to the user and encodes the same pixels into one row for planning the right tile. During training, the known left tile plays the same role.",
        "A pixel with RGB values (17, 80, 241) occupies three local positions. An 8-by-8 RGB tile occupies 192. A whole tile produces one regional row of 512 numbers. A text character also occupies one regional row, obtained by looking up its single ID. The string 한글 takes two rows and 日本語 takes three. The unrestricted alphabet covers Unicode scalars. A training run can pack its alphabet while preserving exactly that correspondence.",
      ],
      table: {
        caption: "Current RGB stack and inputs used in the historical pilot",
        headings: ["Setting", "Value or rule"],
        rows: [
          ["Residual width and heads", "d = 512. Eight heads of 64 channels, with 32 split-half rotary bands per head."],
          ["Stack depth", "L = 16 stored blocks. With P turns, blocks 0 and 15 run once and blocks 1 through 14 run P times: 2 + 14P evaluations."],
          ["Feed-forward and residuals", "Up 512 × 2,048, SiLU, Down 2,048 × 512. With one training turn there are 16 visits and 32 residual writes, each scaled by γ = 1/√32 ≈ 0.176777."],
          ["Position and attention", "Causal attention, Milli v1 mask 12290. LeRoPE base 10,000. Within a tile, bands 2k and 2k+1 use y and x respectively and share base frequency 10,000^(−4k/HEAD_DIM). SSMax uses a learned scalar per stored layer and head."],
          ["Rank and geometry", "The core accepts positive ND extents. The typed RGB stream uses (N_img + tile_y, N_img + tile_x) for completed tiles, with N_img fixed immediately after IMAGE, (i,i) for text and controls at ordinal i, and (N + y, N + x) for local bytes in a tile opened after N entries. An 8 × 8 RGB window contains 192 bytes including its fixed border. The historical editor used (frame, y, x, channel). One positive height and width apply to every image throughout training and generation with a checkpoint."],
          ["Context field and range extension", "Shape.context = 1,024 sizes legacy distance slots. Centi builds causal calls at their actual row counts. Fixed-image inference accepts separate training extents for regional and local axial YaRN, with ramp thresholds 1 and 32 rotations and gain coefficient 0.1."],
          ["Vocabulary", "RGB ties all three channels to rows 0–255. SD19 uses rows 0–15 for high nibbles and 16–31 for low nibbles. Both profiles reserve 256–268 for markers and 269 onward for A text scalars, giving V = 269 + A stored rows."],
          ["Dataset and run controls", "MaskEdit scene pilot, 96 train and 96 test pairs. The initialization comparison used seed 17, nearest-neighbor resize to 16 × 8, batch size 1 and a 100-update schedule. The original pilot used peak LR 0.001, β₂ = 0.95, 2% warmup, 20% cooldown and weight decay 0.0001. Its reported post-update losses belong to that run. The mixed decoder takes a separate control-step budget."],
        ],
      },
      closingParagraphs: [
        "The original MaskEdit pilot normalized the planner output before decoding each tile. Its 32-pass model added the previous pass’s hidden rows at every middle block and started at 1.30 × 10¹⁵ nats per RGB channel on the first training pair. One pass with the same initial weights and example gave 489.233. Both exceed the uniform reference of ln(256) ≈ 5.55.",
        "Counting distinct Unicode scalars in the 96 training edit_instruction strings gives A = 52 and V = 321. Six of the 96 held-out instructions contain at least one unseen scalar from the set {0, 2, J, T, W}. The compact encoder reports that condition. An evaluation using this exact inventory should report coverage alongside quality. A predetermined English alphabet is another valid run configuration.",
      ],
      sources: [{ label: "Model shape, token ranges and alphabet construction", href: vocabulary }, { label: "Image geometry and conditioning sequence", href: format }],
    },
    {
      title: "What gets drawn at initialization?",
      paragraphs: [
        "Consider one entry of Down. It combines 2,048 inputs, so its initial standard deviation is 1/√2,048 ≈ 0.02210. An entry of Up combines 512 inputs and starts with twice that standard deviation. The table uses N(0, v) with v denoting variance. Draw each entry independently once in FP32, then reuse the same stored parameters on every call to that block.",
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
        "The pilot therefore has 50,496,160 active scalar parameters. Count 16 × (4d² + 2d × 2,048) matrix entries, 16 × 8 head gains, 32 frequency offsets and 321 × 512 tied entries.",
      ],
      sources: [{ label: "Initialization law for every coordinate", href: initialization }, { label: "Active coordinates and optimizer state", href: optimizer }],
    },
    {
      title: "What does one stored block do?",
      paragraphs: [
        "Follow query row n = 1. It sees two keys. The joint Q/K divisor belongs to one token and head, while the next divisor belongs to a row of two raw scores. Only then does the head multiply those scores by s × ln(1 + e), about 1.3133s. At row zero the multiplier is exactly s. The zero-based causal row n and the ND coordinate used for rotation can vary independently.",
        "In the pseudocode X is a sequence of row vectors. RMS(Z, ε) divides each row by √(mean(Z²) + ε). Linear denotes a learned projection.",
      ],
      closingParagraphs: [
        "Centi uses the attention normalization sites of Milli v1, mask 12290 from Part 2. Bit 4096 gives Q and K their joint divisor, bit 8192 normalizes the visible score row before SSMax, and bit 2 normalizes the output projection before the residual gain. Centi takes raw dot products into the score RMS with ε = 10⁻⁵. The Milli v1 reference used ε = 10⁻⁸ there. The earlier Part 2 sweep divided the dot products by the square root of the head width first. Global positions use the same ordinal for every band.",
      ],
      sources: [{ label: "Part 2, attention mask 12290", href: "../../notes/capri-milli-attention-normalization-order/" }, { label: "Shared Milli v1 block and row readout", href: block }],
    },
    {
      title: "What happens between the first and last block?",
      paragraphs: [
        "Suppose we store four blocks numbered 0 through 3 and ask for two turns. The first three evaluations are 0 → 1 → 2. What does the fourth evaluation receive? Block 1 reads the entire matrix that block 2 just produced. Block 2 acts on those rows again, then block 3 finishes the call. The six evaluations are 0 → 1 → 2 → 1 → 2 → 3.",
        "Each arrow carries one matrix X with T rows and FFN_DIM columns. Each row keeps its position. A repeated visit to block 1 uses block 1’s own weights, so both visits contribute to the gradient of the same parameters. The default is one turn. At depth one the only visit is 0. At depth two the visits are 0 → 1 for any turn count. With B ≥ 3 stored blocks and P turns, a row crosses one block at each end and B − 2 per turn, for E = 2 + P(B − 2) evaluations. Each evaluation makes two residual writes, so training scales each write by γ = 1/√(2E). The six visits above give γ = 1/√12. Inference keeps that checkpoint value even if you choose a different number of turns.",
        "Now move to the next tile. The stack has finished. We normalize its last local row and append that one vector to the global prefix. The first prediction of the next tile can attend to it. Inside a stack call every turn kept all T rows. At the tile boundary only the completed tile’s last row enters the global stream.",
      ],
      sources: [{ label: "Middle-block schedule and one-turn equivalence in Lean", href: stack }],
    },
    {
      title: "How did feedback work in the original planner?",
      paragraphs: [
        "In the 16-by-8 example the regional stream starts with a source marker, two source summaries, a source-end marker, the delimited instruction and a target-start marker. Each summary reads all 192 local slots and then one summary token. Its local coordinates restart at the tile origin. The tile itself has a coordinate in the regional grid. Text and delimiters use the line (−1, offset, 0, 0).",
        "Centi inherits the encoder’s summary normalization from Capri’s ND tile representation. For the left tile it adds the normalized SUMMARY state to Erow(PAST_PATCH). To draw the right tile it adds the raw regional NEXT state to Erow(DRAW_LATENT).",
      ],
      closingParagraphs: [
        "The tile extent along each axis is rounded up when partitioning the image. Pad slots stay visible to the local encoder and enter the prefix of later slots. They contribute zero supervised terms and disappear when the host joins and crops the user image. During teacher forcing every earlier true tile is encoded with the current weights. During generation the regional history receives the tile actually emitted.",
        "For the historical isolated fixed-image task the training loss is the sum of the real channel losses divided by batch size × height × width × 3. Uniform RGB logits cost ln 256 per channel. The source image, instruction and forced image-end marker supply context.",
      ],
      sources: [{ label: "Local positions, block summaries and next-cell logits", href: calls }, { label: "Image-only objective and gradient", href: imageTraining }],
    },
    {
      title: "How did the original mixed-reply grammar choose text?",
      paragraphs: [
        "If every target is an edited image, the caller can append the image-start marker. For a mixed answer the conditioning stops after the instruction-end marker. The final hidden row h at the next symbol position scores two normalized table rows, one for text and one for an image. The same decision receives a target during training.",
        "Which side of the dot product gets normalized? Part 1 chose mask 675 with bit 64 off and normalized tied embedding rows. The score for candidate i is h · Erow(i). Doubling h therefore doubles every score before softmax. This rule applies to format choices, text, segment boundaries and RGB values.",
      ],
      closingParagraphs: [
        "Take a one-character answer followed by a one-pixel image. At uniform scores its total loss is ln 2 + 2 ln(A + 1) + 3 ln 256 + 2 ln 3. Read the terms from left to right: opening text, emitting and closing it, drawing three channels, then the two choices at segment boundaries. The formal mixed objective sums all decisions in one reply and averages these totals across examples. MaskEdit supplies image targets. Learning the other paths requires examples that take them.",
        "The RGB and control calls share weights. The fixed-image generator can use axial YaRN when extents grow, with interpolation by the band's own axis and a gain based on grid-volume stretch. The mixed-reply generator currently uses the training weight view for its segments.",
      ],
      sources: [{ label: "Part 1, steps 7–8 and mask 675", href: "../../notes/normalization-order-and-residual-scaling-matter/" }, { label: "Mixed-reply objective and uniform-score proof", href: replyLoss }, { label: "Greedy generation and its stopping rule", href: replyGeneration }],
    },
    {
      title: "Which arithmetic does the GPU use?",
      paragraphs: [
        "Follow one row through Up. Keep its input X and master matrix W in FP32. Round temporary operands to BF16 for XW, accumulate in FP32 and pass the FP32 output to SiLU. The native backward products use TF32-capable FP32 matrix operations on the upstream gradient, the saved input and the master weights. TF32 is an execution mode for a product. The gradients and checkpoint remain FP32 arrays.",
      ],
      table: {
        caption: "Centi arithmetic on the Blackwell GPU",
        headings: ["Operation", "Forward or storage", "Backward or update"],
        rows: [
          ["Q/K/V/O, FFN Up/Down, candidate-row classifier", "BF16 operands, FP32 accumulation and output. Gather the allowed normalized table rows before projection.", "TF32 GEMMs for dX = dY Wᵀ and dW = Xᵀ dY, FP32 accumulation and output. Use strict FP32 GEMM when TF32 is unavailable."],
          ["Rotated QKᵀ and attention weights × V", "Strict FP32 products and reductions, including causal rows.", "Strict FP32 for both score and value gradients."],
          ["RMSNorm, joint Q/K divisor, LeRoPE and SSMax", "Strict FP32 squares, means, reciprocal roots, frequencies, sin/cos and natural log.", "Strict FP32 normalization derivatives, gain and shared frequency reductions."],
          ["Softmax, loss, SiLU and residual additions", "Strict FP32. Subtract the visible maximum for softmax or log-sum-exp.", "FP32 adjoints, including residual paths and gradients accumulated across tile calls."],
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
          ["Embedding, tile summary, attention write, activated Up, Down", "εrms = 10⁻⁵", "√(row mean square + εrms). Each classifier reads its raw final hidden row."],
          ["Q/K within a head", "εrms = 10⁻⁵", "One divisor from the 128 squared Q and K components."],
          ["Raw visible score row", "εrms = 10⁻⁵", "RMS denominator before s × ln(n + e)."],
          ["AdamW", "β₁ = 0.9, β₂ = 0.98, εadam = 10⁻⁸", "Bias-corrected denominator √v̂ + εadam."],
          ["Decoupled decay and clipping", "λ = 0.1 for the tied table, projection matrices and SSMax head gains. λδ = 0 for LeRoPE offsets.", "Clip the L2 norm of the 32 shared frequency gradients to 1 after accumulation."],
          ["WSD schedule", "Peak η is a run parameter (--lr). The best value remains open. B counts optimizer updates.", "Linear warmup for 1% of B (at least one update), hold at peak through B − floor(B/10), then cosine decay over the final 10%. Phase lengths round down."],
        ],
      },
      closingParagraphs: [
        "With a budget of 1,000 updates, step 1 uses one tenth of the peak and step 10 reaches it. Step 900 still uses the full peak. Step 950 uses half and step 1,000 reaches zero. The native trainer saves the peak with the optimizer state. Its CLI default of 0.001 comes from the pilot.",
        "A concrete first check is possible before fitting a single image. Set the checkpoint to zero and send one pixel through teacher forcing. Its three target channels each contribute ln 256. Then ask the mixed-reply model to choose a format. Its very first prediction contributes ln 2. Those two numbers test which rows of the shared table actually entered each softmax.",
      ],
      sources: [{ label: "Capri AdamW groups, clipping and update", href: optimizer }, { label: "Centi AdamW profile and one-based WSD schedule", href: centiTraining }],
    },
  ],
};
