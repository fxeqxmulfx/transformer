import type { Article } from "./articles.ts";
import stream from "../../../../src/Transformer/CapriCenti/Stream.lean?url&no-inline";
import kvCache from "../../../../src/Transformer/CapriCenti/KVCache.lean?url&no-inline";
import raster from "../../../../src/Transformer/CapriCenti/Raster.lean?url&no-inline";
import digitRecognition from "../../../../src/Transformer/CapriCenti/DigitRecognition.lean?url&no-inline";
import dataset from "../../../capri_centi_image_recognize/README.md?url&no-inline";

export const capriCentiExplained: Article = {
  id: "capri-centi-explained",
  title: "Capri-Centi, one tile at a time",
  lead: "A handwritten 7 is 16,384 numbers, and the model reads them as 256 tiles. What must each tile know about its place, and what does the model keep once a tile is finished?",
  topic: "methods",
  createdAt: "2026-12-07T23:10:00Z",
  updatedAt: "2026-12-07T23:10:00Z",
  minutes: 20,
  sections: [
    {
      title: "TL;DR",
      paragraphs: [
        "Capri-Centi reads a 128 × 128 bitmap as 16 × 16 tiles of 8 × 8 pixels. Each tile becomes one summary row. Together with four marker and text rows, the 256 summaries form one sequence, and a shared stack of four blocks reads it. The answer is the digit whose row scores highest against the raw last row. The final width-64 checkpoint has 148,952 parameters. It reads 99.67% of the writer-held-out validation split and 98.49% of the HSF 4 test partition. HSF 4 also informed the choice of width and length, so that last number is a search-informed estimate. Positions use two-axis rotary angles. The image-editing path is shown below as it behaves now; its image quality has not been measured yet.",
      ],
      sources: [
        { label: "Follow one digit through the model", href: "#digit-recognition" },
        { label: "Measurement log and earlier size comparisons", href: "../../notes/capri-centi/" },
      ],
    },
    {
      title: "Where does a pixel's place come from?",
      paragraphs: [
        "Take a 128 × 128 bitmap of a handwritten 7. It has 16,384 pixels. Each one is ink or paper, and the model has to read them and answer with one character. Before reading on, try this: if the pixels arrive one after another in a line, what must the model know about each pixel besides its colour?",
        "Its place. A transformer does not know where a token sits unless we tell it. Attention by itself treats its input as a set. So every pixel needs a position, and the trick of this article is to encode positions as rotations. Then two pixels can know how far apart they are without knowing where they sit on the page.",
        "Keep one line of pixels in mind. Ink at column 40 and ink at column 43 are three steps apart. Move both of them ten columns to the right and that gap is still three. A rule that only sees the gap has this shift invariance for free, and that is the property the rest of the article builds on.",
        "For the sake of simplicity we will first rotate a single pair of numbers, then add the second axis, then the bands. The model does all of these at once, and its exact scaling and normalization are in the measurement log of the earlier article.",
      ],
    },
    {
      title: "One pair turns",
      paragraphs: [
        "Give a query and a key two numbers each. Read them as arrows in a plane. The attention score is their dot product, which is large when the arrows point the same way. Now let the query turn by an angle that grows with its position, and let the key turn by an angle that grows with its own position. What does the score depend on?",
        "Turning both arrows by the same angle changes neither the angle between them nor their dot product. So only the difference of the two turns reaches the score. With the same contents, a query at position 2 and a key at position 9 score the same as a query at position 7 and a key at position 14. The gap is 7 in both cases.",
        "Written as one line, the dot product of the rotated query at position s and the rotated key at position t equals the dot product of the unrotated query with the key turned by t minus s. Read it as: the score is a function of the gap, and nothing else.",
        "Before reading on, try this. Move both arrows forward by five positions. Does the score change? The answer is no, because the gap stayed at seven. Only the gap reaches the score.",
      ],
      sources: [{ label: "Typed stream and angles in Lean", href: stream }],
    },
    {
      title: "Many bands, one scale each",
      paragraphs: [
        "A real head has many pairs, not one. Each pair turns at its own frequency. Take the 16 channels of one head in the digit model. They form 8 pairs, which we call bands. The base frequencies follow the formula 10000 to the power minus 2m over d_h. With d_h = 16 they start at 1 and fall to about 0.003 for the last band.",
        "Turn each frequency into a wavelength by 2π over the frequency. Band 0 completes a turn every 6.3 positions. The last band needs about 2,000 positions for one turn. Between those two ends the wavelengths span a range of roughly 300 to one. That spread is why one head can tell a neighbouring stroke from a stroke far away.",
        "The model learns one more thing. Each band has a learned offset δ, and the band's frequency is its base frequency times e to the power δ. At initialization every δ is zero, so training starts from ordinary rotary positions. A frequency that doubles needs δ to grow by ln 2, and that is the step the model learns to take when a band should be faster.",
        "The offsets are a single vector for the whole model, shared by all blocks and heads. That gives the model a few numbers to adjust, rather than one set of frequencies per head.",
      ],
      sources: [{ label: "Rotary angles and the shared offset vector in model.cpp", href: dataset }],
    },
    {
      title: "Two axes: a patch grid",
      paragraphs: [
        "An image is a grid of tiles, so a position has two coordinates, a row y and a column x. The simplest extension gives each band one axis. Even bands turn with y, and odd bands turn with x. Bands 2k and 2k + 1 share one base frequency, so each frequency appears once on each axis.",
        "Now look at the score. A head with this layout gives a score that is a sum of two parts: a function of the row gap and a function of the column gap. No term mixes the two. Before reading on, try this: can the score prefer a diagonal neighbour, a gap of one row and one column, more than the sum of its row preference and its column preference? The answer is no. Within a head the score is exactly that sum.",
        "This is a simplification. Capri-Centi then scales each whole row of scores by one number that does not depend on the gap. The sum survives that scaling. The softmax that follows is not additive, so the model can still combine the two axes in its weights, just not inside one score.",
      ],
    },
    {
      title: "From a line to a plane",
      paragraphs: [
        "A text sequence is a line: one token after another. An image is a plane of tiles. The typed stream has to hold both, and it does so with one rule. Text and control rows put their causal index on both axes, so they sit on the diagonal of the plane. An opening IMAGE row at index r sets an origin N = r + 1. Summary cell (g_y, g_x) of the picture then sits at (N + g_y, N + g_x).",
        "Here is a concrete case. IMAGE is row 99, so the origin is 100. A two-by-three grid puts its six summaries at (100, 100), (100, 102), (101, 101), (100, 101), (101, 100) and (101, 102). END_IMAGE takes row 106 and sits back on the diagonal at (106, 106). A text token after it sits at (107, 107).",
        "Before reading on, try to answer: how far is that text token from the first summary, at (100, 100)? It is seven on each axis, so the same text token sees each summary at a different two-axis offset. The picture is visible from the diagonal because its layout is written into the offsets.",
      ],
      sources: [{ label: "Typed stream and its rotary positions in Lean", href: stream }],
    },
    {
      title: "Which tile is read first?",
      paragraphs: [
        "The digit model reads its 256 tiles in reading order: left to right, then top to bottom. Its summaries therefore have a plain raster order. The image-editing path is different, because it has to draw tiles that depend on their neighbours. There the visit order is a checkerboard. The even squares come first, then the odd ones.",
        "Why the checkerboard? When an odd tile is drawn, its left, right, upper and lower neighbours are already on the canvas. Its border is fixed, and the tile only has to fill its interior. That gives the model a seam to continue, rather than a blank square to invent.",
        "Each visit has two facts that matter to the model. The first is the summary's grid cell, which sets its position on the plane. The second is the prefix length when the tile is entered, which becomes the origin of its own pixels. So the order does not move a summary, but it moves the pixels of that tile relative to every summary before it.",
        "Before reading on: in a two-by-three grid, if you change the visit order from checkerboard to raster, does the summary of cell (1, 0) move on the plane? It does not. Its cell fixes its position. What changes is its prefix length at entry, and with it the origin of its pixels.",
      ],
      centiFigure: "architecture",
      sources: [{ label: "Window geometry and fixed-border generation in Lean", href: raster }],
    },
    {
      title: "What one tile contains",
      paragraphs: [
        "Inside a tile the model reads 64 pixels, one after another. Each pixel is one choice from a table of 256 rows. Black selects row 0 and white selects row 255, because the bitmaps only hold those two values. Each pixel's row then carries a rotary position: its place inside the tile, offset by where the tile starts in the prefix.",
        "After the 64 pixels comes one learned SUMMARY token. Within the tile, the block stack lets the SUMMARY row read all 64 pixels, and the SUMMARY row is the only one that leaves the tile. Its 64 numbers, normalized, become one row of the regional sequence.",
        "That is a bottleneck on purpose. The stack never sends a tile's 64 pixel rows to the page-level attention. Each tile contributes exactly one row, so the page-level sequence has 256 summary rows regardless of what the tile contains.",
      ],
    },
    {
      title: "Follow one digit through the model",
      paragraphs: [
        "Here is one recorded recognition, for sample 00000 of the HSF 4 partition. The outline marks a bend in the pen stroke in the seventh row of tiles and the tenth column. Step through the stages and watch the bend become one row, and that row become a score for each digit.",
        "The sequence has 260 rows: a SRC marker, the 256 summaries, a /SRC marker, a TEXT marker, and the NEXT row last. After the same blocks run over the whole sequence, the NEXT row is the only one that answers. Its raw values are dotted with each of the ten normalized digit rows.",
      ],
      centiFigure: "digit-trace",
      closingParagraphs: [
        "The winner is seven, at 38.11. The runner-up is nine, at 27.89. Those are the raw scores of this checkpoint on this sample, so the picture shows one example, not an average.",
      ],
      sources: [{ label: "Causal KV cache and the two cursors in Lean", href: kvCache }, { label: "Digit logits and loss in Lean", href: digitRecognition }],
    },
    {
      title: "What does the cache keep?",
      paragraphs: [
        "Suppose the global sequence already has 100 rows. To read one more row, the new query needs every visible key. But those first 100 rows cannot change in causal attention. So at each step we can keep their keys and values, and project only the rows we append. That store is the key-value cache.",
        "There is one detail to keep. The cache stores each key already rotated by its own position. The rotation of a key never depends on later rows, so it is final when the row is written. The query is the only thing that is rotated at read time, and the score still depends only on the gap.",
        "Before reading on, try this: when the sequence grows from five rows to six, how many keys must be rotated again? None. Only the new key and the new query are rotated.",
      ],
      sources: [{ label: "Incremental attention and the two cache cursors in Lean", href: kvCache }],
    },
    {
      title: "Why is ten equal scores the number to beat?",
      paragraphs: [
        "If the model has no idea, it gives every digit the same score, and the cross-entropy loss charges the negative natural log of the probability it gave the true digit. Ten equal scores cost ln 10, about 2.303 nats per image. Any useful model should beat that number on examples it has not seen.",
        "The training objective is only that cost, averaged over images. So the loss curve shows how far the model is above the ten-way guess, and how fast it moves away from it.",
      ],
      sources: [{ label: "SD19 experiment, run commands and profile definitions", href: dataset }],
    },
    {
      title: "How well does it read?",
      paragraphs: [
        "The data come from NIST Special Database 19. Each example is a native 128 × 128 bitmap with one digit label. There is no resizing and no augmentation. Validation holds out whole writers, so a writer's sevens never appear in both the training and validation sets. HSF 4 is a separate official partition, used here as the test set.",
      ],
      table: {
        caption: "The three splits, each image counted once",
        headings: ["Split", "Images", "Use"],
        rows: [
          ["Training", "275,446", "Remaining writers in HSF 0, 1, 2, 3, 6 and 7. One visit per epoch."],
          ["Validation", "68,861", "Whole writers held out from the same six partitions."],
          ["HSF 4", "58,646", "Separate test partition, different writer population."],
        ],
      },
      centiFigure: "learning-curve",
      closingParagraphs: [
        "The final checkpoint has 148,952 parameters, of which 132,248 are read by the digit path, because the path uses only 18 of the 279 embedding rows. It finished at 99.67% on validation and 98.49% on HSF 4. That is 57,758 of 58,646 HSF 4 digits correct, leaving 888 errors. A score of 99% on this set would allow 586 errors, so 302 more digits must be read correctly.",
        "A caveat, stated plainly. The width and the training length were chosen partly by watching HSF 4 scores, while the learning-rate comparisons used validation. HSF 4 gave no gradients, but its readings still informed the choice. So 98.49% is a fair estimate of this recipe, not a clean held-out number. Validation is the cleaner comparison.",
      ],
    },
    {
      title: "Two tiles, one edit",
      paragraphs: [
        "The image-editing path uses the same pieces in a different order. Here the source is two square tiles, blue on the left and white on the right. The instruction asks for the blue tile to become red, and the answer is a drawn picture. The colours below illustrate the requested edit. They are a hypothetical example of how the RGB decoder reads and writes, and they are not a measured result.",
      ],
      centiFigure: "image-reply",
      closingParagraphs: [
        "Read the input in order. IMAGE opens the two-tile source, then the closing marker follows the second tile. TEXT opens the instruction. A second IMAGE opens the drawing, which uses the same raster as the source. The left tile's final local row enters the stream before the right tile is drawn, so the drawing can depend on what the source looked like.",
        "The output of this path is not yet measured for image quality. Whether a stroke continues naturally across a seam is an open question, not a result.",
      ],
      sources: [{ label: "Window geometry and fixed-border generation in Lean", href: raster }],
    },
    {
      title: "What the model still cannot tell us",
      paragraphs: [
        "Look back at the seven. The model never sees the whole page in one step. What it knows about the stroke at tile (7, 10) is one row of 64 numbers, after the tile's pixels have been compressed into a single summary. Then the page-level stack decides which of those summaries matter.",
        "That raises a question worth taking with you. Is one row per tile enough for the stroke to survive the compression? The digit numbers suggest that one row is enough to read a digit. The editing numbers are not in yet, and they will show how much of the stroke survives when the model has to draw it back.",
      ],
    },
  ],
};
