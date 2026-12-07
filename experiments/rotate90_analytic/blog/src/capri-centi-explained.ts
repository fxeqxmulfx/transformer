import type { Article } from "./articles.ts";
import stream from "../../../../src/Transformer/CapriCenti/Stream.lean?url&no-inline";
import digitRecognition from "../../../../src/Transformer/CapriCenti/DigitRecognition.lean?url&no-inline";
import dataset from "../../../capri_centi_image_recognize/README.md?url&no-inline";

export const capriCentiExplained: Article = {
  id: "capri-centi-explained",
  title: "Capri-Centi: read a digit, then draw one",
  lead: "The same weights must answer two questions about one handwritten 7. What digit is this? And, the other way round, draw me a 7. Both can be asked, but they need the picture and the name in opposite orders.",
  topic: "methods",
  createdAt: "2026-12-07T23:10:00Z",
  updatedAt: "2026-12-08T10:00:00Z",
  minutes: 12,
  sections: [
    {
      title: "TL;DR",
      paragraphs: [
        "Capri-Centi reads a 128 × 128 handwritten digit, and the same weights are trained to draw a digit that someone asks for by name. The two jobs need opposite stream orders. Reading needs the picture before the answer. Drawing needs the name before the picture. With --both-orders, each batch mixes the two orders, so one model is trained for both. The repository has no measured results for this training yet. This article explains the mechanism and says what will be measured.",
      ],
      sources: [{ label: "Digit logits and loss in Lean", href: digitRecognition }],
    },
    {
      title: "One picture, two questions",
      paragraphs: [
        "Here is a handwritten 7 on a 128 × 128 grid: 16,384 pixels, each one a grey level. Two questions can be asked about it. What digit is this? And the other way round: draw me a 7.",
        "Before reading on, try to answer: which of the two questions can a model answer by looking at the picture, and which one needs the name before the picture?",
        "The first question is recognition. The picture is the input and the name is the output. The second is drawing. The name is the input and the picture is the output. A single stream of tokens has to carry both, and the answer lands at a different place in each case.",
      ],
    },
    {
      title: "Recognition: the picture, then the name",
      paragraphs: [
        "A stream is a row of tokens that the model reads from left to right. In recognition order the row is IMAGE, the picture, END_IMAGE, TEXT and then the digit. The digit is the last token. When the model names it, every part of the picture is already in the stream before it.",
        "The picture takes 361 windows by default. We skip their geometry here. What matters for this article is that the picture comes in as a block of tokens, and the name is read only after the block closes.",
        "The digit is scored by a ten-way cross-entropy: the score of the true digit against the other nine. A model that guesses uniformly pays ln 10, about 2.30 nats.",
      ],
    },
    {
      title: "Drawing: the name, then the picture",
      paragraphs: [
        "Now reverse the question. The stream starts with TEXT, the digit, END_TEXT, and then comes IMAGE, the picture and END_IMAGE. When the model draws, the name is already there, and the picture is what it has to produce. It cannot look at a picture to decide what to draw, because the picture is not in the stream yet.",
        "The README puts the constraint in one sentence: a stream that reads the image before the digit can only recognize it. To draw a chosen digit, the digit has to come first.",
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
        "The obvious fix is two models, one for each order. The design in the README keeps one set of weights instead, and alternates the orders example by example. The even examples keep the recognition order. They add the byte losses of the picture, the five-way closure loss and the ten-way digit loss. The odd examples open with TEXT, the digit and END_TEXT. They add the byte and END_IMAGE losses of the picture, but no digit loss.",
        "Before reading on: why would an odd example have no digit loss? In its order the digit is an input, not an output. A loss on it would reward copying the input, and the number would fall without the model learning anything about pictures.",
        "Every image counts once, at the same weight. That is a choice about the objective, and it is the first place where the two orders could pull against each other.",
      ],
    },
    {
      title: "What naming first can save",
      paragraphs: [
        "There is a cost in the other direction too. If the digit comes first, the picture is cheaper to predict, because the model already knows what it is drawing. The README calls this saving label_gain: the nats per image that naming the digit first saves on the bytes and the END_IMAGE token.",
        "Under the true distribution, label_gain is the mutual information between picture and digit. It cannot exceed the entropy of the digit, about ln 10 nats. The bound says nothing about where a real run lands between zero and that ceiling.",
        "This is a simplification. The bound assumes the true distribution of the digits, and the training set only approximates it.",
      ],
    },
    {
      title: "Two sweeps, two norms",
      paragraphs: [
        "Mechanically, with --modality-norm, each batch takes one forward pass and then two backward sweeps. One sweep starts from the digit loss, and the other from the picture losses. Each gradient is divided by its own L2 norm over all parameters before the two are added and passed to AdamW.",
        "Why normalize? The picture costs far more nats than the digit. In the one-epoch prefix run, the last update cost 208.7 nats per example, of which 208.0 were byte loss on the picture and 0.68 the digit. Without scaling, the picture gradient would dominate the shared weights. With the division, the digit and the picture move those weights with equal strength.",
        "The digit gradient comes from the even examples. The image gradient comes from all of them. The training log reports both norms before scaling, as digit_grad_norm and image_grad_norm.",
      ],
    },
    {
      title: "What the code reports",
      paragraphs: [
        "A two-order run writes the numbers that matter for each order. They are listed below in the order the README names them.",
      ],
      table: {
        caption: "Logged values for the two orders",
        headings: ["Log field", "What it measures"],
        rows: [
          ["given_byte_loss", "Byte loss of the picture in the drawing examples, which open with the name."],
          ["given_end_image_ce", "Closure loss of the picture in the drawing examples."],
          ["label_gain", "Nats per image that naming the digit first saves on the bytes and END_IMAGE."],
          ["recognized_as_asked", "Drawings from digit-sample --given-digits that the same model names as asked."],
        ],
      },
      sources: [{ label: "Two-order training section of the README", href: dataset }],
    },
    {
      title: "What has been measured",
      paragraphs: [
        "Nothing for this training yet. The README describes the objective and the commands, but gives no numbers for the two-order model. Its digit-only results, 98.49% on HSF 4 after 30 epochs at width 64, are in the README's isolated-encoder section. That model was trained on digits alone, so it never saw a name-first example.",
      ],
    },
    {
      title: "What is still open",
      paragraphs: [
        "There are two questions the two-order run has to answer. Does training on drawing examples cost recognition accuracy? And does a model that has seen both orders draw a 7 that it then recognizes as a 7? The recognized_as_asked count answers the second. The first has no measurement in the repository yet.",
        "The README's one-epoch samples were blots and broken strokes, not numerals. So a count of recognized drawings does not show what the drawings look like. Looking at them is the next check.",
      ],
      sources: [{ label: "Digit logits and loss in Lean", href: digitRecognition }],
    },
  ],
};
