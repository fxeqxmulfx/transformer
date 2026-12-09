// The two stream orders of the two-pass SD19 digit task under --both-orders
// (capri_centi_image_recognize/two_pass_model.cpp, Layout; Lean: CapriCenti.TwoPass.slots).
// Recognition: IMAGE, the 256 tile rows, END_IMAGE, then TEXT, the digit and END_TEXT.
// Drawing: TEXT, the digit and END_TEXT, then IMAGE, the 256 tile rows and END_IMAGE.

export type DigitOrder = "recognize" | "draw";

export type StreamPart = "marker" | "picture" | "text";

export interface StreamToken {
  readonly label: string;
  readonly part: StreamPart;
}

const streams: Readonly<Record<DigitOrder, readonly StreamToken[]>> = {
  recognize: [
    { label: "IMAGE", part: "marker" },
    { label: "256 tile rows", part: "picture" },
    { label: "END_IMAGE", part: "marker" },
    { label: "TEXT", part: "marker" },
    { label: "digit", part: "text" },
    { label: "END_TEXT", part: "marker" },
  ],
  draw: [
    { label: "TEXT", part: "marker" },
    { label: "digit", part: "text" },
    { label: "END_TEXT", part: "marker" },
    { label: "IMAGE", part: "marker" },
    { label: "256 tile rows", part: "picture" },
    { label: "END_IMAGE", part: "marker" },
  ],
};

export function digitStream(order: DigitOrder): readonly StreamToken[] {
  return streams[order];
}

export function streamLength(order: DigitOrder): number {
  return streams[order].length;
}

/** True when the picture comes before the digit, so the digit is named after seeing the picture. */
export function pictureBeforeDigit(order: DigitOrder): boolean {
  const tokens = streams[order];
  return tokens.findIndex((token) => token.part === "picture") < tokens.findIndex((token) => token.part === "text");
}

/** The step counts revealed tokens, from 0 to the length of the chosen stream. */
export function clampDigitStep(step: number, order: DigitOrder): number {
  if (!Number.isFinite(step)) return 0;
  return Math.min(streamLength(order), Math.max(0, Math.round(step)));
}
