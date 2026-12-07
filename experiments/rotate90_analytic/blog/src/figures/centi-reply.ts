const stages = {
  intro: "Read the opening text",
  source: "Encode the two source tiles",
  first: "Recognize the left digit",
  operator: "Inspect the generated plus sign",
  second: "Recognize the right digit",
  prompt: "Read the instruction",
  sum: "Add the readings and write the sum",
  reduce: "Divide and keep the remainder",
  left: "Draw the red tile",
  right: "Draw the white tile with the left tile in context",
  raster: "Draw the remainder as an image",
  caption: "Write the closing text",
  finish: "Close the reply",
} as const;

type Stage = keyof typeof stages;
export const replyStages = {
  image: ["source", "prompt", "left", "right", "finish"],
  mixed: ["intro", "first", "operator", "second", "prompt", "sum", "reduce", "raster", "caption", "finish"],
} as const satisfies Record<string, readonly Stage[]>;

export type ReplyKind = keyof typeof replyStages;
export const framesPerStage = 24;
export const frameMilliseconds = 100;
export const moduli = [...Array.from({ length: 16 }, (_, i) => i + 1), 97];

// Predictions from two independent W64, epoch-30 digit-predict calls on HSF 4 sample 00000.
export const readings = [7, 8] as const;
export const sum = readings[0] + readings[1];
const panelSide = 128;
const tileSide = 8;
const width = 3 * panelSide;
export const mixedRaster = {
  width, height: panelSide, columns: width / tileSide, rows: panelSide / tileSide,
};

export function replyFrame(kind: ReplyKind, frame: number) {
  const sequence: readonly Stage[] = replyStages[kind];
  const index = Math.floor(frame / framesPerStage);
  const stage = sequence[index];
  return {
    index, stage, title: stages[stage], count: sequence.length,
    progress(id: Stage) {
      const position = sequence.indexOf(id);
      if (position < 0) return 0;
      // Hold each finished segment for the last few frames so it can be read.
      return Math.max(0, Math.min(1, (frame - position * framesPerStage) / (framesPerStage - 6)));
    },
  };
}

// Reveal all even squares, then all odd squares, in row-major order within each color.
function checkerboardCells(columns: number, rows: number): string[] {
  const cells: string[] = [];
  for (let color = 0; color < 2; color++) {
    for (let y = 0; y < rows; y++) {
      for (let x = (y + color) % 2; x < columns; x += 2) {
        cells.push(`M${x} ${y}h1v1h-1z`);
      }
    }
  }
  return cells;
}

export const localCells = Array.from({ length: tileSide * tileSide }, (_, i) => {
  const y = Math.floor(i / tileSide);
  const column = i % tileSide;
  const x = y % 2 === 0 ? column : tileSide - 1 - column;
  return `M${x} ${y}h1v1h-1z`;
});
export const imageCells = checkerboardCells(mixedRaster.columns, mixedRaster.rows);

// Each row encodes five pixels, most significant bit on the left.
const numerals = [
  [14, 17, 19, 21, 25, 17, 14], [4, 12, 4, 4, 4, 4, 14],
  [14, 17, 1, 2, 4, 8, 31], [30, 1, 1, 14, 1, 1, 30],
  [2, 6, 10, 18, 31, 2, 2], [31, 16, 16, 30, 1, 1, 30],
  [14, 16, 16, 30, 17, 17, 14], [31, 1, 2, 4, 8, 8, 8],
  [14, 17, 17, 14, 17, 17, 14], [14, 17, 17, 15, 1, 1, 14],
];

export function renderRemainder(value: number): string {
  const canvas = document.createElement("canvas");
  canvas.width = mixedRaster.width;
  canvas.height = mixedRaster.height;
  const ctx = canvas.getContext("2d")!;
  ctx.fillStyle = "white";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "#182528";
  const digits = String(value);
  const scale = 12;
  const left = (canvas.width - (digits.length * 6 - 1) * scale) / 2;
  for (let i = 0; i < digits.length; i++) {
    numerals[Number(digits[i])].forEach((row, y) => {
      for (let x = 0; x < 5; x++) {
        if (row & (16 >> x)) ctx.fillRect(left + (6 * i + x) * scale, 22 + y * scale, scale, scale);
      }
    });
  }
  return canvas.toDataURL("image/png");
}
