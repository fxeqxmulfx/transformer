export const digitSteps = [
  {
    label: "Bitmap",
    title: "Start with the whole page",
    detail: "The model keeps the original 128 × 128 pixels. The outline marks a bend in the pen stroke, in the seventh row of tiles and the tenth column.",
  },
  {
    label: "Tile",
    title: "Read one tile across, then down",
    detail: "Each pixel selects one embedding row. Black selects row 0 and white selects row 255. After the 64 pixels comes a learned SUMMARY token.",
  },
  {
    label: "SUMMARY",
    title: "Let one row read the stroke",
    detail: "In each of four blocks, attention mixes information from earlier rows and a feed-forward layer updates each row. SUMMARY comes last, so all 64 pixels can shape its 64 numbers. Adding the learned PAST embedding gives this tile its row in the regional call.",
  },
  {
    label: "NEXT",
    title: "Look again at the whole page",
    detail: "SRC opens the image and /SRC closes it. Between them sit 256 tile summaries in reading order. TEXT opens a one-character text answer. NEXT is the last of the 260 rows. After the same four blocks run again, that row scores digits 0 through 9.",
  },
  {
    label: "Digit",
    title: "Which digit fits the final row?",
    detail: "The raw NEXT row is dotted with each of the ten normalized digit embeddings. Seven has the largest score, 38.11. The runner-up is nine at 27.89.",
  },
] as const;

// Epoch-30 W64/H4/D4/F128 raw-summary checkpoint, SD19 by_class/37/hsf_4/hsf_4_00000.png.
// First eight coordinates of PAST + SUMMARY (zero-based tile y=6, x=9) and raw NEXT.
export const tileChannels = [-0.32, 0.21, -0.14, -0.63, 0.64, -0.73, 0.09, -0.97];
export const pageChannels = [-0.81, 0.40, 0.63, 1.31, 0.73, -0.76, 0.17, -0.22];
export const digitScores = [24.39, 25.51, 22.96, 24.83, 25.28, 20.41, 18.26, 38.11, 22.36, 27.89];
