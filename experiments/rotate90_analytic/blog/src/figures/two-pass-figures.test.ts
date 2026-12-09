import { describe, expect, it } from "vitest";
import { canvasState, drawFrames, encodedTiles } from "./draw-steps.ts";
import { pixelPlace, placeFrames, tileRowPlace, tokenPlaces } from "./row-places.ts";
import { coverSummary, tileCutFrames } from "./tile-cut.ts";
import { mainStream, mainTarget, passFrames, seenByFork, slotLabel, tileRow } from "./two-passes.ts";

describe("the main stream", () => {
  it("holds T + 5 rows in either order (Lean slots_length)", () => {
    expect(mainStream("recognize").length).toBe(14);
    expect(mainStream("draw", 256, "digit").length).toBe(261);
  });

  it("puts tile j at row N + 1 + j (Lean slots_tile)", () => {
    for (const order of ["recognize", "draw"] as const)
      for (let j = 0; j < 9; j++) expect(mainStream(order)[tileRow(order, j)]).toEqual({ kind: "tile", tile: j });
    expect([tileRow("recognize", 4), tileRow("draw", 4)]).toEqual([5, 8]);
  });

  it("has the last tile row predict END_IMAGE and TEXT predict the digit (Lean slots_endImage, slots_text)", () => {
    for (const order of ["recognize", "draw"] as const) {
      const stream = mainStream(order);
      expect(mainTarget(stream, tileRow(order, 8))).toBe("END_IMAGE");
      expect(mainTarget(stream, stream.findIndex((s) => slotLabel(s) === "TEXT"))).toBe("7");
    }
    expect(mainTarget(mainStream("recognize"), 0)).toBe("pixel 0 of T0");
    expect(mainTarget(mainStream("recognize"), 13)).toBeUndefined();
  });

  it("lets fork 4 see only the rows before its tile", () => {
    const fork = passFrames.find((f) => f.kind === "fork" && f.order === "recognize")!;
    expect(Array.from({ length: 14 }, (_, t) => seenByFork(fork, t)).filter(Boolean).length).toBe(5);
    expect(seenByFork(fork, 5)).toBe(false);
  });
});

describe("row places", () => {
  it("puts pixels past IMAGE and tile rows at their last pixel", () => {
    expect(pixelPlace("recognize", 0, 0)).toEqual({ row: 1, column: 1 });
    expect(pixelPlace("draw", 0, 0)).toEqual({ row: 4, column: 4 });
    expect(tileRowPlace("recognize", 0)).toEqual({ row: 9, column: 9 });
    expect(tileRowPlace("recognize", 255)).toEqual({ row: 129, column: 9 });
    expect(tokenPlaces("recognize").map((t) => t.place.row)).toEqual([0, 257, 258, 259, 260]);
    expect(tokenPlaces("draw").map((t) => t.place.row)).toEqual([0, 1, 2, 3, 260]);
    expect(placeFrames.length).toBe(7);
  });
});

describe("cutting and drawing", () => {
  it("counts repeats as tiles are read", () => {
    expect(tileCutFrames.length).toBe(10);
    expect(coverSummary(3, 1)).toEqual({ predictions: 81, fresh: 81, repeated: 0 });
    expect(coverSummary(3, 2)).toEqual({ predictions: 162, fresh: 153, repeated: 9 });
  });

  it("samples each place once and copies what earlier tiles drew", () => {
    const at = (kind: string, tile?: number) => drawFrames.find((f) => f.kind === kind && (tile === undefined || ("tile" in f && f.tile === tile)))!;
    expect(canvasState(at("prompt"))).toMatchObject({ sampled: 0, copied: 0 });
    expect(canvasState(at("seed", 1))).toMatchObject({ sampled: 81, copied: 1 });
    const fork = canvasState(at("fork", 1));
    expect(fork).toMatchObject({ sampled: 153, copied: 9 });
    expect(fork.states.flat().filter((s) => s === "copied").length).toBe(8);
    expect(canvasState(at("through", 8))).toMatchObject({ sampled: 625, copied: 104 });
    expect([encodedTiles(at("fork", 1)), encodedTiles(at("encode", 1)), encodedTiles(at("end"))]).toEqual([1, 2, 9]);
  });
});
