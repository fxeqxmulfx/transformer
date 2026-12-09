import { describe, expect, it } from "vitest";
import {
  coverCounts,
  digitGrid,
  freshPixels,
  grid,
  padded,
  predictionCounts,
  snake,
  tileCell,
  tileOffset,
  tilePixel,
  tilePixels,
  toyDistinctTiles,
  toyGrid,
  toyPadded,
  toyPicture,
  toySide,
} from "./two-pass-tiles.ts";

describe("two-pass tiles", () => {
  it("pads a 128-pixel digit to 129 and cuts 16 × 16 tiles (Lean grid_digit)", () => {
    expect([grid(128), padded(128), digitGrid]).toEqual([16, 129, 16]);
    expect([grid(24), padded(24), toyGrid]).toEqual([3, 25, 3]);
  });

  it("reads rows and tiles in a snake", () => {
    expect([0, 1, 2].map((i) => snake(1, 3, i))).toEqual([2, 1, 0]);
    expect([0, 1, 2, 3, 4, 5].map((j) => tileCell(3, j))).toEqual([
      { y: 0, x: 0 }, { y: 0, x: 1 }, { y: 0, x: 2 }, { y: 1, x: 2 }, { y: 1, x: 1 }, { y: 1, x: 0 },
    ]);
    expect([0, 8, 9, 17, 80].map(tileOffset)).toEqual([
      { y: 0, x: 0 }, { y: 0, x: 8 }, { y: 1, x: 8 }, { y: 1, x: 0 }, { y: 8, x: 8 },
    ]);
  });

  it("puts the 81 pixels of a tile at 81 different places", () => {
    for (let j = 0; j < 9; j++) {
      const places = new Set(Array.from({ length: tilePixels }, (_, k) => JSON.stringify(tilePixel(3, j, k))));
      expect(places.size).toBe(tilePixels);
    }
  });

  it("makes every padded pixel fresh exactly once (Lean card_fresh)", () => {
    for (let n = 1; n <= 16; n++) expect(predictionCounts(n).fresh).toBe((8 * n + 1) ** 2);
    expect(predictionCounts(16)).toEqual({ total: 20_736, fresh: 16_641, repeated: 4_095 });
    expect(predictionCounts(3)).toEqual({ total: 729, fresh: 625, repeated: 104 });
    expect(freshPixels(3)[0].every(Boolean)).toBe(true);
  });

  it("covers inner edge places twice and inner corners four times", () => {
    const counts = coverCounts(3, 9);
    expect(counts[0][0]).toBe(1);
    expect(counts[0][8]).toBe(2);
    expect(counts[8][8]).toBe(4);
    expect(counts.flat().reduce((a, b) => a + b, 0)).toBe(729);
  });

  it("pads the toy by repeating its last row and column", () => {
    expect(toySide).toBe(24);
    expect(toyPadded[24]).toEqual(toyPadded[23]);
    expect(toyPadded.map((row) => row[24])).toEqual(toyPadded.map((row) => row[23]));
    expect(toyPicture.flat().some((v) => v === 0)).toBe(true);
    expect(toyDistinctTiles()).toBeLessThan(9);
  });
});
