import { describe, expect, it } from "vitest";
import source from "../../../capri_milli_v2/capri_milli_v2.cu?raw";
import { capriMilliV2 } from "./capri-milli-v2.ts";

const lines = (text: string) => text.split("\n").filter((line) => line.trim() !== "");

describe("Capri-Milli v2 article, CUDA program", () => {
  it("shows every line of the CUDA program once, in the order of the file", () => {
    const pieces = capriMilliV2.sections.flatMap(({ listing }) => (listing?.label.startsWith("capri_milli_v2.cu") ? [listing] : []));
    expect(pieces).toHaveLength(13);
    expect(pieces.flatMap((piece) => lines(piece.text))).toEqual(lines(source));
  });

  it("labels each piece with its lines in the file", () => {
    const file = source.split("\n");
    for (const section of capriMilliV2.sections) {
      const match = section.listing?.label.match(/^capri_milli_v2\.cu, lines (\d+)–(\d+)$/);
      if (!section.listing || !match) continue;
      expect(file.slice(Number(match[1]) - 1, Number(match[2])).join("\n")).toBe(section.listing.text);
    }
  });
});
