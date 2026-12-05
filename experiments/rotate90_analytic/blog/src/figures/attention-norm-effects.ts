import type { AttentionNormDepth } from "../core.ts";
import { sweepDepths } from "../mask-settings.ts";

const depths = ["all", ...sweepDepths] as const

const sites = ["4 · Residual sum", "32 · Skip branch", "256 · Output after depth gain"] as const

const axisTicks = ["−16", "−12", "−8", "−4", "0"]

const axisRange = 16

const count = new Intl.NumberFormat("en")

const effects = {
  all: { peakChange: [-9.88, -9.79, -9.21], perfectOff: 196, pairs: 10_368 },
  32: { peakChange: [-14.42, -14.37, -12.68], perfectOff: 125, pairs: 3_456 },
  64: { peakChange: [-10.10, -9.89, -10.27], perfectOff: 66, pairs: 3_456 },
  128: { peakChange: [-5.13, -5.10, -4.69], perfectOff: 5, pairs: 3_456 },
} as const satisfies Record<AttentionNormDepth, {
  peakChange: readonly [number, number, number];
  perfectOff: number;
  pairs: number;
}>

export { depths, sites, axisTicks, axisRange, count, effects };
