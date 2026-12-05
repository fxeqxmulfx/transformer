import { combinedInputNorm, downOutputNorm, ffnInputNorm, finalStateNorm, postAdditionNorm } from "../mask-settings.ts";

const width = 32

const classCount = 97

const format = new Intl.NumberFormat("en")

const blockLayouts = [
  { name: "Pre-Norm", bits: ffnInputNorm },
  { name: "Post-Norm", bits: postAdditionNorm },
  { name: "Peri-Norm", bits: ffnInputNorm | downOutputNorm },
] as const

const stackNorms = [
  { name: "Block", bits: 0 },
  { name: "+ final", bits: finalStateNorm },
  { name: "+ input + final", bits: combinedInputNorm | finalStateNorm },
] as const

export { width, classCount, format, blockLayouts, stackNorms };
