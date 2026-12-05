
const modulus = 97

const windowSize = 7

const numerators = Array.from({ length: modulus }, (_, index) => index)

const denominators = numerators.slice(1)

const inverses = [0, ...denominators.map((b) => denominators.find((i) => (b * i) % modulus === 1)!)]

function quotient(a: number, b: number) {
  return (a * inverses[b]) % modulus;
}

function windowAround(values: readonly number[], value: number) {
  const first = Math.min(Math.max(0, value - values[0] - Math.floor(windowSize / 2)), values.length - windowSize);
  return values.slice(first, first + windowSize);
}

const rowTicks = [0, 24, 48, 72, 96]

const columnTicks = [1, 24, 48, 72, 96]

const traces = [49, 1].map((q) => ({
  q,
  rows: denominators.map((b) => (b * q) % modulus),
}))

export { numerators, denominators, quotient, windowAround, rowTicks, columnTicks, traces };
