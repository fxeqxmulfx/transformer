export function checkDivision97() {
  const p = 97;

  for (let a = 0; a < p; a += 1) {
    for (let b = 1; b < p; b += 1) {
      let solutions = 0;
      for (let q = 0; q < p; q += 1) {
        if ((b * q) % p === a) {
          solutions += 1;
        }
      }
      if (solutions !== 1) {
        return `For a = ${a} and b = ${b}, found ${solutions} solutions.`;
      }
    }
  }

  return "Each of the 9,312 operand pairs has exactly one solution.";
}
