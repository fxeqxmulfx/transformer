export function checkDivision97() {
  const p = 97;
  const counts = Array.from({ length: p }, () => new Uint8Array(p - 1));

  for (let a = 0; a < p; a += 1) {
    for (let b = 1; b < p; b += 1) {
      for (let q = 0; q < p; q += 1) {
        // Multiplying a / b ≡ q by b gives a ≡ q × b (mod p).
        // Multiplying by b⁻¹ reverses the step since p is prime and b is nonzero.
        if ((q * b) % p === a) {
          counts[a][b - 1] += 1;
        }
      }
    }
  }

  return counts.every((row) => row.every((count) => count === 1)) ? "ok" : "not ok";
}
