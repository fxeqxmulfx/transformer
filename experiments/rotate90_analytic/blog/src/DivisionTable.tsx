import { useStore } from "zustand";
import type { Store } from "./store.ts";

const modulus = 97;
const windowSize = 7;
const numerators = Array.from({ length: modulus }, (_, index) => index);
const denominators = numerators.slice(1);
const inverses = [0, ...denominators.map((b) => denominators.find((i) => (b * i) % modulus === 1)!)];

function quotient(a: number, b: number) {
  return (a * inverses[b]) % modulus;
}

function windowAround(values: readonly number[], value: number) {
  const first = Math.min(Math.max(0, value - values[0] - Math.floor(windowSize / 2)), values.length - windowSize);
  return values.slice(first, first + windowSize);
}

export function DivisionTable({ store }: { store: Store }) {
  const { numerator: a, denominator: b } = useStore(store, (state) => state.division);
  const { send } = store;
  const q = quotient(a, b);
  const previous = a > 0 ? quotient(a - 1, b) : undefined;
  const next = a < modulus - 1 ? quotient(a + 1, b) : undefined;
  const rows = windowAround(numerators, a);
  const columns = windowAround(denominators, b);

  return (
    <div className="division-demo">
      <div className="division-controls">
        <label>
          Numerator a
          <select value={a} onChange={(event) => send({
            type: "set-division", operands: { numerator: Number(event.currentTarget.value) },
          })}>
            {numerators.map((value) => <option key={value} value={value}>{value}</option>)}
          </select>
        </label>
        <label>
          Denominator b
          <select value={b} onChange={(event) => send({
            type: "set-division", operands: { denominator: Number(event.currentTarget.value) },
          })}>
            {denominators.map((value) => <option key={value} value={value}>{value}</option>)}
          </select>
        </label>
        <output className="division-equation">
          <span>{a} / {b} ≡ <strong>{q}</strong> (mod 97)</span>
          <small>{b} × {q} = {b * q} ≡ {a} (mod 97) · b⁻¹ = {inverses[b]}</small>
        </output>
      </div>
      <table className="division-table">
        <caption>Numerators down the rows, denominators across the columns</caption>
        <thead>
          <tr>
            <th scope="col">a / b</th>
            {columns.map((col) => <th scope="col" key={col} data-axis-selected={col === b}>{col}</th>)}
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row}>
              <th scope="row" data-axis-selected={row === a}>{row}</th>
              {columns.map((col) => (
                <td key={col} data-axis-selected={row === a || col === b}>
                  <button
                    type="button"
                    aria-label={`${row} divided by ${col} equals ${quotient(row, col)} modulo 97`}
                    aria-pressed={row === a && col === b}
                    onClick={() => send({ type: "set-division", operands: { numerator: row, denominator: col } })}
                  >
                    {quotient(row, col)}
                  </button>
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="division-difference">
        {previous === undefined || next === undefined
          ? "The second difference uses two neighboring rows and is defined at a = 1 through 95."
          : <>Second difference in column {b} at row {a} · <strong>{previous} + {next} − 2 × {q} = {previous + next - 2 * q}</strong></>}
      </p>
    </div>
  );
}
